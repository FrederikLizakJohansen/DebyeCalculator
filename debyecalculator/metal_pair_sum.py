"""
Fused Metal kernels for the grid pair sum on Apple GPUs (device='mps', float32), compiled at run time with
torch.mps.compile_shader (PyTorch 2.6 or later); no build step.

The kernels do the per-pair work of DebyeCalculator._spread_pairs (forward) and
DebyeCalculator._grid_pair_sums_backward (backward) in one pass over the pairs, without batch-sized temporaries:

- forward: each thread takes one row atom i and a segment of the column atoms j, and adds the bin moments
  w, w s, w s^2, w s^3 of each pair to a histogram in fixed point (32-bit atomics with carry). Each moment is rounded
  once to a multiple of 1/scale (scale = 2^31 / max w); the sums themselves are exact, unlike float32 atomic adds. A
  pair adds up to 2^31 to a moment, so 64 bits (two words) could wrap around after about 8.6e9 pairs in one bin. When
  an element pair has that many pairs (about 131,000 atoms of one element), the histogram uses 96 bits (three words,
  2^65 such pairs), which costs about 10% more time; otherwise 64 bits (see fixed_point_words). Moments are
  non-negative, so negative occupancies use the PyTorch code.
- backward: each thread takes one atom i and a segment of the atoms j of the other element and sums its own gradient
  terms over ordered pairs (i, j), with compensated summation; one atomic add per thread and segment.

The per-pair arithmetic is in float32 in the operation order of the PyTorch code, without fast math or contraction.
On first use, library() runs a small self-test against a float64 reference and reports the kernels as unavailable if
it fails, so that a GPU or driver that computes wrong results falls back to the PyTorch code.
"""
import math

import torch

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Add v >= 0, rounded to a multiple of 1/scale, to the 64-bit fixed-point number (h[0] low, h[1] high word)
inline void add_fixed(device atomic<uint>* h, float v, float scale)
{
    const uint q = (uint)rint(v * scale);
    const uint old = atomic_fetch_add_explicit(h, q, memory_order_relaxed);
    if (old > 0xFFFFFFFFu - q) atomic_fetch_add_explicit(h + 1, 1u, memory_order_relaxed);
}

// The same for the 96-bit fixed-point number (h[0] low, h[1] middle, h[2] high word). Each word that wraps around
// carries 1 into the next one, so the sum is exact whatever the order of the adds.
inline void add_fixed_wide(device atomic<uint>* h, float v, float scale)
{
    const uint q = (uint)rint(v * scale);
    const uint old = atomic_fetch_add_explicit(h, q, memory_order_relaxed);
    if (old > 0xFFFFFFFFu - q) {
        const uint old_middle = atomic_fetch_add_explicit(h + 1, 1u, memory_order_relaxed);
        if (old_middle == 0xFFFFFFFFu) atomic_fetch_add_explicit(h + 2, 1u, memory_order_relaxed);
    }
}

// Bin moments of the pairs (row atom, column segment); threads = [n_rows, n_segments]
kernel void spread_pairs(
    device const float* xyz,
    device const float* occupancy,
    device const long* idx_a,
    device const long* idx_b,
    device atomic<uint>* hist,
    device atomic<int>* error,
    constant long& row_start,
    constant long& n_rows,
    constant long& n_b,
    constant long& same,
    constant long& weighted,
    constant long& n_segments,
    constant float& inv_dr,
    constant float& rthres,
    constant long& n_bins,
    constant float& scale,
    constant long& words,
    uint2 pos [[thread_position_in_grid]])
{
    const long r = pos.x;
    if (r >= n_rows) return;
    const long row = row_start + r;
    const long i = idx_a[row];
    const float xi = xyz[3 * i], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
    const float oi = weighted ? occupancy[i] : 1.0f;
    const long length = (n_b + n_segments - 1) / n_segments;
    long c0 = (long)pos.y * length;
    const long c1 = min(c0 + length, n_b);
    if (same) c0 = max(c0, row + 1);
    const float limit = (float)n_bins;
    for (long c = c0; c < c1; c++) {
        const long j = idx_b[c];
        const float dx = xi - xyz[3 * j], dy = yi - xyz[3 * j + 1], dz = zi - xyz[3 * j + 2];
        const float d = sqrt(dx * dx + dy * dy + dz * dz);
        if (rthres > 0.0f && !(d >= rthres)) continue;
        const float u = d * inv_dr;
        const float b = floor(u);
        if (!(b >= 0.0f && b < limit)) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
            continue;
        }
        const long k = (long)b;
        const float s = u - b;
        const float s2 = s * s;
        const float s3 = s2 * s;
        const float w = weighted ? oi * occupancy[j] : 1.0f;
        // Four moments per grid node, each in `words` 32-bit words
        device atomic<uint>* h = hist + 4 * words * k;
        if (words == 3) {
            add_fixed_wide(h, w, scale);
            add_fixed_wide(h + 3, s * w, scale);
            add_fixed_wide(h + 6, s2 * w, scale);
            add_fixed_wide(h + 9, s3 * w, scale);
        } else {
            add_fixed(h, w, scale);
            add_fixed(h + 2, s * w, scale);
            add_fixed(h + 4, s2 * w, scale);
            add_fixed(h + 6, s3 * w, scale);
        }
    }
}

// Compensated (Kahan) summation in float32
struct Kahan {
    float sum = 0.0f, c = 0.0f;
    void add(float x) { const float y = x - c; const float t = sum + y; c = (t - sum) - y; sum = t; }
};

// Gradient terms of atom i over the ordered pairs (i, j) of a column segment; threads = [n_rows, n_segments].
// With skip_self (one element), the pair j == i is left out.
kernel void pair_gradients(
    device const float* xyz,
    device const float* occupancy,
    device const long* idx_a,
    device const long* idx_b,
    device const float* h_table,
    device const float* k_table,
    device atomic<float>* grad_xyz,
    device atomic<float>* grad_occupancy,
    device atomic<int>* error,
    constant long& row_start,
    constant long& n_rows,
    constant long& n_b,
    constant long& skip_self,
    constant long& need_xyz,
    constant long& need_occupancy,
    constant long& n_segments,
    constant float& inv_dr,
    constant float& rthres,
    constant long& n_bins,
    uint2 pos [[thread_position_in_grid]])
{
    const long r = pos.x;
    if (r >= n_rows) return;
    const long i = idx_a[row_start + r];
    const float xi = xyz[3 * i], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
    const float oi = occupancy[i];
    const long length = (n_b + n_segments - 1) / n_segments;
    const long c0 = (long)pos.y * length;
    const long c1 = min(c0 + length, n_b);
    const float limit = (float)n_bins;
    Kahan gx, gy, gz, go;
    for (long c = c0; c < c1; c++) {
        const long j = idx_b[c];
        if (skip_self && j == i) continue;
        const float dx = xi - xyz[3 * j], dy = yi - xyz[3 * j + 1], dz = zi - xyz[3 * j + 2];
        const float d = sqrt(dx * dx + dy * dy + dz * dz);
        if (rthres > 0.0f && !(d >= rthres)) continue;
        const float u = d * inv_dr;
        const float b = floor(u);
        if (!(b >= 0.0f && b < limit)) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
            continue;
        }
        const long k = (long)b;
        const float s = u - b, sp1 = s + 1.0f, sm1 = s - 1.0f, sm2 = s - 2.0f;
        const float w0 = s * sm1 * sm2 / -6.0f, w1 = sp1 * sm1 * sm2 / 2.0f;
        const float w2 = sp1 * s * sm2 / -2.0f, w3 = sp1 * s * sm1 / 6.0f;
        const float oj = occupancy[j];
        if (need_xyz && d > 0.0f) {
            const float hv = w0 * h_table[k] + w1 * h_table[k + 1] + w2 * h_table[k + 2] + w3 * h_table[k + 3];
            const float coefficient = hv / d * (oi * oj);
            gx.add(coefficient * dx);
            gy.add(coefficient * dy);
            gz.add(coefficient * dz);
        }
        if (need_occupancy) {
            const float kv = w0 * k_table[k] + w1 * k_table[k + 1] + w2 * k_table[k + 2] + w3 * k_table[k + 3];
            go.add(kv * oj);
        }
    }
    if (need_xyz) {
        atomic_fetch_add_explicit(grad_xyz + 3 * i, gx.sum, memory_order_relaxed);
        atomic_fetch_add_explicit(grad_xyz + 3 * i + 1, gy.sum, memory_order_relaxed);
        atomic_fetch_add_explicit(grad_xyz + 3 * i + 2, gz.sum, memory_order_relaxed);
    }
    if (need_occupancy) {
        atomic_fetch_add_explicit(grad_occupancy + i, go.sum, memory_order_relaxed);
    }
}
"""

# Threads per dispatch to aim for, and pairs per backward dispatch
TARGET_THREADS = 1 << 16
MIN_SEGMENT = 32
PAIRS_PER_DISPATCH = 1 << 27

_library = None
_unavailable = None


def library():
    """
    The compiled kernels if they work on this machine, else None. On first use the kernels are compiled and run a small
    self-test against a float64 reference (see _self_test); any failure means the PyTorch code is used.
    """
    global _library, _unavailable
    if _library is None and _unavailable is None:
        try:
            if not (hasattr(torch, 'mps') and hasattr(torch.mps, 'compile_shader') and torch.backends.mps.is_available()):
                raise RuntimeError('torch.mps.compile_shader is not available')
            _library = torch.mps.compile_shader(SOURCE)
            _self_test()
        except Exception as error:  # noqa: BLE001 - any failure means the PyTorch code is used
            _library = None
            _unavailable = error
    return _library


def unavailable_reason():
    """Why the kernels can't be used here (an exception), or None if they can."""
    library()
    return _unavailable


def _self_test():
    """
    Bin moments and gradients of a few random atoms against a float64 reference computed with PyTorch; raises
    RuntimeError if they differ by more than float32 round-off.
    """
    device = torch.device('mps')
    generator = torch.Generator().manual_seed(0)
    n, dr = 40, 2.0 ** -6
    xyz64 = torch.rand((n, 3), generator=generator, dtype=torch.float64) * 4
    occupancy64 = torch.rand(n, generator=generator, dtype=torch.float64) * 0.5 + 0.5
    split = n // 2
    atom_indices = [torch.arange(split), torch.arange(split, n)]
    element_pairs = [(0, 0), (0, 1), (1, 1)]
    n_nodes = int(2 * 4 * math.sqrt(3) / dr) + 8
    jobs = [(t, a, b, 0, atom_indices[a].numel()) for t, (a, b) in enumerate(element_pairs)]
    h_tables = torch.rand((3, n_nodes + 3), generator=generator, dtype=torch.float64)
    k_tables = torch.rand((3, n_nodes + 3), generator=generator, dtype=torch.float64)

    # Reference: every pair of each element pair once (i < j within an element)
    hist_ref = torch.zeros((3, n_nodes, 4), dtype=torch.float64)
    grad_xyz_ref = torch.zeros((n, 3), dtype=torch.float64)
    grad_occ_ref = torch.zeros(n, dtype=torch.float64)
    for t, (a, b) in enumerate(element_pairs):
        for p, i in enumerate(atom_indices[a].tolist()):
            for q, j in enumerate(atom_indices[b].tolist()):
                if a == b and q <= p:
                    continue
                diff = xyz64[i] - xyz64[j]
                d = diff.norm()
                u = d / dr
                kk = int(math.floor(u))
                s = float(u - kk)
                w = occupancy64[i] * occupancy64[j]
                hist_ref[t, kk] += w * torch.tensor([1.0, s, s ** 2, s ** 3], dtype=torch.float64)
                weights = torch.tensor([s * (s - 1) * (s - 2) / -6, (s + 1) * (s - 1) * (s - 2) / 2,
                                        (s + 1) * s * (s - 2) / -2, (s + 1) * s * (s - 1) / 6], dtype=torch.float64)
                hv = (weights * h_tables[t, kk:kk + 4]).sum()
                kv = (weights * k_tables[t, kk:kk + 4]).sum()
                grad_xyz_ref[i] += hv / d * w * diff
                grad_xyz_ref[j] -= hv / d * w * diff
                grad_occ_ref[i] += kv * occupancy64[j]
                grad_occ_ref[j] += kv * occupancy64[i]

    xyz, occupancy = xyz64.to(device, torch.float32), occupancy64.to(device, torch.float32)
    hist = spread_pairs(jobs, xyz, occupancy, atom_indices, 3, n_nodes, dr, 0.0)
    grad_xyz, grad_occ = pair_gradients(xyz, occupancy, atom_indices, element_pairs,
                                        h_tables.to(device, torch.float32), k_tables.to(device, torch.float32), dr, 0.0,
                                        True, True)
    for name, got, want in (('moments', hist, hist_ref), ('position gradients', grad_xyz.view(n, 3), grad_xyz_ref),
                            ('occupancy gradients', grad_occ, grad_occ_ref)):
        error = ((got.cpu().double() - want).norm() / want.norm()).item()
        if not error < 1e-4:
            raise RuntimeError(f'self-test failed for {name}: relative error {error:.1e}')


def _segments(n_rows, n_cols):
    """Column segments per row, so that a dispatch has about TARGET_THREADS threads."""
    return max(1, min(math.ceil(TARGET_THREADS / max(1, n_rows)), math.ceil(n_cols / MIN_SEGMENT)))


def _check(error):
    if error.item():
        raise ValueError('pair distance outside the distance grid')


def applies(occupancy):
    """Whether the kernels can be used: the fixed-point histogram needs non-negative pair weights."""
    return library() is not None and not bool((occupancy < 0).any())


def spread_pairs(jobs, xyz, occupancy, atom_indices, n_element_pairs, n_nodes, dr, rthres, progress=None):
    """
    Bin moments of the given batches, as DebyeCalculator._spread_pairs. Returns a float32 tensor on the device of
    shape (n_element_pairs, n_nodes, 4).
    """
    lib = library()
    device = xyz.device
    xyz = xyz.detach().contiguous().reshape(-1)
    weighted = not bool(torch.all(occupancy == 1))
    occupancy = occupancy.detach().contiguous()
    indices = [idx.to(device=device, dtype=torch.int64).contiguous() for idx in atom_indices]
    # Fixed point: largest power of two with max(w) * scale <= 2^31 (moments are at most w)
    max_weight = float(occupancy.max()) ** 2 if weighted and occupancy.numel() else 1.0
    scale = 2.0 ** min(31, math.floor(31 - math.log2(max(max_weight, 2.0 ** -60))))
    sizes = [idx.numel() for idx in indices]
    pair_counts = [sizes[a] * (sizes[a] - 1) // 2 if a == b else sizes[a] * sizes[b] for _, a, b, _, _ in jobs]
    words = fixed_point_words(max(pair_counts, default=0), max_weight, scale)
    hist = torch.zeros((n_element_pairs, n_nodes * 4 * words), device=device, dtype=torch.int32)
    error = torch.zeros(1, device=device, dtype=torch.int32)

    for pair_number, a, b, start, stop in jobs:
        n_rows, n_b = stop - start, indices[b].numel()
        n_segments = _segments(n_rows, n_b)
        lib.spread_pairs(xyz, occupancy, indices[a], indices[b], hist[pair_number], error, start, n_rows, n_b,
                         int(a == b), int(weighted), n_segments, 1.0 / dr, float(rthres), n_nodes, scale, words,
                         threads=[n_rows, n_segments])
        if progress is not None:
            progress.step()

    _check(error)
    total = fixed_point_to_float(hist, scale, words)
    return total.to(device=device, dtype=torch.float32).view(n_element_pairs, n_nodes, 4)


def fixed_point_words(max_pairs, max_weight, scale):
    """
    32-bit words per fixed-point number: 2 (64 bits) if max_pairs pairs, each adding at most max_weight * scale, can't
    wrap a bin around, else 3 (96 bits, 2^65 such pairs).
    """
    return 2 if max_pairs * round(max_weight * scale) < 2 ** 64 else 3


def fixed_point_to_float(hist, scale, words):
    """
    The values of a histogram of fixed-point numbers (int32 tensor, `words` words per number, low word first), divided
    by scale, as a float64 tensor on the CPU of shape (..., numbers).
    """
    w = (hist.cpu().to(torch.int64) & 0xFFFFFFFF).double()
    total = w[..., 0::words] + w[..., 1::words] * 2.0 ** 32
    if words == 3:
        total = total + w[..., 2::3] * 2.0 ** 64
    return total / scale


def pair_gradients(xyz, occupancy, atom_indices, element_pairs, h_tables, k_tables, dr, rthres, need_xyz,
                   need_occupancy):
    """
    Gradients with respect to positions and occupancies, as DebyeCalculator._grid_pair_sums_backward, from the node
    tables (n_element_pairs, n_nodes + 3) in float32. Returns float32 tensors on the device (None if not needed).
    """
    lib = library()
    device = xyz.device
    xyz = xyz.detach().to(torch.float32).contiguous().reshape(-1)
    occupancy = occupancy.detach().to(torch.float32).contiguous()
    indices = [idx.to(device=device, dtype=torch.int64).contiguous() for idx in atom_indices]
    grad_xyz = torch.zeros(xyz.numel(), device=device, dtype=torch.float32)
    grad_occupancy = torch.zeros(occupancy.numel(), device=device, dtype=torch.float32)
    error = torch.zeros(1, device=device, dtype=torch.int32)
    dummy = torch.zeros(4, device=device, dtype=torch.float32)

    for pair_number, (a, b) in enumerate(element_pairs):
        h = h_tables[pair_number].contiguous() if need_xyz else dummy
        k = k_tables[pair_number].contiguous() if need_occupancy else dummy
        n_bins = (h if need_xyz else k).numel() - 3
        # Ordered pairs: rows of a against columns of b and, for two elements, rows of b against columns of a
        for rows, cols in ([(a, b)] if a == b else [(a, b), (b, a)]):
            n_a, n_b = indices[rows].numel(), indices[cols].numel()
            rows_per_dispatch = max(1, PAIRS_PER_DISPATCH // max(1, n_b))
            for start in range(0, n_a, rows_per_dispatch):
                n_rows = min(rows_per_dispatch, n_a - start)
                n_segments = _segments(n_rows, n_b)
                lib.pair_gradients(xyz, occupancy, indices[rows], indices[cols], h, k, grad_xyz, grad_occupancy, error,
                                   start, n_rows, n_b, int(a == b), int(need_xyz), int(need_occupancy), n_segments,
                                   1.0 / dr, float(rthres), n_bins, threads=[n_rows, n_segments])
    _check(error)
    return (grad_xyz if need_xyz else None), (grad_occupancy if need_occupancy else None)
