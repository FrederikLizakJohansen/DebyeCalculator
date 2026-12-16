"""
Numba kernels for the grid pair sum of DebyeCalculator on CPU.

The grid pair sum spends nearly all of its time in two loops over atom pairs: the forward pass spreads each pair onto
the distance grid, and the backward pass accumulates each pair's contribution to the gradients. This module compiles
both loops with Numba, which DebyeCalculator uses on CPU when Numba is installed (`pip install debyecalculator[numba]`).
Without Numba, the PyTorch code in DebyeCalculator runs instead and gives the same results.

Each kernel call processes one batch of rows of an element pair, the same batches as the PyTorch code. The kernels
release the GIL, so DebyeCalculator's thread pool runs batches in parallel. Per-pair arithmetic is in the calculation
dtype (float32 or float64) and accumulation is in float64.
"""
from typing import List, Tuple

import numpy as np
import torch

try:
    from numba import njit
except ImportError:
    njit = None

AVAILABLE = njit is not None

BLOCK_SIZE = 128
"""Columns per block: the first pass over a block computes distances and grid positions, the second accumulates."""


class ElementArrays:
    """
    Positions and occupancies of the atoms of each element as contiguous arrays in the calculation dtype, in the order
    of DebyeCalculator's atom indices per element, so that batch rows and columns index them directly.
    """

    def __init__(self, xyz: torch.Tensor, occupancy: torch.Tensor, atom_indices: List[torch.Tensor], dtype: torch.dtype):
        xyz_np = xyz.detach().to(dtype).cpu().numpy()
        occupancy_np = occupancy.detach().to(dtype).cpu().numpy()
        self.atom_indices = [indices.cpu().numpy() for indices in atom_indices]
        self.arrays = [
            (np.ascontiguousarray(xyz_np[indices, 0]), np.ascontiguousarray(xyz_np[indices, 1]),
             np.ascontiguousarray(xyz_np[indices, 2]), np.ascontiguousarray(occupancy_np[indices]))
            for indices in self.atom_indices
        ]
        self.real = np.float32 if dtype == torch.float32 else np.float64

    def of(self, element: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """x, y, z and occupancy of the atoms of an element."""
        return self.arrays[element]


def spread_pairs(jobs, elements: ElementArrays, n_element_pairs: int, n_nodes: int, spacing: float,
                 min_distance: float, progress=None) -> np.ndarray:
    """
    Moments sum(w), sum(w s), sum(w s^2), sum(w s^3) per distance bin of the pairs in the given batches, as an array of
    shape (n_element_pairs, n_nodes, 4); see DebyeCalculator._spread_pairs.
    """
    histogram = np.zeros((n_element_pairs, n_nodes, 4))
    inverse_spacing, threshold = elements.real(1 / spacing), elements.real(min_distance)
    for pair_number, a, b, first_row, stop_row in jobs:
        spread_moments(*elements.of(a), *elements.of(b), first_row, stop_row, a == b, inverse_spacing, threshold,
                       histogram[pair_number])
        if progress is not None:
            progress.step()
    return histogram


def pair_gradients(jobs, elements: ElementArrays, bin_polynomials: List[np.ndarray], spacing: float,
                   min_distance: float, need_positions: bool, need_occupancies: bool):
    """
    Gradients of the pair sums with respect to the positions and occupancies of the atoms of each element, from the
    pairs in the given batches, as lists of float64 arrays per element of shape (n_atoms_of_element, 3) and
    (n_atoms_of_element,). bin_polynomials holds the table of accumulate_gradients for each element pair.
    """
    position_gradients = [np.zeros((len(indices), 3)) for indices in elements.atom_indices]
    occupancy_gradients = [np.zeros(len(indices)) for indices in elements.atom_indices]
    inverse_spacing, threshold = elements.real(1 / spacing), elements.real(min_distance)
    for pair_number, a, b, first_row, stop_row in jobs:
        accumulate_gradients(*elements.of(a), *elements.of(b), first_row, stop_row, a == b, inverse_spacing,
                             threshold, bin_polynomials[pair_number], need_positions, need_occupancies,
                             position_gradients[a], position_gradients[b],
                             occupancy_gradients[a], occupancy_gradients[b])
    return position_gradients, occupancy_gradients


def _spread_moments(row_x, row_y, row_z, row_occupancy, col_x, col_y, col_z, col_occupancy,
                    first_row, stop_row, same_element, inverse_spacing, min_distance, histogram):
    """
    Add the moments w, w s, w s^2 and w s^3 of the pairs of rows first_row..stop_row with the columns to
    histogram[k], where k = floor(d / spacing) is the distance bin of the pair, s = d / spacing - k its fractional
    position within the bin, and w = o_i o_j its weight. Pairs closer than min_distance are left out. Within one
    element (same_element), row r pairs only with the columns after r, so every pair counts once.

    Raises ValueError if a distance lies outside the histogram, which only non-finite positions cause.
    """
    n_cols, n_bins = col_x.shape[0], histogram.shape[0]
    distances = np.empty(BLOCK_SIZE, dtype=col_x.dtype)
    fractions = np.empty(BLOCK_SIZE, dtype=col_x.dtype)
    bins = np.empty(BLOCK_SIZE, dtype=np.int64)
    for row in range(first_row, stop_row):
        xi, yi, zi, occupancy_i = row_x[row], row_y[row], row_z[row], row_occupancy[row]
        first_col = row + 1 if same_element else 0
        for block_start in range(first_col, n_cols, BLOCK_SIZE):
            block_size = min(BLOCK_SIZE, n_cols - block_start)
            in_grid = True
            for t in range(block_size):
                col = block_start + t
                dx, dy, dz = xi - col_x[col], yi - col_y[col], zi - col_z[col]
                distance = np.sqrt(dx * dx + dy * dy + dz * dz)
                position = distance * inverse_spacing
                bin_floor = np.floor(position)
                in_grid &= (bin_floor >= 0) & (bin_floor < n_bins)
                distances[t] = distance
                fractions[t] = position - bin_floor
                bins[t] = int(bin_floor)
            if not in_grid:
                raise ValueError('pair distance outside the distance grid')
            for t in range(block_size):
                if distances[t] < min_distance:
                    continue
                s = fractions[t]
                weight = occupancy_i * col_occupancy[block_start + t]
                weight_s = weight * s
                weight_s2 = weight_s * s
                k = bins[t]
                histogram[k, 0] += weight
                histogram[k, 1] += weight_s
                histogram[k, 2] += weight_s2
                histogram[k, 3] += weight_s2 * s


def _accumulate_gradients(row_x, row_y, row_z, row_occupancy, col_x, col_y, col_z, col_occupancy,
                          first_row, stop_row, same_element, inverse_spacing, min_distance, bin_polynomials,
                          need_positions, need_occupancies,
                          row_position_gradient, col_position_gradient, row_occupancy_gradient, col_occupancy_gradient):
    """
    Add the contributions of the pairs of rows first_row..stop_row with the columns to the gradients with respect to
    positions and occupancies (see _GridPairSum in debye_calculator):

        dL/dx_i += o_i o_j h(d) (x_i - x_j) / d,   dL/do_i += o_j k(d),   and the same for atom j.

    Row k of bin_polynomials holds the coefficients of 1, s, s^2, s^3 of the cubic polynomials that interpolate h
    (columns 0-3) and k (columns 4-7) within distance bin k, at fractional position s. Pairs are selected as in
    _spread_moments.

    Raises ValueError if a distance lies outside the table, which only non-finite positions cause.
    """
    n_cols, n_bins = col_x.shape[0], bin_polynomials.shape[0]
    distances = np.empty(BLOCK_SIZE, dtype=col_x.dtype)
    fractions = np.empty(BLOCK_SIZE, dtype=col_x.dtype)
    bins = np.empty(BLOCK_SIZE, dtype=np.int64)
    for row in range(first_row, stop_row):
        xi, yi, zi, occupancy_i = row_x[row], row_y[row], row_z[row], row_occupancy[row]
        row_gx = row_gy = row_gz = row_go = 0.0
        first_col = row + 1 if same_element else 0
        for block_start in range(first_col, n_cols, BLOCK_SIZE):
            block_size = min(BLOCK_SIZE, n_cols - block_start)
            in_grid = True
            for t in range(block_size):
                col = block_start + t
                dx, dy, dz = xi - col_x[col], yi - col_y[col], zi - col_z[col]
                distance = np.sqrt(dx * dx + dy * dy + dz * dz)
                position = distance * inverse_spacing
                bin_floor = np.floor(position)
                in_grid &= (bin_floor >= 0) & (bin_floor < n_bins)
                distances[t] = distance
                fractions[t] = position - bin_floor
                bins[t] = int(bin_floor)
            if not in_grid:
                raise ValueError('pair distance outside the distance grid')
            for t in range(block_size):
                distance = distances[t]
                if distance < min_distance:
                    continue
                col = block_start + t
                s, k = fractions[t], bins[t]
                occupancy_j = col_occupancy[col]
                if need_positions and distance > 0:
                    h = bin_polynomials[k, 0] + s * (bin_polynomials[k, 1]
                                                     + s * (bin_polynomials[k, 2] + s * bin_polynomials[k, 3]))
                    coefficient = h / distance * (occupancy_i * occupancy_j)
                    gx = np.float64(coefficient * (xi - col_x[col]))
                    gy = np.float64(coefficient * (yi - col_y[col]))
                    gz = np.float64(coefficient * (zi - col_z[col]))
                    row_gx += gx
                    row_gy += gy
                    row_gz += gz
                    col_position_gradient[col, 0] -= gx
                    col_position_gradient[col, 1] -= gy
                    col_position_gradient[col, 2] -= gz
                if need_occupancies:
                    value = bin_polynomials[k, 4] + s * (bin_polynomials[k, 5]
                                                         + s * (bin_polynomials[k, 6] + s * bin_polynomials[k, 7]))
                    row_go += np.float64(value * occupancy_j)
                    col_occupancy_gradient[col] += np.float64(value * occupancy_i)
        row_position_gradient[row, 0] += row_gx
        row_position_gradient[row, 1] += row_gy
        row_position_gradient[row, 2] += row_gz
        row_occupancy_gradient[row] += row_go


def _compile(kernel):
    """
    The kernel compiled with Numba, with the machine code cached on disk so that later sessions skip compilation.
    Numba raises RuntimeError when it finds no writable cache directory, for example for a read-only installation and
    home directory; the kernel then compiles anew in each session.
    """
    try:
        return njit(nogil=True, cache=True, error_model='numpy')(kernel)
    except RuntimeError:
        return njit(nogil=True, error_model='numpy')(kernel)


if njit is not None:
    spread_moments = _compile(_spread_moments)
    accumulate_gradients = _compile(_accumulate_gradients)
