"""
Tests of the pair-sum implementation against a brute-force Debye sum, covering the direct path (small structures),
the distance-grid path, batching, threads, partials, rthres, occupancies and particle generation.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from debyecalculator import DebyeCalculator
from debyecalculator.utility.generate import generate_nanoparticles

CIF = 'debyecalculator/data/AntiFluorite_Co2O.cif'


def particle(radius):
    p = generate_nanoparticles(CIF, radius, disable_pbar=True, device='cpu')[0]
    return list(p.elements), p.xyz.cpu().numpy().astype(np.float64)


def brute_force_pair_iq(calc, source, partial=None, occupancy=None):
    """
    sum_{i<j} o_i o_j f_i f_j sinc(q d_ij) exp(-q^2 Biso / 8 pi^2) in float64, with the calculator's form factors.
    """
    structure = calc._initialize_structures(source)[0]
    elements = np.asarray(structure.elements)
    xyz = np.asarray(source[1], dtype=np.float64)
    q = calc.q.squeeze(-1).cpu().double().numpy()
    form_factors = structure.unique_form_factors[structure.structure_inverse].cpu().double().numpy()
    occ = np.ones(len(elements)) if occupancy is None else np.asarray(occupancy, dtype=np.float64)

    i, j = np.triu_indices(len(elements), 1)
    if partial is not None:
        a, b = partial.split('-')
        keep = ((elements[i] == a) & (elements[j] == b)) | ((elements[i] == b) & (elements[j] == a))
        i, j = i[keep], j[keep]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    keep = d >= calc.rthres
    i, j, d = i[keep], j[keep], d[keep]

    iq = np.zeros_like(q)
    for start in range(0, len(d), 20000):
        sl = slice(start, start + 20000)
        weights = (occ[i[sl]] * occ[j[sl]])[:, None] * form_factors[i[sl]] * form_factors[j[sl]]
        iq += np.sum(weights * np.sinc(d[sl, None] * q[None, :] / np.pi), axis=0)
    return iq * np.exp(-q ** 2 * calc.biso / (8 * np.pi ** 2))


def relative_error(a, b):
    return np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b))


@pytest.mark.parametrize('radius', [3.0, 8.0])  # 3 Å: direct pair sum, 8 Å: distance grid
@pytest.mark.parametrize('dtype, tolerance', [(torch.float32, 1e-5), (torch.float64, 1e-9)])
def test_pair_sum_matches_brute_force(radius, dtype, tolerance):
    source = particle(radius)
    calc = DebyeCalculator(device='cpu', dtype=dtype)
    structure = calc._initialize_structures(source)[0]
    pair_iq, _ = calc._compute_iq_parts(structure, include_self_scattering=False)
    assert relative_error(pair_iq.cpu().numpy(), brute_force_pair_iq(calc, source)) < tolerance


@pytest.mark.parametrize('kwargs, partial', [
    (dict(rthres=2.5), None),
    (dict(), 'Co-O'),
    (dict(), 'O-O'),
    (dict(radiation_type='neutron'), None),
    (dict(qmin=0.0, qmax=3.0, qstep=0.01), None),
])
def test_pair_sum_options_match_brute_force(kwargs, partial):
    source = particle(8.0)
    calc = DebyeCalculator(device='cpu', dtype=torch.float64, **kwargs)
    structure = calc._initialize_structures(source)[0]
    pair_iq, _ = calc._compute_iq_parts(structure, partial=partial, include_self_scattering=False)
    assert relative_error(pair_iq.cpu().numpy(), brute_force_pair_iq(calc, source, partial=partial)) < 1e-9


def test_batch_size_and_threads_do_not_change_results():
    source = particle(8.0)
    reference = DebyeCalculator(device='cpu', dtype=torch.float64).iq(source)[1]
    threads = torch.get_num_threads()
    try:
        for batch_size, num_threads in [(1_000, threads), (50_000, 1), (100_000_000, threads)]:
            torch.set_num_threads(num_threads)
            iq = DebyeCalculator(device='cpu', dtype=torch.float64, batch_size=batch_size).iq(source)[1]
            assert relative_error(iq, reference) < 1e-10, (batch_size, num_threads)
    finally:
        torch.set_num_threads(threads)


def test_coincident_atoms():
    elements, xyz = particle(3.0)
    source = (elements + [elements[0]], np.vstack([xyz, xyz[:1]]))
    calc = DebyeCalculator(device='cpu', dtype=torch.float64)
    structure = calc._initialize_structures(source)[0]
    pair_iq, _ = calc._compute_iq_parts(structure, include_self_scattering=False)
    assert relative_error(pair_iq.cpu().numpy(), brute_force_pair_iq(calc, source)) < 1e-9


def test_xyz_with_occupancy_column(tmp_path):
    elements, xyz = particle(6.0)
    occupancy = np.random.default_rng(0).uniform(0.3, 1.0, len(elements)).round(3)
    path = tmp_path / 'particle.xyz'
    with open(path, 'w') as f:
        f.write(f'{len(elements)}\n\n')
        for element, (x, y, z), o in zip(elements, xyz, occupancy):
            f.write(f'{element} {x:.6f} {y:.6f} {z:.6f} {o}\n')

    calc = DebyeCalculator(device='cpu', dtype=torch.float64)
    structure = calc._initialize_structures(str(path))[0]
    assert np.allclose(structure.occupancy.cpu().numpy(), occupancy)
    pair_iq, _ = calc._compute_iq_parts(structure, include_self_scattering=False)
    reference = brute_force_pair_iq(calc, (elements, np.loadtxt(path, skiprows=2, usecols=(1, 2, 3))), occupancy=occupancy)
    assert relative_error(pair_iq.cpu().numpy(), reference) < 1e-9


def test_large_particle_float32_against_float64():
    source = particle(14.0)  # 1,367 atoms
    iq32 = DebyeCalculator(device='cpu', dtype=torch.float32)._get_all(source)
    iq64 = DebyeCalculator(device='cpu', dtype=torch.float64)._get_all(source)
    for name in 'isfg':
        assert relative_error(getattr(iq32, name), getattr(iq64, name)) < 2e-5, name


@pytest.mark.parametrize('lightweight', [False, True])
def test_generation_is_deterministic_and_centred(lightweight):
    first = generate_nanoparticles(CIF, [5.0, 9.0], disable_pbar=True, device='cpu', _lightweight_mode=lightweight)
    second = generate_nanoparticles(CIF, [5.0, 9.0], disable_pbar=True, device='cpu', _lightweight_mode=lightweight)
    for a, b in zip(first, second):
        assert a.elements == b.elements
        assert torch.equal(a.xyz, b.xyz)
    assert first[0].size < first[1].size


# -- gradients -------------------------------------------------------------------------------------------------------

def exact_pair_iq_torch(calc, structure, xyz, occupancy, partial=None):
    """
    Differentiable brute-force pair_iq in float64 (plain autograd), as reference for the gradients.
    """
    q = calc.q.squeeze(-1).double()
    elements = np.asarray(structure.elements)
    form_factors = structure.unique_form_factors.double()[structure.structure_inverse]
    i, j = torch.triu_indices(len(elements), len(elements), 1)
    if partial is not None:
        a, b = partial.split('-')
        keep = torch.from_numpy(((elements[i] == a) & (elements[j] == b)) | ((elements[i] == b) & (elements[j] == a)))
        i, j = i[keep], j[keep]
    d = (xyz[i] - xyz[j]).norm(dim=1)
    keep = d >= calc.rthres
    i, j, d = i[keep], j[keep], d[keep]
    out = torch.zeros_like(q)
    for chunk in torch.split(torch.arange(d.numel()), 20000):
        weight = (occupancy[i[chunk]] * occupancy[j[chunk]]).unsqueeze(-1) * form_factors[i[chunk]] * form_factors[j[chunk]]
        out = out + (weight * torch.sinc(d[chunk].unsqueeze(-1) * q / np.pi)).sum(0)
    return out * torch.exp(-q ** 2 * calc.biso / (8 * np.pi ** 2))


def gradients(calc, structure, occupancy, reference: bool, partial=None):
    dtype = torch.float64 if reference else calc.dtype
    xyz = structure.xyz.detach().to(dtype).clone().requires_grad_(True)
    occ = occupancy.to(dtype).clone().requires_grad_(True)
    weights = torch.linspace(0.5, 1.5, calc.q.numel(), dtype=torch.float64)
    if reference:
        pair_iq = exact_pair_iq_torch(calc, structure, xyz, occ, partial)
    else:
        pair_iq, _ = calc._compute_iq_parts(structure._replace(xyz=xyz, occupancy=occ), partial=partial,
                                            include_self_scattering=False)
    (pair_iq.double() * weights).sum().backward()
    return xyz.grad.double(), occ.grad.double()


@pytest.mark.parametrize('radius, dtype, tolerance', [
    (3.0, torch.float64, 1e-9),   # direct pair sum (plain autograd)
    (10.0, torch.float64, 1e-9),  # distance grid, custom backward
    (10.0, torch.float32, 1e-5),
    (12.0, torch.float32, 1e-5),  # distance grid with threaded batches
])
def test_gradients_match_exact_autograd(radius, dtype, tolerance):
    calc = DebyeCalculator(device='cpu', dtype=dtype)
    structure = calc._initialize_structures(particle(radius))[0]
    occupancy = torch.rand(len(structure.elements), dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 0.5 + 0.5
    grad_xyz, grad_occ = gradients(calc, structure, occupancy, reference=False)
    ref_xyz, ref_occ = gradients(calc, structure, occupancy, reference=True)
    assert (grad_xyz - ref_xyz).norm() / ref_xyz.norm() < tolerance
    assert (grad_occ - ref_occ).norm() / ref_occ.norm() < tolerance


@pytest.mark.parametrize('kwargs, partial', [(dict(rthres=2.5), None), (dict(), 'Co-O')])
def test_gradients_with_rthres_and_partial(kwargs, partial):
    calc = DebyeCalculator(device='cpu', dtype=torch.float64, **kwargs)
    structure = calc._initialize_structures(particle(10.0))[0]
    occupancy = torch.ones(len(structure.elements), dtype=torch.float64)
    grad_xyz, _ = gradients(calc, structure, occupancy, reference=False, partial=partial)
    ref_xyz, _ = gradients(calc, structure, occupancy, reference=True, partial=partial)
    assert (grad_xyz - ref_xyz).norm() / ref_xyz.norm() < 1e-9


def test_gradients_through_public_api():
    elements, xyz0 = particle(10.0)
    calc = DebyeCalculator(device='cpu', dtype=torch.float64)
    xyz = torch.tensor(xyz0, requires_grad=True)

    def loss(positions):
        r, gr = calc.gr((elements, positions), keep_on_device=True)
        return (gr * torch.linspace(0, 1, gr.numel(), dtype=gr.dtype)).sum()

    loss(xyz).backward()
    direction = torch.randn(xyz.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    h = 1e-5
    with torch.no_grad():
        finite_difference = (loss(torch.tensor(xyz0) + h * direction) - loss(torch.tensor(xyz0) - h * direction)) / (2 * h)
    assert (xyz.grad * direction).sum().item() == pytest.approx(finite_difference.item(), rel=1e-6)

    # Without keep_on_device, results are numpy arrays also when the positions require gradients
    assert isinstance(calc.iq((elements, xyz))[1], np.ndarray)


# -- self-scattering --------------------------------------------------------------------------------------------------

def per_atom_self_iq(structure, occupancy, partial_elements=None):
    """
    sum_i (o_i f_{e_i}(q))^2 / 2 over the atoms of the elements in partial_elements, one row per atom (the previous
    implementation), in the dtype of occupancy.
    """
    elements = np.asarray(structure.elements)
    keep = np.ones(len(elements), dtype=bool) if partial_elements is None else np.isin(elements, list(partial_elements))
    keep = torch.from_numpy(keep)
    form_factors = structure.unique_form_factors.to(occupancy.dtype)[structure.structure_inverse]
    return torch.sum((occupancy[keep].unsqueeze(-1) * form_factors[keep]) ** 2, dim=0) / 2


def self_iq(calc, structure, occupancy, partial=None):
    _, result = calc._compute_iq_parts(structure._replace(occupancy=occupancy), partial=partial,
                                       include_self_scattering=True)
    return result


@pytest.mark.parametrize('partial, partial_elements', [(None, None), ('Co-O', ('Co', 'O')), ('O-O', ('O',)), ('Co-Co', ('Co',))])
@pytest.mark.parametrize('dtype, tolerance', [(torch.float32, 1e-6), (torch.float64, 1e-13)])
def test_self_scattering_matches_per_atom_sum(partial, partial_elements, dtype, tolerance):
    calc = DebyeCalculator(device='cpu', dtype=dtype)
    structure = calc._initialize_structures(particle(8.0))[0]
    occupancy = torch.rand(len(structure.elements), dtype=dtype, generator=torch.Generator().manual_seed(0)) * 0.5 + 0.5
    reference = per_atom_self_iq(structure, occupancy.double(), partial_elements)
    assert relative_error(self_iq(calc, structure, occupancy, partial).double().numpy(), reference.numpy()) < tolerance


def test_self_scattering_occupancy_gradient():
    calc = DebyeCalculator(device='cpu', dtype=torch.float64)
    structure = calc._initialize_structures(particle(5.0))[0]
    occupancy = torch.rand(len(structure.elements), dtype=torch.float64, generator=torch.Generator().manual_seed(1)) + 0.5
    weights = torch.rand(calc.q.numel(), dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    for partial, partial_elements in [(None, None), ('O-O', ('O',))]:
        occ = occupancy.clone().requires_grad_(True)
        (self_iq(calc, structure, occ, partial) * weights).sum().backward()
        occ_ref = occupancy.clone().requires_grad_(True)
        (per_atom_self_iq(structure, occ_ref, partial_elements) * weights).sum().backward()
        assert torch.allclose(occ.grad, occ_ref.grad, rtol=1e-12, atol=0)


def test_self_scattering_memory_does_not_scale_with_atoms_times_q(monkeypatch):
    # The per-atom form would index the form factors with one row per atom: (atoms, q values)
    calc = DebyeCalculator(device='cpu', qmin=1.0, qmax=30.0, qstep=0.01)
    structure = calc._initialize_structures(particle(8.0))[0]
    n_atoms, nq = len(structure.elements), calc.q.numel()
    largest = []
    original = torch.Tensor.__getitem__

    def recording_getitem(tensor, index):
        out = original(tensor, index)
        if isinstance(out, torch.Tensor):
            largest.append(out.numel())
        return out

    monkeypatch.setattr(torch.Tensor, '__getitem__', recording_getitem)
    calc._finish_iq_parts(torch.zeros(nq), calc.q.squeeze(-1), structure.structure_inverse, structure.occupancy,
                          structure.unique_form_factors, list(np.unique(structure.elements)), None, True)
    assert max(largest) < n_atoms * nq // 10


# -- Numba kernels ------------------------------------------------------------------------------------------------------

from debyecalculator import numba_pair_sum

needs_numba = pytest.mark.skipif(not numba_pair_sum.AVAILABLE, reason='needs Numba (pip install debyecalculator[numba])')


def iq_and_gradients(monkeypatch, backend, dtype, source, partial=None, occupancy=None, **kwargs):
    """I(Q) and its gradients with respect to positions and occupancies, in float64, with the given pair-sum backend."""
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', backend)
    calc = DebyeCalculator(device='cpu', dtype=dtype, **kwargs)
    structure = calc._initialize_structures(source)[0]
    if occupancy is not None:
        structure = structure._replace(occupancy=occupancy.to(dtype))
    xyz = structure.xyz.clone().requires_grad_(True)
    occ = structure.occupancy.clone().requires_grad_(True)
    iq = calc.compute_iq(structure._replace(xyz=xyz, occupancy=occ), partial=partial)
    (iq * torch.linspace(0.5, 1.5, iq.numel(), dtype=iq.dtype)).sum().backward()
    return iq.detach().double(), xyz.grad.double(), occ.grad.double()


@needs_numba
@pytest.mark.parametrize('dtype, tolerance', [(torch.float64, 1e-12), (torch.float32, 2e-5)])
@pytest.mark.parametrize('kwargs, partial, random_occupancy', [
    ({}, None, False),
    ({}, None, True),
    ({'rthres': 2.0}, None, True),
    ({}, 'Co-O', True),
    ({}, 'O-O', False),
])
def test_numba_kernels_match_torch(monkeypatch, dtype, tolerance, kwargs, partial, random_occupancy):
    source = particle(12.0)
    occupancy = None
    if random_occupancy:
        occupancy = torch.rand(len(source[0]), dtype=torch.float64, generator=torch.Generator().manual_seed(0)) + 0.5
    reference = iq_and_gradients(monkeypatch, 'torch', torch.float64, source, partial, occupancy, **kwargs)
    result = iq_and_gradients(monkeypatch, 'numba', dtype, source, partial, occupancy, **kwargs)
    for value, expected in zip(result, reference):
        assert relative_error(value.numpy(), expected.numpy()) < tolerance


@needs_numba
def test_numba_kernels_threads_and_batches_do_not_change_results(monkeypatch):
    source = particle(12.0)
    reference = iq_and_gradients(monkeypatch, 'numba', torch.float64, source, num_threads=1)
    for kwargs in (dict(num_threads=4), dict(num_threads=3, batch_size=50_000)):
        result = iq_and_gradients(monkeypatch, 'numba', torch.float64, source, **kwargs)
        for value, expected in zip(result, reference):
            assert relative_error(value.numpy(), expected.numpy()) < 1e-13


@needs_numba
def test_numba_kernels_report_progress_and_cancel(monkeypatch):
    from debyecalculator.debye_calculator import CalculationCancelled
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', 'numba')
    calc = DebyeCalculator(device='cpu', batch_size=50_000)
    structure = calc._initialize_structures(particle(12.0))[0]
    fractions = []
    calc.progress_callback = fractions.append
    calc.compute_iq(structure)
    assert len(fractions) > 1 and fractions[-1] == 1.0
    calc.progress_callback = lambda fraction: fraction < 0.5
    with pytest.raises(CalculationCancelled):
        calc.compute_iq(structure)


@needs_numba
def test_numba_kernels_reject_distances_outside_the_grid():
    positions = np.array([0.0, 10.0])
    occupancy = np.ones(2)
    with pytest.raises(ValueError, match='outside the distance grid'):
        numba_pair_sum.spread_moments(positions, positions * 0, positions * 0, occupancy,
                                      positions, positions * 0, positions * 0, occupancy,
                                      0, 1, True, 1.0, 0.0, np.zeros((5, 4)))



@needs_numba
@pytest.mark.skipif(sys.platform == 'win32' or os.geteuid() == 0, reason='needs POSIX permissions and a non-root user')
def test_numba_kernels_work_without_a_writable_cache(tmp_path):
    package = tmp_path / 'read_only'
    package.mkdir()
    shutil.copy(numba_pair_sum.__file__, package)
    package.chmod(0o555)
    script = (
        'import numpy as np, numba_pair_sum as m\n'
        'x = np.array([0.0, 1.0]); o = np.ones(2); h = np.zeros((40, 4))\n'
        'm.spread_moments(x, x * 0, x * 0, o, x, x * 0, x * 0, o, 0, 2, True, 32.0, 0.0, h)\n'
        'print(h[:, 0].sum())\n'
    )
    unwritable = str(package / 'home')
    environment = {**os.environ, 'PYTHONPATH': str(package), 'HOME': unwritable, 'XDG_CACHE_HOME': unwritable}
    environment.pop('NUMBA_CACHE_DIR', None)
    try:
        result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=environment, capture_output=True,
                                text=True)
    finally:
        package.chmod(0o755)
    assert result.returncode == 0, result.stderr
    assert float(result.stdout) == 1.0

def test_pair_backend_selection(monkeypatch):
    calc = DebyeCalculator(device='cpu')
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', 'torch')
    assert not calc._uses_numba_pair_sum()
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', 'fortran')
    with pytest.raises(ValueError):
        calc._uses_numba_pair_sum()
    monkeypatch.setattr(numba_pair_sum, 'AVAILABLE', False)
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', 'auto')
    assert not calc._uses_numba_pair_sum()
    monkeypatch.setenv('DEBYECALCULATOR_PAIR_BACKEND', 'numba')
    with pytest.raises(ImportError, match='debyecalculator\\[numba\\]'):
        calc._uses_numba_pair_sum()


# -- compatibility with 1.0.x ----------------------------------------------------------------------------------------

def test_constructor_keeps_parameter_order_of_1_0():
    import inspect
    parameters = list(inspect.signature(DebyeCalculator.__init__).parameters)[1:]
    assert parameters[:18] == ['qmin', 'qmax', 'qstep', 'qdamp', 'rmin', 'rmax', 'rstep', 'rthres', 'biso', 'device',
                               'batch_size', 'lorch_mod', 'radiation_type', 'rad_type', 'profile', '_max_batch_size',
                               '_lightweight_mode', 'dtype']


@pytest.mark.parametrize('batch_size', [None, 1_000])
def test_direct_pair_sum_matches_brute_force_and_grid(batch_size):
    source = particle(8.0)
    direct = DebyeCalculator(device='cpu', dtype=torch.float64, pair_sum='direct', batch_size=batch_size)
    structure = direct._initialize_structures(source)[0]
    pair_iq, _ = direct._compute_iq_parts(structure, include_self_scattering=False)
    assert relative_error(pair_iq.cpu().numpy(), brute_force_pair_iq(direct, source)) < 1e-12

    grid = DebyeCalculator(device='cpu', dtype=torch.float64)
    for name in 'isfg':
        assert relative_error(getattr(direct._get_all(source), name), getattr(grid._get_all(source), name)) < 1e-8


def test_direct_pair_sum_gradients():
    calc = DebyeCalculator(device='cpu', dtype=torch.float64, pair_sum='direct')
    structure = calc._initialize_structures(particle(8.0))[0]
    occupancy = torch.ones(len(structure.elements), dtype=torch.float64)
    grad_xyz, _ = gradients(calc, structure, occupancy, reference=False)
    ref_xyz, _ = gradients(calc, structure, occupancy, reference=True)
    assert (grad_xyz - ref_xyz).norm() / ref_xyz.norm() < 1e-12


def test_batch_size_none_is_automatic():
    assert DebyeCalculator(device='cpu')._effective_batch_size() == 3_000_000
    assert DebyeCalculator(device='cpu', pair_sum='direct')._effective_batch_size() == 10_000
    assert DebyeCalculator(device='cpu', batch_size=50_000)._effective_batch_size() == 50_000
    with pytest.raises(ValueError):
        DebyeCalculator(device='cpu', pair_sum='other')
    with pytest.raises(ValueError):
        DebyeCalculator(device='cpu', num_threads=0)


def test_thread_setting_is_restored_after_overlapping_calls():
    from concurrent.futures import ThreadPoolExecutor
    source = particle(14.0)  # enough pairs for the threaded path
    before = torch.get_num_threads()
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(lambda _: DebyeCalculator(device='cpu').iq(source), range(8)))
    assert torch.get_num_threads() == before


def test_single_thread_leaves_torch_settings_untouched(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: calls.append(n))
    DebyeCalculator(device='cpu', num_threads=1).iq(particle(14.0))
    assert calls == []


@pytest.mark.parametrize('version, warns', [('2.14.1', True), ('2.15.0rc1', False), ('2.15.0', False), ('2.16.0.dev20261020', False), ('2.14.1+cpu', True)])
def test_mps_warning_for_pytorch_before_2_15(monkeypatch, version, warns):
    import warnings
    from debyecalculator.debye_calculator import _warn_if_slow_mps_torch
    monkeypatch.setattr(torch, '__version__', version)
    monkeypatch.setattr(sys, 'version_info', (3, 12, 0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _warn_if_slow_mps_torch()
    assert any('PyTorch 2.15' in str(w.message) for w in caught) == warns


@pytest.mark.parametrize('python_version', [(3, 8, 20), (3, 9, 23)])
def test_no_mps_warning_where_pytorch_2_15_cannot_be_installed(monkeypatch, python_version):
    import warnings
    from debyecalculator.debye_calculator import _warn_if_slow_mps_torch
    monkeypatch.setattr(torch, '__version__', '2.4.1')
    monkeypatch.setattr(sys, 'version_info', python_version)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _warn_if_slow_mps_torch()
    assert not any('PyTorch 2.15' in str(w.message) for w in caught)


def test_mps_warning_only_for_mps(monkeypatch):
    import warnings
    monkeypatch.setattr(torch, '__version__', '2.14.1')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        DebyeCalculator(device='cpu')
    assert not any('PyTorch 2.15' in str(w.message) for w in caught)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs an Apple GPU')
def test_mps_warning_from_constructor(monkeypatch):
    monkeypatch.setattr(torch, '__version__', '2.14.1')
    monkeypatch.setattr(sys, 'version_info', (3, 12, 0))
    with pytest.warns(UserWarning, match='PyTorch 2.15'):
        DebyeCalculator(device='mps')


# -- fused GPU kernels: helpers ---------------------------------------------------------------------------------------

from debyecalculator.debye_calculator import CalculationCancelled


def with_backend(backend, **kwargs):
    calc = DebyeCalculator(device='cpu', **kwargs)
    calc._pair_backend = backend
    return calc


def pair_iq_and_gradients(calc, structure, occupancy, partial=None):
    xyz = structure.xyz.detach().clone().requires_grad_(True)
    occ = occupancy.to(calc.dtype).clone().requires_grad_(True)
    pair_iq, _ = calc._compute_iq_parts(structure._replace(xyz=xyz, occupancy=occ), partial=partial,
                                        include_self_scattering=False)
    weights = torch.linspace(0.5, 1.5, pair_iq.numel(), dtype=pair_iq.dtype, device=pair_iq.device)
    (pair_iq * weights).sum().backward()
    return pair_iq.detach().cpu().double(), xyz.grad.cpu().double(), occ.grad.cpu().double()


# -- fused Metal kernels (debyecalculator/metal_pair_sum.py) ---------------------------------------------------------

def _metal_available():
    try:
        from debyecalculator import metal_pair_sum
        return metal_pair_sum.library() is not None
    except Exception:
        return False


metal = pytest.mark.skipif(not _metal_available(), reason='Metal kernels need an Apple GPU and PyTorch 2.6 or later')


needs_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(getattr(torch, 'mps', None), 'compile_shader')),
    reason='needs an Apple GPU and PyTorch 2.6 or later')


@needs_mps
def test_metal_kernels_pass_their_self_test_on_apple_gpus():
    # The other Metal tests skip when the kernels are unavailable, so a failing self-test shows here
    from debyecalculator import metal_pair_sum
    assert metal_pair_sum.library() is not None, f'Metal kernels unavailable: {metal_pair_sum.unavailable_reason()}'


@needs_mps
def test_metal_kernels_fall_back_when_their_self_test_fails(monkeypatch):
    from debyecalculator import metal_pair_sum

    def wrong_results():
        raise RuntimeError('self-test failed for moments: relative error 1.0e+00')

    monkeypatch.setattr(metal_pair_sum, '_library', None)
    monkeypatch.setattr(metal_pair_sum, '_unavailable', None)
    monkeypatch.setattr(metal_pair_sum, '_self_test', wrong_results)
    calc = DebyeCalculator(device='mps')
    xyz, occupancy = torch.rand((4, 3), device='mps'), torch.ones(4, device='mps')
    calc._pair_backend = 'auto'
    assert calc._metal_pair_kernels(xyz, occupancy) is None
    calc._pair_backend = 'metal'
    with pytest.raises(RuntimeError, match='self-test failed'):
        calc._metal_pair_kernels(xyz, occupancy)


def test_metal_histogram_widens_only_when_a_bin_could_wrap_around():
    from debyecalculator.metal_pair_sum import fixed_point_words
    scale = 2.0 ** 31
    assert fixed_point_words(2 ** 33 - 1, 1.0, scale) == 2
    assert fixed_point_words(2 ** 33, 1.0, scale) == 3
    assert fixed_point_words(2 ** 34 - 1, 1.0, scale / 2) == 2
    assert fixed_point_words(0, 1.0, scale) == 2


@metal
@pytest.mark.parametrize('words', [2, 3])
def test_metal_histogram_carries(words):
    # A bin moment that holds the largest value of its width must carry: from the low into the high word (64 bits),
    # and from the middle into the third word (96 bits)
    from debyecalculator import metal_pair_sum
    lib = metal_pair_sum.library()
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device='mps')
    occupancy = torch.ones(2, device='mps')
    indices = torch.arange(2, device='mps', dtype=torch.int64)
    n_nodes, dr, scale = 40, 1.0 / 32, 2.0 ** 31
    bin_of_pair = 32  # distance 1 at dr = 1/32: s = 0, so only moment 0 gets the pair
    hist = torch.zeros((1, n_nodes * 4 * words), device='mps', dtype=torch.int32)
    start = 0.0
    for word in range(words - 1):  # all but the top word at 0xFFFFFFFF
        hist[0, bin_of_pair * 4 * words + word] = -1
        start += (2.0 ** 32 - 1) * 2.0 ** (32 * word)
    error = torch.zeros(1, device='mps', dtype=torch.int32)
    lib.spread_pairs(xyz.reshape(-1), occupancy, indices, indices, hist[0], error, 0, 2, 2, 1, 0, 1, 1.0 / dr, 0.0,
                     n_nodes, scale, words, threads=[2, 1])
    assert error.item() == 0
    moments = metal_pair_sum.fixed_point_to_float(hist, scale, words).view(n_nodes, 4)
    assert moments[bin_of_pair, 0].item() == pytest.approx((start + scale) / scale, rel=1e-15)
    assert moments.sum().item() == moments[bin_of_pair, 0].item()


def mps_source(radius):
    elements, xyz = particle(radius)
    return elements, xyz.astype(np.float32)


@metal
@pytest.mark.parametrize('kwargs, partial, uniform', [
    (dict(), None, True),
    (dict(), None, False),
    (dict(rthres=2.5), None, False),
    (dict(), 'Co-O', True),
])
def test_metal_kernels_match_float64(kwargs, partial, uniform):
    source = mps_source(10.0)
    reference = DebyeCalculator(device='cpu', dtype=torch.float64, **kwargs)
    reference._pair_backend = 'torch'
    calc = DebyeCalculator(device='mps', dtype=torch.float32, **kwargs)
    calc._pair_backend = 'metal'
    structure_ref = reference._initialize_structures(source)[0]
    structure = calc._initialize_structures(source)[0]
    assert calc._metal_pair_kernels(structure.xyz, structure.occupancy) is not None
    n = len(structure.elements)
    occupancy = torch.ones(n, dtype=torch.float64) if uniform else \
        torch.rand(n, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 0.5 + 0.5
    got = pair_iq_and_gradients(calc, structure, occupancy.float().to('mps'), partial)
    want = pair_iq_and_gradients(reference, structure_ref, occupancy, partial)
    for g, w in zip(got, want):
        assert (g.cpu() - w).norm() / w.norm() < 1e-4


@metal
def test_metal_kernels_report_progress_and_cancel():
    source = mps_source(12.0)
    calc = DebyeCalculator(device='mps', batch_size=20_000)
    calc._pair_backend = 'metal'
    fractions = []
    calc.progress_callback = fractions.append
    calc.iq(source)
    assert len(fractions) > 1 and fractions[-1] == pytest.approx(1.0)
    calc.progress_callback = lambda fraction: False
    with pytest.raises(CalculationCancelled):
        calc.iq(source)


@metal
def test_metal_kernels_fall_back_for_negative_occupancy():
    calc = DebyeCalculator(device='mps')
    calc._pair_backend = 'metal'
    xyz = torch.zeros((4, 3), device='mps')
    assert calc._metal_pair_kernels(xyz, torch.ones(4, device='mps')) is not None
    assert calc._metal_pair_kernels(xyz, torch.tensor([1.0, -0.5, 1.0, 1.0], device='mps')) is None
    calc._pair_backend = 'torch'
    assert calc._metal_pair_kernels(xyz, torch.ones(4, device='mps')) is None


# -- NVIDIA GPUs: PyTorch on CUDA and the fused Triton kernels (debyecalculator/triton_pair_sum.py) -----------------

def _triton_available():
    try:
        from debyecalculator import triton_pair_sum
        return triton_pair_sum.library() is not None
    except Exception:
        return False


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs an NVIDIA GPU')
triton_kernels = pytest.mark.skipif(not _triton_available(), reason='Triton kernels need an NVIDIA GPU and Triton')


@cuda
def test_triton_kernels_are_available_on_cuda():
    from debyecalculator import triton_pair_sum
    assert triton_pair_sum.library() is not None, f'Triton kernels unavailable: {triton_pair_sum.unavailable_reason()}'


@cuda
@pytest.mark.parametrize('backend', ['torch', 'triton'])
@pytest.mark.parametrize('dtype, tolerance', [(torch.float32, 1e-5), (torch.float64, 1e-10)])
@pytest.mark.parametrize('kwargs, partial, uniform', [
    (dict(), None, True),
    (dict(), None, False),
    (dict(rthres=2.5), None, False),
    (dict(), 'Co-O', True),
    (dict(), 'O-O', False),
])
def test_cuda_backends_match_float64(backend, dtype, tolerance, kwargs, partial, uniform):
    if backend == 'triton' and not _triton_available():
        pytest.skip('Triton kernels unavailable')
    source = particle(10.0)
    reference = with_backend('torch', dtype=torch.float64, **kwargs)
    calc = DebyeCalculator(device='cuda', dtype=dtype, **kwargs)
    calc._pair_backend = backend
    structure_ref = reference._initialize_structures(source)[0]
    structure = calc._initialize_structures(source)[0]
    expected = backend == 'triton'
    assert (calc._triton_pair_kernels(torch.float64, structure.xyz, structure.occupancy) is not None) == expected
    n = len(structure.elements)
    occupancy = torch.ones(n, dtype=torch.float64) if uniform else \
        torch.rand(n, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 0.5 + 0.5
    got = pair_iq_and_gradients(calc, structure, occupancy.to(device='cuda', dtype=dtype), partial)
    want = pair_iq_and_gradients(reference, structure_ref, occupancy, partial)
    for g, w in zip(got, want):
        assert (g - w).norm() / w.norm() < tolerance


@triton_kernels
def test_triton_kernels_match_torch_cuda_on_threaded_sizes():
    source = particle(14.0)
    results = {}
    for backend in ('torch', 'triton'):
        calc = DebyeCalculator(device='cuda', dtype=torch.float64, batch_size=50_000)
        calc._pair_backend = backend
        structure = calc._initialize_structures(source)[0]
        occupancy = torch.ones(len(structure.elements), dtype=torch.float64, device='cuda')
        results[backend] = pair_iq_and_gradients(calc, structure, occupancy)
    for g, w in zip(results['triton'], results['torch']):
        assert (g - w).norm() / w.norm() < 1e-10


@triton_kernels
def test_triton_kernels_report_progress_and_cancel():
    source = particle(12.0)
    calc = DebyeCalculator(device='cuda', batch_size=20_000)
    calc._pair_backend = 'triton'
    fractions = []
    calc.progress_callback = fractions.append
    calc.iq(source)
    assert len(fractions) > 1 and fractions[-1] == pytest.approx(1.0)
    calc.progress_callback = lambda fraction: False
    with pytest.raises(CalculationCancelled):
        calc.iq(source)
