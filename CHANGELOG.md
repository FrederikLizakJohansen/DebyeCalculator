# Changelog

## Unreleased

### Added
- The optional `numba` extra (`pip install "debyecalculator[numba]"`) installs Numba, and the grid pair sum and its
  gradient then run in compiled kernels on CPU. For 107,000 atoms on a 12-thread laptop CPU, I(Q) is 5-9x faster and
  I(Q) with gradients 6-10x faster. Results and gradients agree with the PyTorch code to ~1e-14 in float64 and to
  round-off in float32. The environment variable `DEBYECALCULATOR_PAIR_BACKEND` (`auto`, `numba`, `torch`) selects the
  code.
- Fused kernels for the grid pair sum and its gradient on GPUs: Metal on Apple GPUs (`device='mps'`, float32) and
  Triton on NVIDIA GPUs (`device='cuda'`, float32 and float64). They are part of the package, compiled at run time
  and used automatically when available and a small self-test against a float64 reference passes on first use;
  otherwise the PyTorch code runs as before. `DEBYECALCULATOR_PAIR_BACKEND`
  also accepts `metal` and `triton`. With PyTorch 2.15, I(Q) with gradients for 112,331 atoms is 23x faster on an
  Apple M3 Max and 26-34x faster on an A100. Results and gradients agree with the PyTorch code to ~1e-14 in float64
  and to round-off in float32.
- `device='mps'` with PyTorch before 2.15 issues a `UserWarning` recommending an upgrade: with PyTorch 2.15, G(r) on
  Apple GPUs is 2.7-3.5x faster for particles of 4,000-150,000 atoms (Apple M3 Max, float32), where with 2.14 it is no
  faster than the CPU. PyTorch 2.15 needs Python 3.10 or later, so Python 3.8 and 3.9 get no warning.

### Fixed
- The self-scattering term is summed per element, so its memory no longer grows with atoms × Q values (about 1.4 KB
  per atom before). Particles above roughly 30 million atoms now work on MPS, and results are unchanged.
- `lorch_mod=True` applies the Lorch window M(Q) = sin(πQ/Qmax) / (πQ/Qmax). The window had an extra factor of π
  in its argument, so it crossed zero at Qmax/π, turned negative above it and damped G(r) too strongly. G(r) with
  `lorch_mod=True` changes; all other results are unchanged.

## 1.1.1

### Added
- The 3D structure viewer can show the selected nanoparticle independently of plot visibility, or show input,
  primitive, conventional, Niggli-reduced and LLL-reduced unit cells with lattice outlines and boundary atoms.
- The 3D viewer has a center control, and its Structures-tab button toggles between showing and hiding the view.
- Particles above 5,000 atoms use a clearly labelled performance mode that renders a 4,000-atom outer shell;
  scattering calculations and particle exports continue to use every atom.
- All element-pair partials can be plotted with or without the total curve.

### Fixed
- Structure and experimental-data lists use the available vertical space to show more imported files.
- Long cursor readouts, status messages, particle labels and structure names no longer increase the GUI window width. Cursor readouts are elided on screen and remain available in full as a tooltip.
- Unit-cell edges are depth-layered so the rear edges pass behind atoms and the front edges pass over them.
- 3D rotation redraws, rapidly changed structure selections and multi-file imports do less duplicate work.
- Closing the GUI during a long structure operation waits for the worker to finish safely.

## 1.1.0

### Upgrading from 1.0.x
Code written for 1.0.x runs unchanged: function signatures, return types and the constructor's parameter order are the same, generated nanoparticles are bit-identical, and results agree with 1.0.14 within floating-point precision. `pair_sum='direct'` reproduces 1.0.14 to ~1e-15 in float64. Python 3.7 is no longer supported; pip reads `Requires-Python: >=3.8,<3.15` and keeps Python 3.7 users on 1.0.14. The README section "Upgrading from 1.0.x" lists every change in behaviour.

### Performance
- The Debye sum spreads pair weights onto a distance grid with cubic Lagrange interpolation and evaluates the sum on the grid nodes. G(r) for 3,833 atoms takes 0.07 s on a 12-thread laptop CPU (10 s in 1.0.14); 190,000 atoms take about 2 minutes.
- Calculation memory is bounded by `batch_size` and independent of particle size.
- Nanoparticle generation uses a k-d tree bond search and vectorised supercell construction (97,000 atoms: 67 s → 1 s). Generated particles are identical to 1.0.14.

### Gradients
- I(Q), S(Q), F(Q) and G(r) are differentiable with respect to atomic positions at any particle size. The backward pass of the pair sum is computed analytically on the distance grid, with the same memory bound as the forward pass. In 1.0.14, autograd worked through the direct pair sum but stored every pair × Q intermediate (about 1 GB per 1.5 million pairs in float32).
- Results converted to NumPy (`keep_on_device=False`) are detached, so positions with `requires_grad=True` no longer raise an error there.

### Changed
- Supports Python 3.8–3.14, numpy 2 and ase ≥ 3.23 (tested with Python 3.8, 3.10, 3.13 and 3.14, numpy up to 2.5, ase up to 3.29). Python 3.7 is no longer supported; pip keeps Python 3.7 users on 1.0.14 (`Requires-Python: >=3.8,<3.15`).
- Dependency versions have lower bounds only; `prettytable` is no longer pinned to 3.0.0.
- `batch_size` still counts atom pairs per batch (shared between CPU threads). Its default `None` chooses 3,000,000 pairs for the grid pair sum and 10,000 for the direct pair sum; in 1.0.14 the default was 10,000 and `None` meant 4,000.
- On the CPU, the pair sum runs in a thread pool; PyTorch's process-wide thread count is 1 while it runs and is restored afterwards, also for overlapping calls.
- `StructureTuple.triu_indices` and `StructureTuple.unique_inverse` are `None`; pairs are enumerated per batch.
- Results of the default grid pair sum differ from 1.0.14 by at most ~3e-6 (float32) and ~1e-9 (float64) relative to each function's maximum.

### Fixed
- `.xyz` files with an occupancy column (five columns) load.
- Nanoparticle generation works with ase ≥ 3.23 (`Atoms.center` is called with a point); particles are identical across ase versions.
- An unsupported structure type raises `TypeError` instead of `NameError` when pymatgen is not installed.
- The benchmark utility locates its reference files without the deprecated `pkg_resources`.

### Added
- `pair_sum='direct'`: the 1.0.x pair sum, for exact reproduction of earlier results.
- `num_threads`: number of CPU threads for the pair sum; `num_threads=1` leaves PyTorch's thread settings untouched.
- Desktop app (`pip install "debyecalculator[gui]"`, `debyecalculator-gui`): live-updating I(Q), S(Q), F(Q) and G(r) for several structures, co-plotting modes, element-pair partials, comparison with experimental data, 2θ axis, 3D particle view, light and dark theme, and export of data, figures, particles and sessions.
- `DebyeCalculator.progress_callback` and `CalculationCancelled` for progress reporting and cancellation of long calculations.
- CI on Python 3.8–3.14 (Linux) and 3.10/3.14 (Windows, macOS).
- `paper/benchmark/run_benchmark.py`: timing and pattern comparison of a release against the current source on CPU and GPU.
