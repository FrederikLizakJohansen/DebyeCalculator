import os
import re
import math
import tempfile
from io import BytesIO
import zipfile
import sys
import base64
import hashlib
import time
import yaml
import importlib.resources
import warnings
import threading
import contextlib
from glob import glob
from datetime import datetime, timezone
from typing import Union, Tuple, Any, List, Type, Optional
from collections import namedtuple

# Handle import of torch (prerequisite)
try:
    import torch
    from torch import cdist
    from torch.nn.functional import pdist
except ModuleNotFoundError:
    raise ImportError(
        "\n\nDebyeCalculator requires PyTorch, which is not installed. "
        "Please install PyTorch before using DebyeCalculator. "
        "Follow the instructions on the official PyTorch website: "
        "https://pytorch.org/get-started/locally/. "
        "For more information about DebyeCalculator, visit the GitHub repository: "
        "https://github.com/FrederikLizakJohansen/DebyeCalculator"
    )


import numpy as np
import matplotlib.pyplot as plt

# Optional native CPU kernels for the grid pair sum (see kernels/README.md): 'rust' (debyecalculator_kernels).
# Without them the pair sum runs in PyTorch, as before. The environment variable
# DEBYECALCULATOR_PAIR_BACKEND selects 'auto' (default: rust, else torch on CPU; the fused Metal or Triton kernels
# on MPS or CUDA, see debyecalculator/metal_pair_sum.py and triton_pair_sum.py), 'rust', 'metal', 'triton' or 'torch'
_NATIVE_BACKENDS = {}
for _backend, _module_name in (('rust', 'debyecalculator_kernels'),):
    try:
        _module = importlib.import_module(_module_name)
    except ImportError:
        continue
    if getattr(_module, 'INTERFACE_VERSION', None) == 1:
        _NATIVE_BACKENDS[_backend] = _module

from ase import Atoms
from ase.io import read, write
from ase.build import make_supercell
from ase.build.tools import sort as ase_sort

from debyecalculator.utility.profiling import Profiler
from debyecalculator.utility.generate import generate_nanoparticles, load_elements_info

import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from ipywidgets import HBox, VBox, Layout
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

try:
    from pymatgen.core import Structure
    pymatgen_available = True
except ImportError:
    Structure = None
    pymatgen_available = False

# NamedTuple definitions
StructureTuple = namedtuple('StructureTuple', 'elements size occupancy xyz triu_indices unique_inverse unique_form_factors form_avg_sq structure_inverse')
IqTuple = namedtuple('IqTuple', 'q i')
SqTuple = namedtuple('SqTuple', 'q s')
FqTuple = namedtuple('FqTuple', 'q f')
GrTuple = namedtuple('GrTuple', 'r g')
AllTuple = namedtuple('AllTuple', 'r q i s f g')

ArrayLike = Union[np.ndarray, torch.Tensor]
IntArrayLike = Union[List[int], np.ndarray, torch.Tensor]

if pymatgen_available:
    StructureSourceType = Union[
        Tuple[List[str], ArrayLike],
        Tuple[IntArrayLike, ArrayLike],
        List[Tuple[List[str], ArrayLike]],
        List[Tuple[IntArrayLike, ArrayLike]],
        str,
        List[str],
        Atoms,
        List[Atoms],
        Structure,
        List[Structure],
    ]
else:
    StructureSourceType = Union[
        Tuple[List[str], ArrayLike],
        Tuple[IntArrayLike, ArrayLike],
        List[Tuple[List[str], ArrayLike]],
        List[Tuple[IntArrayLike, ArrayLike]],
        str,
        List[str],
        Atoms,
        List[Atoms],
    ]

_THREADS_LOCK = threading.Lock()
_THREADS_STATE = {'active': 0, 'saved': None}


@contextlib.contextmanager
def _single_intra_op_thread():
    """
    Set PyTorch's process-wide intra-op thread count to 1 while threaded pair sums run, and restore the value from
    before the first of any overlapping calls once the last one finishes.
    """
    with _THREADS_LOCK:
        if _THREADS_STATE['active'] == 0:
            _THREADS_STATE['saved'] = torch.get_num_threads()
            torch.set_num_threads(1)
        _THREADS_STATE['active'] += 1
    try:
        yield
    finally:
        with _THREADS_LOCK:
            _THREADS_STATE['active'] -= 1
            if _THREADS_STATE['active'] == 0:
                torch.set_num_threads(_THREADS_STATE['saved'])


def _warn_if_slow_mps_torch(stacklevel: int = 3) -> None:
    """
    Warn when device='mps' runs with a PyTorch release before 2.15, whose MPS backend runs the pair sum several times
    slower (2.7-3.5x for 4,000-150,000 atoms on an M3 Max).
    """
    major, minor = (int(part) for part in re.match(r'(\d+)\.(\d+)', str(torch.__version__)).groups())
    if (major, minor) < (2, 15):
        warnings.warn(
            f"PyTorch {torch.__version__} is installed. On Apple GPUs (device='mps'), DebyeCalculator runs "
            "about 3 times faster with PyTorch 2.15 or later for particles above a few thousand atoms. "
            "Upgrade with: pip install --upgrade torch",
            UserWarning,
            stacklevel=stacklevel,
        )


class CalculationCancelled(Exception):
    """
    Raised when a progress callback of DebyeCalculator returns False.
    """


class _Progress:
    """
    Thread-safe counter of completed pair-sum batches that reports to a progress callback.
    """

    def __init__(self, total: int, callback):
        self.total = max(1, total)
        self.callback = callback
        self.done = 0
        self.cancelled = False
        self._lock = threading.Lock()

    def step(self) -> None:
        with self._lock:
            self.done += 1
            if not self.cancelled and self.callback(self.done / self.total) is False:
                self.cancelled = True
            if self.cancelled:
                raise CalculationCancelled()

class _Grid:
    """
    Batches and distance grid of a pair sum (see DebyeCalculator._compute_iq_parts).
    """

    def __init__(self, jobs, atom_indices, n_element_pairs, n_nodes, dr, acc_dtype, q, n_threads):
        self.jobs = jobs
        self.atom_indices = atom_indices
        self.n_element_pairs = n_element_pairs
        self.n_nodes = n_nodes
        self.dr = dr
        self.acc_dtype = acc_dtype
        self.q = q
        self.n_threads = n_threads


class _GridPairSum(torch.autograd.Function):
    """
    S_t(q) = sum over atom pairs p of element pair t of w_p sinc(q d_p), with w_p = o_i o_j.

    The forward pass evaluates the sums on the distance grid. The backward pass computes the gradients with respect to
    positions and occupancies analytically from the incoming gradient g_t(q):

        dL/dx_i = sum_j w_ij h_t(d_ij) (x_i - x_j) / d_ij,   h_t(d) = sum_q g_t(q) (cos(q d) - sinc(q d)) / d
        dL/do_i = sum_j o_j k_t(d_ij),                        k_t(d) = sum_q g_t(q) sinc(q d)

    with h_t and k_t tabulated on the grid nodes and interpolated per pair with the cubic stencil of the forward pass.
    Memory stays bounded by the batch size, as in the forward pass.
    """

    @staticmethod
    def forward(ctx, xyz, occupancy, calc, grid):
        ctx.calc, ctx.grid = calc, grid
        ctx.save_for_backward(xyz, occupancy)
        return calc._grid_pair_sums(xyz, occupancy, grid)

    @staticmethod
    def backward(ctx, grad_sums):
        xyz, occupancy = ctx.saved_tensors
        grad_xyz, grad_occupancy = ctx.calc._grid_pair_sums_backward(
            xyz, occupancy, ctx.grid, grad_sums, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return grad_xyz, grad_occupancy, None, None


class DebyeCalculator:
    """
    Calculate the scattering intensity I(Q) through the Debye scattering equation, the Total Scattering Structure Function S(Q), 
    the Reduced Total Scattering Function F(Q), and the Reduced Atomic Pair Distribution Function G(r) for a given atomic structure.

    Faster CPU calculations (optional): the separate Rust package debyecalculator-kernels makes the pair sum and its
    gradient about 9-30x faster on CPU for large particles, with the same results. It is used automatically once
    installed (needs a Rust toolchain, https://rustup.rs):
        pip install "debyecalculator-kernels @ git+https://github.com/FrederikLizakJohansen/DebyeCalculator#subdirectory=kernels"
    On GPUs, fused Metal (MPS) and Triton (CUDA) kernels are used automatically. See the README, "Faster calculations
    with native kernels".
    """

    def __init__(
        self,
        qmin: float = 1.0,
        qmax: float = 30.0,
        qstep: float = None,
        qdamp: float = 0.04,
        rmin: float = 0.0,
        rmax: float = 20.0,
        rstep: float = 0.01,
        rthres: float = 0.0,
        biso: float = 0.3,
        device: str = 'cuda',
        batch_size: Union[int, None] = None,
        lorch_mod: bool = False,
        radiation_type: str = None,
        rad_type: str = None,
        profile: bool = False,
        _max_batch_size: int = 4000,
        _lightweight_mode: bool = False,
        dtype: torch.dtype = torch.float32,
        pair_sum: str = 'grid',
        num_threads: Union[int, None] = None,
        _spread_step_factor: Union[float, None] = None,
    ) -> None:
        """
        Initialize a DebyeCalculator instance with specified parameters.

        Args:
            qmin (float): Minimum q-value for the scattering calculation. Default is 1.0.
            qmax (float): Maximum q-value for the scattering calculation. Default is 30.0.
            qstep (float): Step size for the q-values in the scattering calculation. Default is None, and is calculated as [pi / (rmax + rstep)] if not provided.
            qdamp (float): Damping parameter caused by the truncated Q-range of the Fourier transformation. Default is 0.04.
            rmin (float): Minimum r-value for the pair distribution function (PDF) calculation. Default is 0.0.
            rmax (float): Maximum r-value for the PDF calculation. Default is 20.0.
            rstep (float): Step size for the r-values in the PDF calculation. Default is 0.01.
            rthres (float): Threshold value for exclusion of distances below this value in the scattering calculation. Default is 0.0.
            biso (float): Debye-Waller isotropic atomic displacement parameter. Default is 0.3.
            device (str): Device to use for computations ('cuda' for CUDA-enabled GPU's or 'cpu' for CPU)
            batch_size (int or None): Number of atom pairs processed per batch (shared between CPU threads); this bounds the memory use. Default is None, which chooses 3,000,000 for pair_sum='grid' and 10,000 for pair_sum='direct'.
            lorch_mod (bool): Flag to enable Lorch modification. Default is False.
            radiation_type (str): Type of radiation for form factor calculations ('xray' or 'neutron'). Default is 'xray'
            rad_type (str): Alias for 'radiation_type'. Default is 'xray'.
            profile (bool): Activate profiler. Default is False.
            dtype (torch.dtype): Data type for tensors. 32-bit and 64-bit floats are currently supported. Default is torch.float32.
            pair_sum (str): Algorithm of the pair sum. 'grid' (default) spreads the pairs onto a distance grid (relative
                deviation from the exact sum ~1e-7 in float32 and ~1e-10 in float64); 'direct' evaluates sinc(Q d) for every
                pair, as in versions 1.0.x.
            num_threads (int or None): Number of CPU threads for the pair sum. Default is None, which uses
                torch.get_num_threads(). With more than one thread, PyTorch's process-wide thread count is set to 1 while
                the pair sum runs and restored afterwards; 1 runs the batches sequentially and leaves PyTorch's thread
                settings untouched.
        """

        # Handling CUDA availability
        if device == 'cuda' and not torch.cuda.is_available():
            warnings.warn("Warning: Your system might have a CUDA-enabled GPU, but CUDA is not available. Computations will run on the CPU instead. " \
                          "For optimal performance, please install Pytorch with CUDA support. " \
                          "If you do not have a CUDA-enabled GPU, you can surpress this warning by specifying the 'device' argument as 'cpu'", 
                          UserWarning, 
                          stacklevel=2
                         )
            self.device = 'cpu'
        elif device == 'cpu' and torch.cuda.is_available():
            warnings.warn("Warning: Your system has a CUDA-enabled GPU, but CPU was explicitly specified for computations. " \
                          "To utilise GPU acceleration, omit the 'device' argument or specify 'cuda'", 
                          UserWarning,
                          stacklevel=2
                         )
            self.device = 'cpu'
        else:
            self.device = device
        if self.device == 'mps':
            _warn_if_slow_mps_torch()
            
        # Set parameters
        self.qmin = qmin
        self.qmax = qmax
        self.qstep = qstep
        self.qdamp = qdamp
        self.rmin = rmin
        self.rmax = rmax
        self.rstep = rstep
        self.rthres = rthres
        self.biso = biso
        self.batch_size = batch_size
        self.pair_sum = pair_sum
        self.num_threads = num_threads
        self.lorch_mod = lorch_mod
        self.dtype = dtype

        if radiation_type is not None:
            self.radiation_type = radiation_type
        elif rad_type is not None:
            self.radiation_type = rad_type
        else:
            self.radiation_type = 'xray'

        # Set qstep seperately (Nyquist)
        if qstep is None:
            self.qstep = math.pi / (self.rmax + self.rstep)
        else:
            self.qstep = qstep

        # Parameter constraint assertion
        self.parameter_constraint_assertion()

        # Profiler
        self.profile = profile
        if self.profile:
            self.profiler = Profiler()
        
        # Initialise ranges
        self.q = torch.arange(self.qmin, self.qmax, self.qstep).unsqueeze(-1).to(device=self.device, dtype=self.dtype)
        self.r = torch.arange(self.rmin, self.rmax, self.rstep).unsqueeze(-1).to(device=self.device, dtype=self.dtype)

        self.FORM_FACTOR_COEF = load_elements_info()

        # Form factor coefficients
        self.atomic_numbers_to_elements = {}
        for i, (key, value) in enumerate(self.FORM_FACTOR_COEF.items()):
            if i > 97:
                break
            self.atomic_numbers_to_elements[value[12]] = key

        # Formfactor retrieval lambda
        for k,v in self.FORM_FACTOR_COEF.items():
            if None in v:
                v = [value if value is not None else np.nan for value in v]
            self.FORM_FACTOR_COEF[k] = torch.tensor(v).to(device=self.device, dtype=self.dtype)
        if self.radiation_type.lower() in ['xray', 'x']:
            self.form_factor_func = lambda p: torch.sum(p[:5] * torch.exp(-1*p[6:11] * (self.q / (4*torch.pi)).pow(2)), dim=1) + p[5]
        elif self.radiation_type.lower() in ['neutron', 'n']:
            self.form_factor_func = lambda p: p[11].unsqueeze(-1)
        else:
            # Should not reach this point, here for safety
            raise ValueError("Invalid radiation type")

        # Accepted for compatibility with 1.0.x; batch_size=None chooses the batch size (see _effective_batch_size)
        self._max_batch_size = _max_batch_size
        
        # Lightweight mode
        self._lightweight_mode = _lightweight_mode

        # Distance-grid spacing times q_max (see _compute_iq_parts). The interpolation error scales as its fourth power;
        # None gives ~1e-7 relative error for float32 and ~1e-10 for float64
        self._spread_step_factor = _spread_step_factor

        # Optional callable receiving the completed fraction (0 to 1) of each pair sum; returning False cancels the
        # calculation with CalculationCancelled
        self.progress_callback = None

        # Backend of the grid pair sum on CPU: None follows DEBYECALCULATOR_PAIR_BACKEND (see _native_pair_kernels)
        self._pair_backend = None

    def __repr__(self):
        return (
            f"{self.__class__.__name__} instance:\n"
            f"{'Q-min:':<12} {self.qmin:5.2f}\n"
            f"{'Q-max:':<12} {self.qmax:5.2f}\n"
            f"{'Q-step:':<12} {self.qstep:5.2f}\n"
            f"{'Q-damp:':<12} {self.qdamp:5.2f}\n"
            f"\n"
            f"{'r-min:':<12} {self.rmin:5.2f}\n"
            f"{'r-max:':<12} {self.rmax:5.2f}\n"
            f"{'r-step:':<12} {self.rstep:5.2f}\n"
            f"{'r-thres:':<12} {self.rthres:5.2f}\n"
            f"\n"
            f"{'B-iso:':<12} {self.biso:5.2f}\n"
            f"\n"
            f"{'rad_type:':<12} {self.radiation_type}\n"
            f"{'lorch_mod:':<12} {self.lorch_mod}\n"
            f"\n"
            f"{'batch_size:':<12} {self._effective_batch_size()}\n"
            f"{'pair_sum:':<12} {self.pair_sum}\n"
            f"{'device:':<12} {self.device}\n"
            f"{'profile:':<12} {self.profile}\n"
        )

    def parameter_constraint_assertion(
        self,
    ) -> None:
        """
        Assert that all parameters meet valid constraints.
        Provides warning if certain parameters are not within certain constraints

        Raises:
            ValueError: If any of the parameters violate the specified constraints.
            UserWarning: If any of the specified parameters are not within the specified constraints.
        """

        # Positivity constraints
        if self.qmin < 0:
            raise ValueError("qmin must be non-negative.")
        if self.qmax < 0:
            raise ValueError("qmax must be non-negative.")
        if self.qstep < 0:
            raise ValueError("qstep must be non-negative.")
        if self.qdamp < 0:
            raise ValueError("qdamp must be non-negative.")
        if self.rmin < 0:
            raise ValueError("rmin must be non-negative.")
        if self.rmax < 0:
            raise ValueError("rmax must be non-negative.")
        if self.rstep < 0:
            raise ValueError("rstep must be non-negative.")
        if self.rthres < 0:
            raise ValueError("rthres must be non-negative.")
        if self.biso < 0:
            raise ValueError("biso must be non-negative.")

        # Batch-size constraints
        if self.batch_size is not None and self.batch_size < 0:
            raise ValueError("batch_size must be non-negative.")
        if self.pair_sum not in ('grid', 'direct'):
            raise ValueError("pair_sum must be 'grid' or 'direct'.")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError("num_threads must be at least 1.")

        # Device constraints
        if self.device not in ['cpu', 'cuda', 'mps']:
            raise ValueError("Invalid device")

        # Radiation type constraints
        if self.radiation_type not in ['xray', 'x', 'neutron', 'n']:
            raise ValueError("Invalid radiation type")

        # Optimal qstep UserWarning
        optimal_qstep = (math.pi / (self.rmax + self.rstep))
        if self.qstep > optimal_qstep:
            warnings.warn(
                f"The qstep that was chosen is too large and might result in unwanted signal artifacts. With rmax={self.rmax} and rstep={self.rstep}, consider using qstep<={optimal_qstep:2.3f}.",
                UserWarning
            )
        
        # Dtype
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"Invalid dtype {self.dtype}. Only torch.float32 and torch.float64 are supported."
            )
    
    def update_parameters(
        self,
        **kwargs: Any,
    ) -> None:
        """
        Set or update the parameters of the DebyeCalculator.

        Parameters:
            **kwargs: Arbitrary keyword arguments to update the parameters.

        Raises:
            ValueError: If any of the updated parameters violate the specified constraints.
        """
            
        for k,v in kwargs.items():
            try:
                setattr(self, k, v)
                if k == 'rad_type':
                    setattr(self, 'radiation_type', v)
            except:
                print("Failed to update parameters because of unexpected parameter names")
                return

        # Run constrain assertion
        self.parameter_constraint_assertion()

        # Re-initialise ranges
        if np.any([k in ['qmin','qmax','qstep','rmin', 'rmax', 'rstep', 'device', 'dtype'] for k in kwargs.keys()]):
            self.q = torch.arange(self.qmin, self.qmax, self.qstep).unsqueeze(-1).to(device=self.device, dtype=self.dtype)
            self.r = torch.arange(self.rmin, self.rmax, self.rstep).unsqueeze(-1).to(device=self.device, dtype=self.dtype)
            for key,val in self.FORM_FACTOR_COEF.items():
                self.FORM_FACTOR_COEF[key] = val.to(device=self.device)

        if np.any([k in ['rad_type', 'radiation_type'] for k in kwargs.keys()]):
            if self.radiation_type.lower() in ['xray', 'x']:
                self.form_factor_func = lambda p: torch.sum(p[:5] * torch.exp(-1*p[6:11] * (self.q / (4*torch.pi)).pow(2)), dim=1) + p[5]
            elif self.radiation_type.lower() in ['neutron', 'n']:
                self.form_factor_func = lambda p: p[11].unsqueeze(-1)
            else:
                # Should not reach this point, here for safety
                raise ValueError("Invalid radiation type")


    def _initialise_structure(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        disable_pbar: bool = False,
    ) -> Union[None, StructureTuple, List[StructureTuple]]:

        """
        Initialize a single atomic structure and unique elements form factors from an input file or Atoms object.

        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object, or as a tuple of (atomic_identities, atomic_positions).
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            disable_pbar (bool): Flag to disable the progress bar during nanoparticle generation. Default is False.

        Returns:
            Union[None, StructureTuple, List[StructureTuple]]: The initialized structure(s) as StructureTuple or list of StructureTuple objects.

        Raises:
            TypeError: If the structure source is of an invalid type.
            IOError: If there is an issue loading the structure from the specified file.
            ValueError: If the file extension is not valid or when providing .cif data file, radii is not provided.
        """

        def is_valid_str_tuple(t: Tuple[List[str], ArrayLike]) -> bool:
            check_len = len(t) == 2
            check_type = isinstance(t[0], list) and isinstance(t[1], (np.ndarray, torch.Tensor))
            check_shape = len(t[1].shape) == 2 and t[1].shape[1] == 3
            
            return check_len and check_type and check_shape

        def is_valid_int_tuple(t: Tuple[IntArrayLike, ArrayLike]) -> bool:
            check_len = len(t) == 2
            check_type = isinstance(t[0], (np.ndarray, torch.Tensor)) and isinstance(t[1], (np.ndarray, torch.Tensor))
            check_shape = len(t[0].shape) == 1 and len(t[1].shape) == 2 and t[1].shape[1] == 3

            return check_len and check_type and check_shape

        def parse_elements(elements, size):
            # Get unique elements and construc form factor stacks
            unique_elements, inverse, counts = np.unique(elements, return_counts=True, return_inverse=True)

            # Pair index tensors are O(N^2); pairs are enumerated on the fly in _compute_iq_parts
            triu_indices = None
            unique_inverse = None
            unique_form_factors = torch.stack([self.form_factor_func(self.FORM_FACTOR_COEF[el]) for el in unique_elements])

            # Calculate average squared form factor and self scattering inverse indices
            counts = torch.from_numpy(counts).to(device=self.device)
            compositional_fractions = counts / torch.sum(counts)
            form_avg_sq = torch.sum(compositional_fractions.reshape(-1,1) * unique_form_factors, dim=0)**2
            structure_inverse = torch.from_numpy(inverse.reshape(-1)).to(device=self.device)

            return triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse

        if isinstance(structure_source, tuple):
            if is_valid_str_tuple(structure_source):
                elements, xyz = structure_source
                size = xyz.shape[0]
                if isinstance(xyz, np.ndarray):
                    xyz = torch.from_numpy(xyz)
                xyz = xyz.to(device=self.device, dtype=self.dtype)
                occupancy = torch.ones(xyz.shape[0]).to(device=self.device, dtype=self.dtype)
                triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(elements, size)

                return StructureTuple(elements, size, occupancy, xyz, triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse)

            elif is_valid_int_tuple(structure_source):

                elements, xyz = structure_source
                elements = [self.atomic_numbers_to_elements[e] for e in elements]
                size = xyz.shape[0]
                if isinstance(xyz, np.ndarray):
                    xyz = torch.from_numpy(xyz)
                xyz = xyz.to(device=self.device, dtype=self.dtype)
                occupancy = torch.ones(xyz.shape[0]).to(device=self.device, dtype=self.dtype)
                triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(elements, size)

                return StructureTuple(elements, size, occupancy, xyz, triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse)
            else:
                raise TypeError('Encountered an invalid structure source (type: tuple)')
        elif isinstance(structure_source, str):
            try:
                ext = structure_source.split('.')[-1]
            except:
                raise TypeError(f'Encountered invalid file path on {structure_source}')
            if ext == 'xyz':
                try:
                    structure = np.genfromtxt(structure_source, dtype='str', skip_header=2)
                    elements = structure[:,0]
                    size = len(elements)

                    # Append occupancy if nothing is provided
                    if structure.shape[1] == 5:
                        occupancy = torch.from_numpy(structure[:,-1].astype('float')).to(device=self.device, dtype=self.dtype)
                        xyz = torch.tensor(structure[:,1:-1].astype('float')).to(device=self.device, dtype=self.dtype)
                    else:
                        occupancy = torch.ones((size), dtype=self.dtype).to(device=self.device)
                        xyz = torch.tensor(structure[:,1:].astype('float')).to(device=self.device, dtype=self.dtype)
                except:
                    raise IOError(f'Encountered invalid file format when trying to load structure from {structure_source}')
                    
                triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(elements, size)

                return StructureTuple(elements, size, occupancy, xyz, triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse)

            elif ext == 'cif':
                if radii is not None:
                    structures = generate_nanoparticles(structure_source, radii, disable_pbar=disable_pbar, _lightweight_mode=self._lightweight_mode, device=self.device)
                    structure_tuple_list = []
                    for structure in structures:
                        triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(structure.elements, structure.size)
                        structure_tuple_list.append(
                            StructureTuple(
                                elements = structure.elements,
                                size = structure.size,
                                occupancy = structure.occupancy.to(dtype=self.dtype, device=self.device),
                                xyz = structure.xyz.to(dtype=self.dtype, device=self.device),
                                triu_indices = triu_indices,
                                unique_inverse = unique_inverse,
                                unique_form_factors = unique_form_factors,
                                form_avg_sq = form_avg_sq,
                                structure_inverse = structure_inverse
                            )
                        )

                    return structure_tuple_list
                else:
                    raise ValueError('When providing .cif data file, please provide radii (Union[List[float], float]) for the decrete particle generation')
            else:
                raise TypeError(f'Encountered invalid file-extention on {structure_source}, valid extentions include [".xyz", ".cif"]')
        elif isinstance(structure_source, Atoms):
            try:
                elements = structure_source.get_chemical_symbols()
                size = len(elements)
                occupancy = torch.ones((size), dtype=self.dtype).to(device=self.device)
                xyz = torch.tensor(np.array(structure_source.get_positions())).to(device=self.device, dtype=self.dtype)
            except:
                raise ValueError(f'Encountered invalid Atoms object')
                
            triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(elements, size)

            return StructureTuple(elements, size, occupancy, xyz, triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse)
        elif pymatgen_available and isinstance(structure_source, Structure):
            try:
                elements = [site.species_string for site in structure_source.sites]
                size = len(elements)
                occupancy = torch.ones((size), dtype=self.dtype).to(device=self.device)
                xyz = torch.from_numpy(np.array([[site.a, site.b, site.c] for site in structure_source.sites])).to(device=self.device, dtype=self.dtype)
            except:
                raise ValueError(f'Encountered invalid Structure object')
                
            triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse = parse_elements(elements, size)

            return StructureTuple(elements, size, occupancy, xyz, triu_indices, unique_inverse, unique_form_factors, form_avg_sq, structure_inverse)
        else:
            raise TypeError('Encountered unknown structure source')

    def generate_partial_masks(
        self,
        structure: StructureTuple,
        partial: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates masks for selecting specific atom pairs in a structure based on a given partial pattern.

        This function creates boolean masks that identify specific atom pairs within a structure, allowing for the calculation of partial scattering patterns. 
        The masks are generated based on a specified pattern indicating two elements (e.g., 'X-Y'), where 'X' and 'Y' represent different elements in the structure.
        The function supports both specified patterns and a default behavior when no pattern is provided.

        Parameters:
            structure (StructureTuple): A tuple representing the atomic structure, containing atomic positions, elements, etc.
            partial (str): A string in the form 'X-Y', where 'X' and 'Y' are element symbols. If provided, masks are created to isolate interactions between these elements. If None, masks select all elements.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - partial_mask_sparse (torch.Tensor): A boolean mask indicating the selected pairs of atoms in the upper triangular portion of the distance matrix.
                - partial_mask_struc (torch.Tensor): A boolean mask for selecting atoms of the first element 'X' in the structure.
                - partial_mask_other (torch.Tensor): A boolean mask for selecting atoms of the second element 'Y' in the structure.

        Raises:
            ValueError: If the partial pattern does not match the expected format 'X-Y', where 'X' and 'Y' are valid element symbols.
        """
            
        # Generate the upper trianfular indices
        N = structure.xyz.size(0)
        triu_indices = torch.triu_indices(N, N, offset=1)

        if partial is not None:

            # Assert that string matches represetation
            re_pattern = r'^([a-zA-Z]+)-([a-zA-Z]+)$'
            match = re.match(re_pattern, partial)
            if not match:
                raise ValueError("'partial' does not match the pattern 'X-Y', of elements 'X' and 'Y'.")

            # Extract elements and make sure they are atoms in the structure
            el1, el2 = match.groups()

            # Convert elements to a numpy array
            elements = np.array(structure.elements)

            if not el1 in elements:
                raise ValueError(f"element {el1} from 'partial' is not present in structure.")
            if not el2 in elements:
                raise ValueError(f"element {el2} from 'partial' is not present in structure.")


            # Construct masks for struc and other using comparison
            partial_mask_struc = torch.from_numpy(np.argwhere(elements == el1)).T.squeeze(0)
            partial_mask_other = torch.from_numpy(np.argwhere(elements == el2)).T.squeeze(0)

            # Construct boolean masks for the sparse represenation
            is_i_in_struc = torch.isin(triu_indices[0], partial_mask_struc)
            is_j_in_other = torch.isin(triu_indices[1], partial_mask_other)
            is_j_in_struc = torch.isin(triu_indices[1], partial_mask_struc)
            is_i_in_other = torch.isin(triu_indices[0], partial_mask_other)
            partial_mask_sparse = (is_i_in_struc & is_j_in_other) | (is_j_in_struc & is_i_in_other)
        else:
            partial_mask_struc = torch.ones((N,), dtype=torch.bool)
            partial_mask_other = torch.ones((N,), dtype=torch.bool)
            partial_mask_sparse = torch.ones((int((N*(N-1))/2),), dtype=torch.bool)

        return partial_mask_sparse, partial_mask_struc, partial_mask_other
    
    def _initialize_structures(self, structure_source, radii=None):
        """
        Initialize structures from the provided structure source.

        Parameters:
            structure_source: The source of the structure(s).
            radii: Radii for particle generation (if needed).

        Returns:
            List of initialized structures.
        """
        if not isinstance(structure_source, list):
            structure_source = [structure_source]

        structures = []
        for i, item in enumerate(structure_source):
            structure_output = self._initialise_structure(item, radii, disable_pbar=True)

            if isinstance(structure_output, list):
                structures.extend(structure_output)
            else:
                structures.append(structure_output)

        if self.profile:
            self.profiler.time('Setup structures and form factors')

        return structures
    
    def compute_iq(
        self,
        structure: StructureTuple,
        partial: str = None,
        include_self_scattering: bool = True,
    ) -> torch.Tensor:
        """
        Compute the scattering intensity I(Q) for a given structure.

        Parameters:
            structure (StructureTuple): The atomic structure.
            partial (str): Partial pattern for scattering calculation.
            include_self_scattering (bool): Whether to include self-scattering.

        Returns:
            torch.Tensor: The computed I(Q) values.
        """
        pair_iq, self_iq = self._compute_iq_parts(structure, partial, include_self_scattering)
        iq = pair_iq if self_iq is None else pair_iq + self_iq

        if self.profile:
            self.profiler.time('I(Q)')

        return iq

    def _effective_batch_size(self) -> int:
        """
        The batch size in atom pairs: batch_size if set, otherwise 3,000,000 for the grid pair sum and 10,000 (the 1.0.x
        default) for the direct pair sum, whose memory per pair grows with the number of Q-points.
        """
        if self.batch_size:
            return int(self.batch_size)
        return 3_000_000 if self.pair_sum == 'grid' else 10_000

    def _parse_partial(
        self,
        structure: StructureTuple,
        partial: Union[str, None],
    ) -> Union[None, Tuple[str, str]]:
        """
        Validate a partial pattern 'X-Y' against the structure and return the element pair (X, Y), or None if no partial is given.
        """
        if partial is None:
            return None

        match = re.match(r'^([a-zA-Z]+)-([a-zA-Z]+)$', partial)
        if not match:
            raise ValueError("'partial' does not match the pattern 'X-Y', of elements 'X' and 'Y'.")

        el1, el2 = match.groups()
        elements = np.asarray(structure.elements)
        if not el1 in elements:
            raise ValueError(f"element {el1} from 'partial' is not present in structure.")
        if not el2 in elements:
            raise ValueError(f"element {el2} from 'partial' is not present in structure.")

        return el1, el2

    def _spread_pairs(
        self,
        jobs: List[Tuple[int, int, int, int, int]],
        xyz: torch.Tensor,
        occupancy: torch.Tensor,
        atom_indices: List[torch.Tensor],
        n_element_pairs: int,
        n_nodes: int,
        dr: float,
        acc_dtype: torch.dtype,
        progress: Optional['_Progress'] = None,
    ) -> torch.Tensor:
        """
        Accumulate the moments of the fractional bin position for the given batches (see _compute_iq_parts).

        Parameters:
            jobs: Batches as (element pair number, element a, element b, first row, last row + 1), with rows indexing atoms of element a.
            xyz, occupancy: Atomic positions and occupancies.
            atom_indices: Atom indices for each unique element.
            n_element_pairs: Number of element pairs (rows of the histogram).
            n_nodes: Number of grid nodes.
            dr: Grid spacing.
            acc_dtype: Data type of the accumulated histogram.
            progress: Progress counter, advanced after each batch.

        Returns:
            torch.Tensor: Moments sum(w), sum(w s), sum(w s^2), sum(w s^3) per distance bin, of shape (n_element_pairs, n_nodes, 4).
        """
        native = self._native_pair_kernels(acc_dtype, xyz, occupancy)
        if native is not None:
            return self._spread_pairs_native(native, jobs, xyz, occupancy, atom_indices, n_element_pairs, n_nodes, dr, progress)
        gpu = self._gpu_pair_kernels(acc_dtype, xyz, occupancy)
        if gpu is not None:
            return gpu.spread_pairs(jobs, xyz, occupancy, atom_indices, n_element_pairs, n_nodes, dr, self.rthres, progress)

        hist = torch.zeros((n_element_pairs, n_nodes, 4), device=self.device, dtype=acc_dtype)
        batch_moments = torch.zeros((4, n_nodes), device=self.device, dtype=self.dtype)
        uniform_occupancy = bool(torch.all(occupancy == 1))

        for pair_number, a, b, start, stop in jobs:
            idx_a, idx_b = atom_indices[a], atom_indices[b]
            n_b = idx_b.numel()

            # Within a single element, only columns j > i are needed; j <= i occurs in the leading square block only
            col_start = start + 1 if a == b else 0
            n_rows, n_cols = stop - start, n_b - col_start
            d = torch.cdist(xyz[idx_a[start:stop]], xyz[idx_b[col_start:]], compute_mode='donot_use_mm_for_euclid_dist')

            # Pair weights; None means all weights are one
            w = None
            if not uniform_occupancy:
                w = occupancy[idx_a[start:stop]].unsqueeze(-1) * occupancy[idx_b[col_start:]].unsqueeze(0)
            if self.rthres > 0:
                above = (d >= self.rthres).to(self.dtype)
                w = above if w is None else w * above

            # Moments 1, s, s^2, s^3 of the fractional position s within bin k (r_k <= d < r_{k+1}).
            # dr is a power of two, so u = d / dr, floor(u) and s = u - floor(u) are exact in any floating point precision
            u = d.reshape(-1).mul_(1 / dr)
            bins = torch.floor(u)
            moments = torch.empty((4, u.numel()), device=self.device, dtype=self.dtype)
            torch.sub(u, bins, out=moments[1])
            torch.mul(moments[1], moments[1], out=moments[2])
            torch.mul(moments[2], moments[1], out=moments[3])
            if w is None:
                moments[0].fill_(1.0)
            else:
                w = w.reshape(-1)
                moments[0].copy_(w)
                moments[1:].mul_(w)

            # Zero the moments of pairs j <= i
            if a == b:
                n_square = min(n_rows, n_cols)
                rows = torch.arange(n_rows, device=self.device).unsqueeze(-1)
                cols = torch.arange(n_square, device=self.device).unsqueeze(0)
                moments.view(4, n_rows, n_cols)[:, :, :n_square].masked_fill_(cols < rows, 0.0)

            # All moments are non-negative, so a per-batch sum in self.dtype has no cancellation
            batch_moments.zero_()
            batch_moments.index_add_(1, bins.long(), moments)
            hist[pair_number] += batch_moments.T
            if progress is not None:
                progress.step()

        return hist

    def _pair_backend_choice(self) -> Tuple[str, bool]:
        """
        The requested backend of the grid pair sum and whether it was set explicitly on this instance: self._pair_backend
        if set, else the environment variable DEBYECALCULATOR_PAIR_BACKEND ('auto' by default).
        """
        backend = getattr(self, '_pair_backend', None)
        explicit = backend is not None
        if not explicit:
            backend = os.environ.get('DEBYECALCULATOR_PAIR_BACKEND', 'auto')
        return backend.lower(), explicit

    def _gpu_pair_kernels(self, acc_dtype: torch.dtype, *tensors: torch.Tensor):
        """
        The fused GPU kernels that apply to this calculation: Metal on MPS (see _metal_pair_kernels), Triton on CUDA
        (see _triton_pair_kernels), else None.
        """
        return self._metal_pair_kernels(*tensors) or self._triton_pair_kernels(acc_dtype, *tensors)

    def _triton_pair_kernels(self, acc_dtype: torch.dtype, *tensors: torch.Tensor):
        """
        The fused Triton kernels of the grid pair sum (debyecalculator.triton_pair_sum) if they apply to this calculation
        (CUDA tensors of the calculation dtype, float32 or float64, accumulated in float64), the backend is 'auto' or
        'triton', and they pass their self-test on this machine; else None for the PyTorch code.
        An explicitly set self._pair_backend = 'triton' that can't be used raises RuntimeError.
        """
        backend, explicit = self._pair_backend_choice()
        if backend not in ('auto', 'triton') or self.dtype not in (torch.float32, torch.float64) or acc_dtype != torch.float64:
            return None
        if not tensors or any(t.device.type != 'cuda' or t.dtype != self.dtype for t in tensors):
            return None
        from debyecalculator import triton_pair_sum
        if triton_pair_sum.library() is None:
            if explicit and backend == 'triton':
                raise RuntimeError(f'The Triton pair-sum kernels are not available: {triton_pair_sum.unavailable_reason()}')
            return None
        return triton_pair_sum

    def _metal_pair_kernels(self, *tensors: torch.Tensor):
        """
        The fused Metal kernels of the grid pair sum (debyecalculator.metal_pair_sum) if they apply to this calculation
        (MPS tensors (xyz, occupancy) in float32, non-negative occupancies) and the backend is 'auto' or 'metal', else
        None for the PyTorch code.
        An explicitly set self._pair_backend = 'metal' that can't be used raises RuntimeError.
        """
        backend, explicit = self._pair_backend_choice()
        if backend not in ('auto', 'metal') or self.dtype != torch.float32:
            return None
        if not tensors or any(t.device.type != 'mps' or t.dtype != torch.float32 for t in tensors):
            return None
        from debyecalculator import metal_pair_sum
        if metal_pair_sum.library() is None:
            if explicit and backend == 'metal':
                raise RuntimeError(f'The Metal pair-sum kernels are not available: {metal_pair_sum._unavailable}')
            return None
        # The fixed-point histogram of the kernels needs non-negative occupancies
        if len(tensors) > 1 and not metal_pair_sum.applies(tensors[1]):
            return None
        return metal_pair_sum

    def _native_pair_kernels(self, acc_dtype: torch.dtype, *tensors: torch.Tensor):
        """
        The native CPU kernels of the grid pair sum if they apply to this calculation (CPU tensors of the calculation
        dtype, float32 or float64, accumulated in float64), else None for the PyTorch code.

        The backend is self._pair_backend if set, else the environment variable DEBYECALCULATOR_PAIR_BACKEND:
        'auto' (default) uses the Rust kernels if installed (and the fused GPU kernels on MPS and CUDA, see
        _gpu_pair_kernels); 'rust' uses only them; 'torch' uses the PyTorch code. An explicitly
        set self._pair_backend that is not installed raises RuntimeError.
        """
        backend, explicit = self._pair_backend_choice()
        if backend == 'auto':
            module = _NATIVE_BACKENDS.get('rust')
        elif backend == 'rust':
            module = _NATIVE_BACKENDS.get(backend)
            if module is None and explicit:
                raise RuntimeError(
                    f"The '{backend}' pair-sum kernels are not installed. Install them with a Rust toolchain "
                    "(https://rustup.rs): pip install \"debyecalculator-kernels @ "
                    "git+https://github.com/FrederikLizakJohansen/DebyeCalculator#subdirectory=kernels\"")
        else:
            module = None
        if (module is None
                or acc_dtype != torch.float64
                or self.dtype not in (torch.float32, torch.float64)
                or any(t.device.type != 'cpu' or t.dtype != self.dtype for t in tensors)):
            return None
        return module

    def _spread_pairs_native(
        self,
        native,
        jobs: List[Tuple[int, int, int, int, int]],
        xyz: torch.Tensor,
        occupancy: torch.Tensor,
        atom_indices: List[torch.Tensor],
        n_element_pairs: int,
        n_nodes: int,
        dr: float,
        progress: Optional['_Progress'] = None,
    ) -> torch.Tensor:
        """
        _spread_pairs with the native kernels: the same per-pair arithmetic in a single pass per batch, accumulated in float64.
        """
        spread = native.spread_pairs_f32 if self.dtype == torch.float32 else native.spread_pairs_f64
        xyz_np = xyz.detach().contiguous().reshape(-1).numpy()
        occupancy_np = None if bool(torch.all(occupancy == 1)) else occupancy.detach().contiguous().numpy()
        indices = [idx.to(torch.int64).contiguous().numpy() for idx in atom_indices]
        hist = np.zeros((n_element_pairs, n_nodes * 4), dtype=np.float64)

        for pair_number, a, b, start, stop in jobs:
            spread(xyz_np, occupancy_np, indices[a], indices[b], start, stop, a == b, 1 / dr, float(self.rthres), hist[pair_number])
            if progress is not None:
                progress.step()

        return torch.from_numpy(hist).view(n_element_pairs, n_nodes, 4)

    def _run_jobs(self, function, jobs: list, n_threads: int) -> list:
        """
        Run function(jobs_subset) for interleaved subsets of the jobs, in threads on CPU, and return the results.
        Workers run without gradient tracking; grad mode is thread-local, so it is set in each worker.
        """
        def run(subset):
            with torch.no_grad():
                return function(subset)

        n_workers = min(n_threads, len(jobs))
        if n_workers <= 1:
            return [run(jobs)]
        with _single_intra_op_thread():
            with ThreadPoolExecutor(n_workers) as executor:
                return list(executor.map(lambda worker: run(jobs[worker::n_workers]), range(n_workers)))

    def _grid_pair_sums(self, xyz: torch.Tensor, occupancy: torch.Tensor, grid: '_Grid') -> torch.Tensor:
        """
        Forward pass of _GridPairSum: sum_p w_p sinc(q d_p) per element pair, of shape (n_element_pairs, nq).
        """
        spread_args = (xyz, occupancy, grid.atom_indices, grid.n_element_pairs, grid.n_nodes, grid.dr, grid.acc_dtype,
                       getattr(grid, 'progress', None))
        hists = self._run_jobs(lambda jobs: self._spread_pairs(jobs, *spread_args), grid.jobs, grid.n_threads)
        hist = torch.stack(hists).sum(0)

        # Cubic Lagrange weights of nodes k-1, k, k+1, k+2 for bin k, as polynomials in s (coefficients of 1, s, s^2, s^3)
        lagrange_coefficients = torch.tensor([
            [0.0, -1 / 3, 1 / 2, -1 / 6],
            [1.0, -1 / 2, -1.0, 1 / 2],
            [0.0, 1.0, 1 / 2, -1 / 2],
            [0.0, -1 / 6, 0.0, 1 / 6],
        ], device=self.device, dtype=grid.acc_dtype)
        bin_weights = hist @ lagrange_coefficients.T
        node_weights = torch.zeros((grid.n_element_pairs, grid.n_nodes + 3), device=self.device, dtype=grid.acc_dtype)
        for j in range(4):
            # Node index of r_{k-1} is k (node 0 sits at r = -dr)
            node_weights[:, j:j + grid.n_nodes] += bin_weights[:, :, j]

        return self._node_sinc_sums(node_weights, grid.dr, grid.q).to(self.dtype)

    def _grid_pair_sums_backward(
        self,
        xyz: torch.Tensor,
        occupancy: torch.Tensor,
        grid: '_Grid',
        grad_sums: torch.Tensor,
        need_xyz: bool,
        need_occupancy: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Backward pass of _GridPairSum: gradients with respect to positions and occupancies.
        """
        acc_dtype = grid.acc_dtype
        g = grad_sums.to(acc_dtype)
        q = grid.q.to(acc_dtype)
        n_nodes = grid.n_nodes + 3

        # h_t and k_t on the grid nodes r_n = (n - 1) * dr, in chunks of nodes bounded by the batch size.
        # h_t is odd and k_t even in r, so the node at r = -dr follows from the same expressions
        r = (torch.arange(n_nodes, device=self.device, dtype=acc_dtype) - 1) * grid.dr
        h_nodes = torch.zeros((n_nodes, grid.n_element_pairs), device=self.device, dtype=acc_dtype)
        k_nodes = torch.zeros_like(h_nodes)
        nodes_per_chunk = max(1, self._effective_batch_size() // max(1, q.numel()))
        for start in range(0, n_nodes, nodes_per_chunk):
            r_chunk = r[start:start + nodes_per_chunk].unsqueeze(-1)
            x = r_chunk * q.unsqueeze(0)
            sinc = torch.sinc(x / math.pi)
            k_nodes[start:start + nodes_per_chunk] = sinc @ g.T
            if need_xyz:
                derivative = torch.where(r_chunk == 0, torch.zeros_like(x),
                                         (torch.cos(x) - sinc) / torch.where(r_chunk == 0, torch.ones_like(r_chunk), r_chunk))
                h_nodes[start:start + nodes_per_chunk] = derivative @ g.T

        # Per-pair arithmetic in the calculation dtype; tables and accumulation in acc_dtype
        h_nodes, k_nodes = h_nodes.to(self.dtype), k_nodes.to(self.dtype)

        xyz_calc, occupancy_calc = xyz.detach().to(self.dtype), occupancy.detach().to(self.dtype)
        gpu = self._gpu_pair_kernels(acc_dtype, xyz_calc, occupancy_calc)
        if gpu is not None:
            element_pairs = [None] * grid.n_element_pairs
            for pair_number, a, b, _, _ in grid.jobs:
                element_pairs[pair_number] = (a, b)
            pairs = [(t, ab) for t, ab in enumerate(element_pairs) if ab is not None]
            grad_xyz, grad_occupancy = gpu.pair_gradients(
                xyz_calc, occupancy_calc, grid.atom_indices, [ab for _, ab in pairs],
                h_nodes.T[[t for t, _ in pairs]], k_nodes.T[[t for t, _ in pairs]],
                grid.dr, self.rthres, need_xyz, need_occupancy)
            return (grad_xyz.view(xyz.shape).to(xyz.dtype) if need_xyz else None,
                    grad_occupancy.view(occupancy.shape).to(occupancy.dtype) if need_occupancy else None)

        native = self._native_pair_kernels(acc_dtype, xyz_calc, occupancy_calc)
        if native is not None:
            backward = native.grid_backward_f32 if self.dtype == torch.float32 else native.grid_backward_f64
            xyz_np = xyz_calc.contiguous().reshape(-1).numpy()
            occupancy_np = occupancy_calc.contiguous().numpy()
            indices = [idx.to(torch.int64).contiguous().numpy() for idx in grid.atom_indices]
            # Node tables per element pair, contiguous
            h_tables = h_nodes.T.contiguous().numpy() if need_xyz else None
            k_tables = k_nodes.T.contiguous().numpy() if need_occupancy else None

            def native_worker(jobs):
                grad_xyz = np.zeros(xyz.numel(), dtype=np.float64) if need_xyz else None
                grad_occupancy = np.zeros(occupancy.numel(), dtype=np.float64) if need_occupancy else None
                for pair_number, a, b, start, stop in jobs:
                    backward(xyz_np, occupancy_np, indices[a], indices[b], start, stop, a == b, 1 / grid.dr,
                             float(self.rthres),
                             h_tables[pair_number] if need_xyz else None,
                             k_tables[pair_number] if need_occupancy else None,
                             grad_xyz, grad_occupancy)
                return (torch.from_numpy(grad_xyz).view(xyz.shape) if need_xyz else None,
                        torch.from_numpy(grad_occupancy).view(occupancy.shape) if need_occupancy else None)

            results = self._run_jobs(native_worker, grid.jobs, grid.n_threads)
            grad_xyz = torch.stack([gx for gx, _ in results]).sum(0).to(xyz.dtype) if need_xyz else None
            grad_occupancy = torch.stack([go for _, go in results]).sum(0).to(occupancy.dtype) if need_occupancy else None
            return grad_xyz, grad_occupancy

        def worker(jobs):
            grad_xyz = torch.zeros(xyz.shape, device=self.device, dtype=acc_dtype) if need_xyz else None
            grad_occupancy = torch.zeros(occupancy.shape, device=self.device, dtype=acc_dtype) if need_occupancy else None
            for pair_number, a, b, start, stop in jobs:
                idx_a, idx_b = grid.atom_indices[a], grid.atom_indices[b]
                col_start = start + 1 if a == b else 0
                rows, cols = idx_a[start:stop], idx_b[col_start:]
                xyz_a, xyz_b = xyz[rows].to(self.dtype), xyz[cols].to(self.dtype)
                occ_a, occ_b = occupancy[rows].to(self.dtype), occupancy[cols].to(self.dtype)
                d = torch.cdist(xyz_a, xyz_b, compute_mode='donot_use_mm_for_euclid_dist')

                # Pairs j > i within a single element, and pairs at or beyond rthres
                valid = None
                if a == b:
                    row_numbers = torch.arange(start, stop, device=self.device).unsqueeze(-1)
                    col_numbers = torch.arange(col_start, idx_b.numel(), device=self.device).unsqueeze(0)
                    valid = col_numbers > row_numbers
                if self.rthres > 0:
                    above = d >= self.rthres
                    valid = above if valid is None else valid & above

                # Cubic Lagrange interpolation from nodes k-1..k+2 (node index of r_{k-1} is k), as in the forward pass.
                # dr is a power of two, so u, floor(u) and s are exact
                u = d / grid.dr
                bins = torch.floor(u)
                s_ = u - bins
                index = bins.long()
                s_p1, s_m1, s_m2 = s_ + 1, s_ - 1, s_ - 2
                weights = (s_ * s_m1 * s_m2 / -6, s_p1 * s_m1 * s_m2 / 2, s_p1 * s_ * s_m2 / -2, s_p1 * s_ * s_m1 / 6)

                def interpolate(table):
                    column = table[:, pair_number]
                    values = weights[0] * column[index]
                    for j in range(1, 4):
                        values += weights[j] * column[index + j]
                    return values if valid is None else values * valid

                if need_xyz:
                    safe_d = torch.where(d > 0, d, torch.ones_like(d))
                    coefficient = torch.where(d > 0, interpolate(h_nodes) / safe_d, torch.zeros_like(d))
                    coefficient *= occ_a.unsqueeze(-1) * occ_b.unsqueeze(0)
                    grad_xyz.index_add_(0, rows, (xyz_a * coefficient.sum(1, keepdim=True) - coefficient @ xyz_b).to(acc_dtype))
                    grad_xyz.index_add_(0, cols, (xyz_b * coefficient.sum(0).unsqueeze(-1) - coefficient.T @ xyz_a).to(acc_dtype))
                if need_occupancy:
                    k = interpolate(k_nodes)
                    grad_occupancy.index_add_(0, rows, (k @ occ_b).to(acc_dtype))
                    grad_occupancy.index_add_(0, cols, (k.T @ occ_a).to(acc_dtype))
            return grad_xyz, grad_occupancy

        results = self._run_jobs(worker, grid.jobs, grid.n_threads)
        grad_xyz = torch.stack([gx for gx, _ in results]).sum(0).to(xyz.dtype) if need_xyz else None
        grad_occupancy = torch.stack([go for _, go in results]).sum(0).to(occupancy.dtype) if need_occupancy else None
        return grad_xyz, grad_occupancy

    def _direct_pair_iq(
        self,
        xyz: torch.Tensor,
        occupancy: torch.Tensor,
        atom_indices: List[torch.Tensor],
        element_pairs: List[Tuple[int, int]],
        form_factors: torch.Tensor,
        q: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pair contribution to I(Q) by direct summation of sinc(Q d) over all pairs, in batches of atom pairs (as in 1.0.x).
        Used for small structures and for pair_sum='direct'; differentiable with plain autograd.
        """
        pair_iq = torch.zeros(q.numel(), device=self.device, dtype=self.dtype)
        batch_size = self._effective_batch_size()
        for a, b in element_pairs:
            idx_a, idx_b = atom_indices[a], atom_indices[b]
            n_b = idx_b.numel()
            rows_per_batch = max(1, batch_size // max(1, n_b))
            sinc_sum = torch.zeros(q.numel(), device=self.device, dtype=self.dtype)
            for start in range(0, idx_a.numel(), rows_per_batch):
                stop = min(start + rows_per_batch, idx_a.numel())
                d = torch.cdist(xyz[idx_a[start:stop]], xyz[idx_b], compute_mode='donot_use_mm_for_euclid_dist')
                w = occupancy[idx_a[start:stop]].unsqueeze(-1) * occupancy[idx_b].unsqueeze(0)
                valid = d >= self.rthres
                if a == b:
                    rows = torch.arange(start, stop, device=self.device).unsqueeze(-1)
                    valid &= torch.arange(n_b, device=self.device).unsqueeze(0) > rows
                d, w = d[valid], w[valid]
                sinc_sum = sinc_sum + w @ torch.sinc(d.unsqueeze(-1) * q.unsqueeze(0) / math.pi)
            pair_iq = pair_iq + form_factors[a] * form_factors[b] * sinc_sum
        return pair_iq

    def _finish_iq_parts(
        self,
        pair_iq: torch.Tensor,
        q: torch.Tensor,
        element_index: torch.Tensor,
        occupancy: torch.Tensor,
        form_factors: torch.Tensor,
        unique_elements: List[str],
        partial_elements: Union[None, Tuple[str, str]],
        include_self_scattering: bool,
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, None]]:
        """
        Apply the Debye-Waller factor to the pair contribution and compute the self-scattering contribution.
        """
        # Apply Debye-Waller Isotropic Atomic Displacement
        if self.biso != 0.0:
            pair_iq *= torch.exp(-q.pow(2) * self.biso / (8 * torch.pi ** 2))

        # Self-scattering contribution: sum_i (o_i f_{e_i}(q))^2 / 2 = sum_e f_e(q)^2 sum_{i in e} o_i^2 / 2.
        # Summing the squared occupancies per element first keeps the memory independent of the number of atoms
        # (per atom and q value, it would take as much memory as atoms times q values)
        self_iq = None
        if include_self_scattering:
            if partial_elements is None:
                elements = range(len(unique_elements))
            else:
                elements = sorted({unique_elements.index(el) for el in partial_elements})
            occupancy_sq = occupancy.pow(2)
            self_iq = sum(
                occupancy_sq[element_index == e].sum() * form_factors[e].pow(2)
                for e in elements
            ) / 2

        if self.profile:
            self.profiler.time('Pair and self-scattering')

        return pair_iq, self_iq

    def _node_sinc_sums(
        self,
        node_weights: torch.Tensor,
        dr: float,
        q: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute sum_n H_n sinc(q r_n) for the grid nodes r_n = (n - 1) * dr.

        With V_n = H_n / r_n, the sum is H_1 + sum_n V_n sin(q r_n) / q (node 1 sits at r = 0). Writing n = c*B + f,
        sin(q r_n) = sin(q r_c) cos(q r_f) + cos(q r_c) sin(q r_f) with r_c = (c*B - 1) * dr and r_f = f * dr,
        so the sum over nodes reduces to matrix products, with (C + B) * nq trigonometric evaluations.

        Parameters:
            node_weights (torch.Tensor): Node weights H of shape (n_element_pairs, n_nodes).
            dr (float): Grid spacing.
            q (torch.Tensor): Q-values.

        Returns:
            torch.Tensor: Sums of shape (n_element_pairs, nq), in the dtype of node_weights.
        """
        acc_dtype = node_weights.dtype
        n_pairs, n_nodes = node_weights.shape
        q = q.to(acc_dtype)

        B = max(1, math.ceil(math.sqrt(n_nodes)))
        C = math.ceil(n_nodes / B)
        r = (torch.arange(C * B, device=self.device, dtype=acc_dtype) - 1) * dr
        r_safe = torch.where(r == 0, torch.ones_like(r), r)
        weights = torch.zeros((n_pairs, C * B), device=self.device, dtype=acc_dtype)
        weights[:, :n_nodes] = node_weights
        v = torch.where(r == 0, torch.zeros_like(weights), weights / r_safe).view(n_pairs, C, B)

        r_fine = (torch.arange(B, device=self.device, dtype=acc_dtype) * dr).unsqueeze(-1) * q
        cos_fine, sin_fine = torch.cos(r_fine), torch.sin(r_fine)

        # Chunks of coarse blocks, bounded by the batch size
        sums = torch.zeros((n_pairs, q.numel()), device=self.device, dtype=acc_dtype)
        blocks_per_chunk = max(1, self._effective_batch_size() // max(1, n_pairs * q.numel()))
        for start in range(0, C, blocks_per_chunk):
            stop = min(start + blocks_per_chunk, C)
            r_coarse = ((torch.arange(start, stop, device=self.device, dtype=acc_dtype) * B - 1) * dr).unsqueeze(-1) * q
            v_chunk = v[:, start:stop]
            sums += (torch.sin(r_coarse) * (v_chunk @ cos_fine)).sum(1)
            sums += (torch.cos(r_coarse) * (v_chunk @ sin_fine)).sum(1)

        # Divide by q, with the q -> 0 limit sum_n H_n
        total = node_weights.sum(1, keepdim=True)
        q_safe = torch.where(q == 0, torch.ones_like(q), q)
        at_zero = weights[:, (r == 0).nonzero().squeeze(-1)].sum(1, keepdim=True)
        return torch.where(q == 0, total, sums / q_safe + at_zero)

    def _compute_iq_parts(
        self,
        structure: StructureTuple,
        partial: str = None,
        include_self_scattering: bool = True,
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, None]]:
        """
        Compute the pair (distinct) and self-scattering contributions to I(Q).

        Atom pairs are processed per element pair, so the form factor product is applied once per element pair.
        Each pair weight is spread onto a uniform distance grid with cubic (4-point) Lagrange interpolation weights,
        and the Debye sum is evaluated on the grid nodes only. The pairs are accumulated as the moments of their fractional
        position within each bin, which are non-negative, and converted to node weights afterwards:

            sum_p w_p sinc(q d_p) = sum_n H_n sinc(q r_n) + O((q_max dr)^4 / 4!)

        The grid spacing dr is chosen from q_max so that the interpolation error is below floating point round-off.
        The cost per pair is independent of the number of Q-points, and memory is bounded by the batch size.

        Parameters:
            structure (StructureTuple): The atomic structure.
            partial (str): Partial pattern for scattering calculation.
            include_self_scattering (bool): Whether to compute the self-scattering contribution.

        Returns:
            Tuple[torch.Tensor, Union[torch.Tensor, None]]: The pair contribution and the self-scattering contribution (None if not requested).
        """
        partial_elements = self._parse_partial(structure, partial)

        unique_elements = list(np.unique(structure.elements))
        element_index = structure.structure_inverse
        xyz = structure.xyz
        occupancy = structure.occupancy
        form_factors = structure.unique_form_factors

        # Element pairs (a <= b) to include
        if partial_elements is None:
            n_el = len(unique_elements)
            element_pairs = [(a, b) for a in range(n_el) for b in range(a, n_el)]
        else:
            a, b = sorted(unique_elements.index(el) for el in partial_elements)
            element_pairs = [(a, b)]

        q = self.q.squeeze(-1)
        nq = q.numel()

        # Distance grid: node n sits at r_n = (n - 1) * dr; node 0 at r = -dr holds the stencil for the shortest distances
        acc_dtype = torch.float32 if self.device == 'mps' else torch.float64
        q_abs_max = max(abs(self.qmin), abs(self.qmax), 1e-3)
        # Power of two, so that the bin position d / dr is exact in floating point
        step_factor = self._spread_step_factor
        if step_factor is None:
            step_factor = 0.03 if self.dtype == torch.float64 else 0.12
        dr = 2.0 ** math.floor(math.log2(step_factor / q_abs_max))
        centered = xyz - xyz.mean(dim=0)
        d_max = 2 * torch.linalg.norm(centered, dim=1).max().item() if xyz.shape[0] > 0 else 0.0
        n_nodes = int(math.ceil(d_max / dr)) + 5
        atom_indices = [torch.nonzero(element_index == i).squeeze(-1) for i in range(len(unique_elements))]

        # The direct sum on request, and for structures with fewer pairs than grid nodes, where it is also cheaper
        n_pairs = sum(
            atom_indices[a].numel() * (atom_indices[a].numel() - 1) // 2 if a == b else atom_indices[a].numel() * atom_indices[b].numel()
            for a, b in element_pairs
        )
        if self.pair_sum == 'direct' or n_pairs <= n_nodes:
            pair_iq = self._direct_pair_iq(xyz, occupancy, atom_indices, element_pairs, form_factors, q)
            return self._finish_iq_parts(pair_iq, q, element_index, occupancy, form_factors, unique_elements, partial_elements, include_self_scattering)

        # On CPU, independent batches run in threads (PyTorch releases the GIL) with one intra-op thread each,
        # since the scatter into the histogram runs on a single thread. The batch size is shared between the threads
        # Threads are only worth starting for at least ~2^16 pairs each
        max_threads = self.num_threads if self.num_threads is not None else torch.get_num_threads()
        n_threads = min(max_threads, max(1, n_pairs // 2**16)) if self.device == 'cpu' else 1
        pairs_per_job = max(1, self._effective_batch_size() // n_threads)

        # Batches of rows for each element pair
        jobs = []
        for pair_number, (a, b) in enumerate(element_pairs):
            n_a, n_b = atom_indices[a].numel(), atom_indices[b].numel()
            rows_per_batch = max(1, pairs_per_job // max(1, n_b))
            for start in range(0, n_a, rows_per_batch):
                if a == b and start + 1 >= n_b:
                    break
                jobs.append((pair_number, a, b, start, min(start + rows_per_batch, n_a)))

        grid = _Grid(jobs, atom_indices, len(element_pairs), n_nodes, dr, acc_dtype, q, n_threads)
        grid.progress = _Progress(len(jobs), self.progress_callback) if self.progress_callback is not None else None
        sinc_sums = _GridPairSum.apply(xyz, occupancy, self, grid)

        pair_iq = torch.zeros(nq, device=self.device, dtype=self.dtype)
        for pair_number, (a, b) in enumerate(element_pairs):
            pair_iq += form_factors[a] * form_factors[b] * sinc_sums[pair_number]

        return self._finish_iq_parts(pair_iq, q, element_index, occupancy, form_factors, unique_elements, partial_elements, include_self_scattering)

    def compute_sq(
        self, 
        iq: torch.Tensor,
        structure: StructureTuple
    ) -> torch.Tensor:
        """
        Compute the structure function S(Q) from I(Q).

        Parameters:
            iq (torch.Tensor): The scattering intensity I(Q).
            structure (StructureTuple): The atomic structure.

        Returns:
            torch.Tensor: The computed S(Q) values.
        """
        sq = iq / structure.form_avg_sq / structure.size

        if self.profile:
            self.profiler.time('S(Q)')

        return sq

    def compute_fq(
        self,
        sq: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the reduced structure function F(Q) from S(Q).

        Parameters:
            sq (torch.Tensor): The structure function S(Q).

        Returns:
            torch.Tensor: The computed F(Q) values.
        """
        fq = self.q.squeeze(-1) * sq

        if self.profile:
            self.profiler.time('F(Q)')

        return fq

    def compute_gr(
        self,
        fq: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the reduced pair distribution function G(r) from F(Q).

        Parameters:
            fq (torch.Tensor): The reduced structure function F(Q).

        Returns:
            torch.Tensor: The computed G(r) values.
        """
        damp = 1 if self.qdamp == 0.0 else torch.exp(-(self.r.squeeze(-1) * self.qdamp).pow(2) / 2)
        lorch_mod = 1 if not self.lorch_mod else torch.sinc(self.q.squeeze(-1) * self.lorch_mod * (torch.pi / self.qmax))

        # sin(q r) depends only on the grids; it is recomputed when update_parameters replaces them
        if getattr(self, '_sin_qr_grids', None) is None or self._sin_qr_grids[0] is not self.q or self._sin_qr_grids[1] is not self.r:
            self._sin_qr = torch.sin(self.q * self.r.permute(1, 0))
            self._sin_qr_grids = (self.q, self.r)

        gr = (2 / torch.pi) * ((fq * self.qstep * lorch_mod) @ self._sin_qr) * damp

        if self.profile:
            self.profiler.time('G(r)')

        return gr
    
    def iq(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        partial: str = None, 
        keep_on_device: bool = False, 
        include_self_scattering: bool = True,
    ) -> Union[IqTuple, List[IqTuple]]:
        """
        Calculate the scattering intensity I(Q) for the given atomic structure(s).

        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object, or as a tuple of (atomic_identities, atomic_positions).
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            partial (str): String on the form 'X-Y' where 'X' and 'Y' are elements in either structure. Used for calculating partial scattering patterns. Default is None.
            keep_on_device (bool): Flag to keep the results on the class device. Default is False, and will return numpy arrays on CPU.
            include_self_scattering (bool): Flag to compute self-scattering contribution. Default is True.

        Returns:
            Union[IqTuple, List[IqTuple]]: IqTuple containing Q-values and scattering intensity I(Q) or a list of such tuples.

        Raises:
            TypeError: If the structure source is of an invalid type.
            IOError: If there is an issue loading the structure from the specified file.
            ValueError: If the file extension is not valid or when providing .cif data file, radii is not provided.
        """
        if self.profile:
            self.profiler.reset()

        structures = self._initialize_structures(structure_source, radii)

        output = []
        for structure in structures:
            iq_values = self.compute_iq(structure, partial, include_self_scattering)
            output_tuple = IqTuple(self.q.squeeze(-1), iq_values)
            if not keep_on_device:
                output_tuple = output_tuple._replace(
                    q=output_tuple.q.detach().cpu().numpy(),
                    i=output_tuple.i.detach().cpu().numpy()
                )
            output.append(output_tuple)

        return output if len(output) > 1 else output[0]

    def sq(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        partial: str = None, 
        keep_on_device: bool = False, 
    ) -> Union[SqTuple, List[SqTuple]]:
        """
        Calculate the structure function S(Q) for the given atomic structure(s).

        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object or as a tuple of (atomic_identities, atomic_positions)
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            partial (str): String on the form 'X-Y' where 'X' and 'Y' are elements in either structure. Used for calculating partial scattering patterns. Default is None.
            keep_on_device (bool): Flag to keep the results on the class device. Default is False, and will return numpy arrays on CPU

        Returns:
            SqTuple containing Q-values and structure function S(Q)
        """
        if self.profile:
            self.profiler.reset()

        structures = self._initialize_structures(structure_source, radii)

        output = []
        for structure in structures:
            iq_values = self.compute_iq(structure, partial, include_self_scattering=False)
            sq_values = self.compute_sq(iq_values, structure)
            output_tuple = SqTuple(self.q.squeeze(-1), sq_values)
            if not keep_on_device:
                output_tuple = output_tuple._replace(
                    q=output_tuple.q.detach().cpu().numpy(),
                    s=output_tuple.s.detach().cpu().numpy()
                )
            output.append(output_tuple)

        return output if len(output) > 1 else output[0]

    def fq(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        partial: str = None, 
        keep_on_device: bool = False, 
    ) -> Union[FqTuple, List[FqTuple]]:
        """
        Calculate the reduced structure function F(Q) for the given atomic structure(s).

        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object, or as a tuple of (atomic_identities, atomic_positions).
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            partial (str): String on the form 'X-Y' where 'X' and 'Y' are elements in either structure. Used for calculating partial scattering patterns. Default is None.
            keep_on_device (bool): Flag to keep the results on the class device. Default is False, and will return numpy arrays on CPU.

        Returns:
            Union[SqTuple, List[SqTuple]]: SqTuple containing Q-values and structure function S(Q) or a list of such tuples.

        Raises:
            TypeError: If the structure source is of an invalid type.
            IOError: If there is an issue loading the structure from the specified file.
            ValueError: If the file extension is not valid or when providing .cif data file, radii is not provided.
        """
        if self.profile:
            self.profiler.reset()

        structures = self._initialize_structures(structure_source, radii)

        output = []
        for structure in structures:
            iq_values = self.compute_iq(structure, partial, include_self_scattering=False)
            sq_values = self.compute_sq(iq_values, structure)
            fq_values = self.compute_fq(sq_values)
            output_tuple = FqTuple(self.q.squeeze(-1), fq_values)
            if not keep_on_device:
                output_tuple = output_tuple._replace(
                    q=output_tuple.q.detach().cpu().numpy(),
                    f=output_tuple.f.detach().cpu().numpy()
                )
            output.append(output_tuple)

        return output if len(output) > 1 else output[0]

    def gr(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        partial: str = None, 
        keep_on_device: bool = False, 
    ) -> Union[GrTuple, List[GrTuple]]:
        """
        Calculate the reduced pair distribution function G(r) for the given atomic structure(s).

        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object, or as a tuple of (atomic_identities, atomic_positions).
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            partial (str): String on the form 'X-Y' where 'X' and 'Y' are elements in either structure. Used for calculating partial scattering patterns. Default is None.
            keep_on_device (bool): Flag to keep the results on the class device. Default is False, and will return numpy arrays on CPU.

        Returns:
            Union[GrTuple, List[GrTuple]]: GrTuple containing r-values and reduced pair distribution function G(r) or a list of such tuples.

        Raises:
            TypeError: If the structure source is of an invalid type.
            IOError: If there is an issue loading the structure from the specified file.
            ValueError: If the file extension is not valid or when providing .cif data file, radii is not provided.
        """
        if self.profile:
            self.profiler.reset()

        structures = self._initialize_structures(structure_source, radii)
        
        output = []
        for structure in structures:
            iq_values = self.compute_iq(structure, partial, include_self_scattering=False)
            sq_values = self.compute_sq(iq_values, structure)
            fq_values = self.compute_fq(sq_values)
            gr_values = self.compute_gr(fq_values)
            output_tuple = GrTuple(self.r.squeeze(-1), gr_values)
            if not keep_on_device:
                output_tuple = output_tuple._replace(
                    r=output_tuple.r.detach().cpu().numpy(),
                    g=output_tuple.g.detach().cpu().numpy()
                )
            output.append(output_tuple)

        return output if len(output) > 1 else output[0]

    def _get_all(
        self,
        structure_source: StructureSourceType,
        radii: Union[List[float], float, None] = None,
        partial: str = None, 
        keep_on_device: bool = False, 
    ) -> Union[AllTuple, List[AllTuple]]:
        """
        Calculate I(Q), S(Q), F(Q), and G(r) for the given atomic structure(s).
        Parameters:
            structure_source (StructureSourceType): Atomic structure source in XYZ/CIF format, ASE Atoms object, or as a tuple of (atomic_identities, atomic_positions).
            radii (Union[List[float], float, None]): List/float of radii/radius of particle(s) to generate with parsed CIF.
            partial (str): String on the form 'X-Y' where 'X' and 'Y' are elements in either structure. Used for calculating partial scattering patterns. Default is None.
            keep_on_device (bool): Flag to keep the results on the class device. Default is False, and will return numpy arrays on CPU.
            include_self_scattering (bool): Flag to compute self-scattering contribution. Default is True.

        Returns:
            Union[AllTuple, List[AllTuple]]: AllTuple containing r-values, Q-values, I(Q), S(Q), F(Q), and G(r) or a list of such tuples.

        Raises:
            TypeError: If the structure source is of an invalid type.
            IOError: If there is an issue loading the structure from the specified file.
            ValueError: If the file extension is not valid or when providing .cif data file, radii is not provided.
        """
        if self.profile:
            self.profiler.reset()

        structures = self._initialize_structures(structure_source, radii)

        output = []
        for structure in structures:
            iq_values, iq_values_self = self._compute_iq_parts(structure, partial)
            iq_values_self_scattering = iq_values + iq_values_self
            sq_values = self.compute_sq(iq_values, structure)
            fq_values = self.compute_fq(sq_values)
            gr_values = self.compute_gr(fq_values)
            output_tuple = AllTuple(
                self.r.squeeze(-1),
                self.q.squeeze(-1),
                iq_values_self_scattering,
                sq_values,
                fq_values,
                gr_values
            )
            if not keep_on_device:
                output_tuple = output_tuple._replace(
                    r=output_tuple.r.detach().cpu().numpy(),
                    q=output_tuple.q.detach().cpu().numpy(),
                    i=output_tuple.i.detach().cpu().numpy(),
                    s=output_tuple.s.detach().cpu().numpy(),
                    f=output_tuple.f.detach().cpu().numpy(),
                    g=output_tuple.g.detach().cpu().numpy()
                )
            output.append(output_tuple)

        return output if len(output) > 1 else output[0]
    

    def _is_notebook(
        self,
    ) -> bool:
        
        """
        Checks if the code is running within a Jupyter Notebook, Google Colab, or other interactive environment.
        
        Returns:
            bool: True if running in a Jupyter Notebook or Google Colab, False otherwise.
        """
        try:
            shell = get_ipython().__class__.__name__
            if shell == 'ZMQInteractiveShell':
                return True # Jupyter notebook or qtconsole
            elif shell == 'google.colab._shell':
                return True # Google Colab
            elif shell == 'Shell':
                return True # Apparently also Colab?
            else:
                return False # Other cases
        except NameError:
            return False # Standard Python Interpreter

    def interact(
        self,
        _cont_updates: bool = False
    ) -> None:

        """
        Initiates an interactive visualization and data analysis tool within a Jupyter Notebook or Google Colab environment.

        Args:
            _cont_updates (bool, optional): If True, enables continuous updates for interactive widgets. Defaults to False.
        """

        # Check if interaction is valid
        if not self._is_notebook():
            print("FAILED: Interactive mode is exlusive to Jupyter Notebook or Google Colab")
            return

        # Scattering parameters
        qmin = self.qmin
        qmax = self.qmax
        qstep = self.qstep
        qdamp = self.qdamp
        rmin = self.rmin
        rmax = self.rmax
        rstep = self.rstep
        rthres = self.rthres
        biso = self.biso
        device = 'cuda' if torch.cuda.is_available() else self.device
        batch_size = self._effective_batch_size()
        lorch_mod = self.lorch_mod
        radiation_type = self.radiation_type
        profile = False

        with importlib.resources.open_binary('debyecalculator.display_assets', 'choose_hardware.png') as f:
            choose_hardware_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'batch_size.png') as f:
            batch_size_img = f.read()
        
        """ Utility widgets """

        # Spacing widget
        spacing_10px = widgets.Text(description='', layout=Layout(visibility='hidden', height='10px'), disabled=True)
        spacing_5px = widgets.Text(description='', layout=Layout(visibility='hidden', height='5px'), disabled=True)

        """ File Selection Tab """

        # Load examples
        load_examples = widgets.Button(description='Load Example Data')
        
        @load_examples.on_click
        def update_example_files(change):
            global global_file_widgets
            global upload
        
            file_widgets = [HBox([
                widgets.Text("Incl.", disabled=True, layout=Layout(width='7%')),
                widgets.Text("File Name", disabled=True, layout=Layout(width='70%')),
                widgets.Text("Particle Radius [Å]", disabled=True, layout=Layout(width='23%')),
            ], layout=Layout(justify_content='space-around'))]
            
            file_list = '<strong>Uploaded Files:</strong><br>'

            # CIF Example
            with importlib.resources.open_binary('debyecalculator.data', 'AntiFluorite_Co2O.cif') as f:
                example_dict = {}
                example_dict['content'] = f.read()
                example_dict['name'] = 'AntiFluorite_Co2O.cif'
                example_dict['type'] = ''
                example_dict['size'] = 1209
                example_dict['last_modified'] = datetime(2023, 8, 2, 13, 7, 38, 424000, tzinfo=timezone.utc)
                upload = widgets.FileUpload(value=(example_dict,), accept='.xyz,.cif', multiple=True)
                create_file_widgets(example_dict, file_widgets)

            # XYZ Example
            with importlib.resources.open_binary('debyecalculator.data', 'AntiFluorite_Co2O_r10.xyz') as f:
                example_dict = {}
                example_dict['content'] = f.read()
                example_dict['name'] = 'AntiFluorite_Co2O_r10.xyz'
                example_dict['type'] = ''
                example_dict['size'] = 1209
                example_dict['last_modified'] = datetime(2023, 8, 2, 13, 7, 38, 424000, tzinfo=timezone.utc)
                upload.value += (example_dict,)
                create_file_widgets(example_dict, file_widgets)

            upload_text.value = file_list

            global_file_widgets = file_widgets

            upload.observe(update_uploaded_files, names='value')
            
            clear_output(wait=True)
            display_tabs()

        # Layout
        file_tab_layout = Layout(
            display='flex',
            flex_flow='column',
            align_items='stretch',
            order='solid',
            width='90%',
        )

        # File selection sizes
        header_widths = [105*1.8, 130*1.8]
        header_widths = [str(i)+'px' for i in header_widths]
        
        # Upload files
        # Specify the allowed file extensions
        allowed_extensions = ['.cif', '.xyz']

        # Create FileUpload widget with the specified extensions
        global upload
        upload = widgets.FileUpload(accept=','.join(allowed_extensions), multiple=True)
        upload_text = widgets.HTML()

        # Dictionary to store uploaded files and associated float values
        radii_inputs = {}
        file_names = {}
        checkboxes = {}

        global global_file_widgets
        global_file_widgets = [HBox([
            widgets.Text("Incl.", disabled=True, layout=Layout(width='7%')),
            widgets.Text("File Name", disabled=True, layout=Layout(width='70%')),
            widgets.Text("Particle Radius [Å]", disabled=True, layout=Layout(width='23%')),
        ], layout=Layout(justify_content='space-around'))]

        # File selection Tab
        file_tab = VBox([
            VBox([HBox([upload, load_examples], layout=Layout(justify_content='space-around')), upload_text],
                 layout=Layout(justify_content='flex-start')),
            VBox(global_file_widgets),
        ], layout = file_tab_layout)
        
        """ Scattering Options Tab """

        # Load display_assets
        with importlib.resources.open_binary('debyecalculator.display_assets', 'qslider.png') as f:
            qslider_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'rslider.png') as f:
            rslider_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'qdamp.png') as f:
            qdamp_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'global_biso.png') as f:
            global_biso_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'a.png') as f:
            a_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'a_inv.png') as f:
            a_inv_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'a_sq.png') as f:
            a_sq_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'qstep.png') as f:
            qstep_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'rstep.png') as f:
            rstep_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'rthres.png') as f:
            rthres_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'radiation_type.png') as f:
            radiation_type_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'scattering_parameters.png') as f:
            scattering_parameters_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'presets.png') as f:
            presets_img = f.read()

        # Radiation 
        radtype_button = widgets.ToggleButtons(
            options=['xray', 'neutron'],
            value=radiation_type,
            layout = Layout(width='800px'),
            button_style='primary'
        )

        # Q value slider
        qslider = widgets.FloatRangeSlider(
            value=[qmin, qmax],
            min=0.0, max=50.0, step=0.01,
            orientation='horizontal',
            readout=True,
            style={'font_weight':'bold', 'slider_color': 'white', 'description_width': '100px'},
            layout = widgets.Layout(width='80%'),
        )

        # r value slider
        rslider = widgets.FloatRangeSlider(
            value=[rmin, rmax],
            min=0, max=100.0, step=rstep,
            orientation='horizontal',
            readout=True,
            style={'font_weight':'bold', 'slider_color': 'white', 'description_width': '100px'},
            layout = widgets.Layout(width='80%'),
        )

        # Qdamp box
        qdamp_box = widgets.FloatText(
            min=0.00,max=0.10, step=0.01,
            value=qdamp, 
            layout = widgets.Layout(width='50px'),
        )

        # B iso box
        biso_box = widgets.FloatText(
            min=0.00, max=1.00, step=0.01,
            value=biso,
            layout = widgets.Layout(width='50px'),
        )

        # Qstep box
        qstep_box = widgets.FloatText(
            min = 0.001, max = 1, step=0.001,
            value=qstep,
            layout=Layout(width='50px'),
        )

        # rstep box
        rstep_box = widgets.FloatText(
            min = 0.001, max = 1, step=0.001,
            value=rstep,
            layout=Layout(width='50px'),
        )

        # rthreshold box
        rthres_box = widgets.FloatText(
            min = 0.001, max = 1, step=0.001,
            value=rthres,
            layout=Layout(width='50px'),
        )

        # Lorch modification button
        lorch_mod_button = widgets.ToggleButton(
            value=lorch_mod,
            description='Lorch modification (OFF)',
            layout=Layout(width='250px'),
            button_style='primary',
        )
        
        # SAS preset button
        sas_preset_button = widgets.Button(
            description = 'Small Angle Scattering preset',
            layout=Layout(width='300px'),
            button_style='primary',
        )

        # Powder diffraction preset
        pd_preset_button = widgets.Button(
            description = 'Powder Diffraction preset',
            layout=Layout(width='300px'),
            button_style='primary',
        )
        
        # Total scattering preset
        ts_preset_button = widgets.Button(
            description = 'Total Scattering preset',
            layout=Layout(width='300px'),
            button_style='primary',
        )
        
        # Total scattering preset
        reset_button = widgets.Button(
            description = 'Reset scattering options',
            layout=Layout(width='300px'),
            button_style='danger',
        )

        # Scattering Tab sizes
        header_widths = [90*1.15, 135*1.15, 110*1.15]
        header_widths = [str(i)+'px' for i in header_widths]
        a_inv_width = '27px'
        a_width = '12px'
        a_sq_width = '19px'
        
        # Scattering tab
        scattering_tab = VBox([
            # Radiation button
            widgets.Image(value=radiation_type_img, format='png', layout=Layout(object_fit='contain', width=header_widths[0])),
            radtype_button,

            spacing_10px,

            # Scattering parameters
            widgets.Image(value=scattering_parameters_img, format='png', layout=Layout(object_fit='contain', width=header_widths[1])),

            # Q slider
            HBox([
                # Q slider img
                HBox([widgets.Image(value=qslider_img, format='png', layout=Layout(object_fit='contain', width='120px'))], layout=Layout(width='150px')),
                # Q slider
                qslider,
            ]),

            spacing_5px,

            # r slider
            HBox([
                # r slider img
                HBox([widgets.Image(value=rslider_img, format='png', layout=Layout(object_fit='contain', width='110px'))], layout=Layout(width='150px')),
                # r slider
                rslider, 
            ]),

            spacing_5px,

            # Other
            HBox([
                # Qstep img
                HBox([widgets.Image(value=qstep_img, format='png', layout=Layout(object_fit='contain', object_position='', width='65px'))], layout=Layout(width='75px')),
                # Qstep box
                qstep_box, 
                
                # r step img
                widgets.Text(description='', layout=Layout(visibility='hidden', width='60px'), disabled=True),
                HBox([widgets.Image(value=rstep_img, format='png', layout=Layout(object_fit='contain', object_position='', width='55px'))], layout=Layout(width='65px')),
                # r step box
                rstep_box,

                # Q damp img
                widgets.Text(description='', layout=Layout(visibility='hidden', width='60px'), disabled=True),
                HBox([widgets.Image(value=qdamp_img, format='png', layout=Layout(object_fit='contain', object_position='', width='75px'))], layout=Layout(width='85px')),
                # Q damp box
                qdamp_box,

                # r thres img
                widgets.Text(description='', layout=Layout(visibility='hidden', width='60px'), disabled=True),
                HBox([widgets.Image(value=rthres_img, format='png', layout=Layout(object_fit='contain', object_position='', width='55px'))], layout=Layout(width='65px')),
                # r thres
                rthres_box,
                
                # Global B iso img
                widgets.Text(description='', layout=Layout(visibility='hidden', width='60px'), disabled=True),
                HBox([widgets.Image(value=global_biso_img, format='png', layout=Layout(object_fit='contain', object_position='', width='95px'))], layout=Layout(width='105px')),
                # Global B iso box
                biso_box,
            ]),
            
            spacing_5px,

            # Global B iso
            HBox([
                # Lorch mod button
                lorch_mod_button, 
                # Unit
                HBox([widgets.Image(value=a_img, format='png', layout=Layout(object_fit='contain', width=a_width, visibility='hidden'))], layout=Layout(width='50px')),
            ]),

            spacing_10px,

            # Presets
            widgets.Image(value=presets_img, format='png', layout=Layout(object_fit='contain', width=header_widths[2])),
            HBox([sas_preset_button, pd_preset_button, ts_preset_button, reset_button]),
        ])

        """ Plotting Options """

        # Load display display_assets
        with importlib.resources.open_binary('debyecalculator.display_assets', 'iq_scaling.png') as f:
            iq_scaling_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'show_hide.png') as f:
            show_hide_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'max_norm.png') as f:
            max_norm_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'iq.png') as f:
            iq_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'sq.png') as f:
            sq_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'fq.png') as f:
            fq_img = f.read()
        with importlib.resources.open_binary('debyecalculator.display_assets', 'gr.png') as f:
            gr_img = f.read()
        
        # Y-axis I(Q) scale button
        scale_type_button = widgets.ToggleButtons( options=['linear', 'logarithmic'], value='linear', button_style='primary', layout=Layout(width='600'))

        # Show/Hide buttons
        show_iq_button = widgets.Checkbox(value = True)
        show_sq_button = widgets.Checkbox(value = True)
        show_fq_button = widgets.Checkbox(value = True)
        show_gr_button = widgets.Checkbox(value = True)

        # Max normalize buttons
        normalize_iq = widgets.Checkbox(value = False)
        normalize_sq = widgets.Checkbox(value = False)
        normalize_fq = widgets.Checkbox(value = False)
        normalize_gr = widgets.Checkbox(value = False)
        
        # Plotting tab sizes
        function_offset = '-90px 3px'
        function_size = 35
        header_scale = 0.95
        header_widths = [130, 120, 147]
        header_widths = [str(i * header_scale)+'px' for i in header_widths]

        # Plotting tab 
        plotting_tab = VBox([
            # I(Q) scaling img
            widgets.Image(value=iq_scaling_img, format='png', layout=Layout(object_fit='contain', width=header_widths[0])),
            scale_type_button,
            
            spacing_10px,
            
            # Show / Hide img
            widgets.Image(value=show_hide_img, format='png', layout=Layout(object_fit='contain', width=header_widths[1])),
            
            # Options
            HBox([
                HBox([show_iq_button, widgets.Image(value=iq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([show_sq_button, widgets.Image(value=sq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([show_fq_button, widgets.Image(value=fq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([show_gr_button, widgets.Image(value=gr_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
            ]),

            spacing_10px,

            # Max normalization img
            widgets.Image(value=max_norm_img, format='png', layout=Layout(object_fit='contain', width=header_widths[2])),

            # Options
            HBox([
                HBox([normalize_iq, widgets.Image(value=iq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([normalize_sq, widgets.Image(value=sq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([normalize_fq, widgets.Image(value=fq_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
                HBox([normalize_gr, widgets.Image(value=gr_img, format='png', width=function_size, layout=Layout(object_fit='contain', object_position=function_offset))]),
            ]),
        ])


        """ Hardware Options Tab """

        # Hardware button
        hardware_button = widgets.ToggleButtons(options=['cpu', 'cuda'], value=device, button_style='primary')

        # Distance batch-size box
        batch_size_box = widgets.IntText(min = 100, max = 10000, value=batch_size)
        
        # Hardware tab sizes
        header_scale = 1
        header_widths = [120, 175]
        header_widths = [str(i * header_scale)+'px' for i in header_widths]

        # Hardware tab
        hardware_tab = VBox([
            # Choose hardware img
            widgets.Image(value=choose_hardware_img, format='png', layout=Layout(object_fit='contain', width=header_widths[0])),

            # Hardware box
            hardware_button,

            spacing_10px,

            # Distance batch_size img
            widgets.Image(value=batch_size_img, format='png', layout=Layout(object_fit='contain', width=header_widths[1])),

            # Distance batch size box
            batch_size_box,
        ])


        """ Display tabs """
    
        # Display Tabs
        tabs = widgets.Tab([
            file_tab,
            scattering_tab,
            plotting_tab,
            hardware_tab,
        ])
    
        # Set tab titles
        tabs.set_title(0, 'File Selection')
        tabs.set_title(1, 'Scattering Options')
        tabs.set_title(2, 'Plotting Options')
        tabs.set_title(3, 'Hardware Options')
        
        # Plot button and Download buttons
        plot_button = widgets.Button(description='Plot data', layout=Layout(width='50%', height='90%'), button_style='primary', icon='fa-pencil-square-o')
        download_button = DownloadButton(zip_filename='DebyeCalculator_output.zip', description='Download data',
                                         layout=Layout(width='50%', height='90%'), button_style='success', icon='fa-download')
        
        # Tab index observer
        global selected_tab_idx
        selected_tab_idx = 0

        def on_tab_change(change):
            global selected_tab_idx
            selected_tab_idx = change['new']

        def display_tabs():
            global global_file_widgets
            global upload

            file_tab = VBox([
            VBox([HBox([upload, load_examples], layout=Layout(justify_content='space-around')), upload_text],
                 layout=Layout(justify_content='flex-start')),
            VBox(global_file_widgets),
        ], layout = file_tab_layout)

            tabs = widgets.Tab([
                file_tab,
                scattering_tab,
                plotting_tab,
                hardware_tab,
            ])
            # Set tab titles
            tabs.set_title(0, 'File Selection')
            tabs.set_title(1, 'Scattering Options')
            tabs.set_title(2, 'Plotting Options')
            tabs.set_title(3, 'Hardware Options')
            
            tabs.selected_index = selected_tab_idx

            display(VBox([tabs, HBox([plot_button, download_button], layout=Layout(width='100%', height='50px'))]))
        
            tabs.observe(on_tab_change, names='selected_index')

        """ Observer utility """

        # Upload observer
        def create_file_widgets(file_info, file_widgets):

            file_name = file_info['name']

            # Add FloatText widget for ".cif" files
            is_cif = file_name.lower().endswith('.cif')
            checkboxes[file_name] = widgets.ToggleButton(
                value=True,
                description='',
                disabled=False,
                button_style='success',
                tooltip='',
                icon='check-square-o',
                layout=Layout(width='7%')
            )
            file_names[file_name] = widgets.Text(file_name, disabled=True, layout=Layout(width='70%'))
            radii_inputs[file_name] = widgets.FloatText(value=5.0, disabled=not is_cif, 
                                                layout=Layout(width='23%', visibility = 'hidden' if not is_cif else 'visible'))
            
            file_widgets.append(HBox([checkboxes[file_name], file_names[file_name], radii_inputs[file_name]],
                                layout=Layout(justify_content='space-around')))
            
            # Add an observer for each ToggleButton
            checkboxes[file_name].observe(partial(callback_toggle_button, file_name=file_name), names='value')

        def callback_toggle_button(change, file_name):
            if change['owner'].value:
                change['owner'].button_style = 'success'
                change['owner'].icon = 'check-square-o'
            else:
                change['owner'].button_style = ''
                change['owner'].icon = 'minus'

        def update_uploaded_files(change):
            global global_file_widgets
            global upload
        
            file_widgets = [HBox([
                widgets.Text("Incl.", disabled=True, layout=Layout(width='7%')),
                widgets.Text("File Name", disabled=True, layout=Layout(width='70%')),
                widgets.Text("Particle Radius [Å]", disabled=True, layout=Layout(width='23%')),
            ], layout=Layout(justify_content='space-around'))]
            
            num_files = len(upload.value)
            #upload.value = change['new']

            if num_files > 0:
                file_list = '<strong>Uploaded Files:</strong><br>'
                for file_info in upload.value:
                    create_file_widgets(file_info, file_widgets)

            upload_text.value = file_list

            global_file_widgets = file_widgets
            
            clear_output(wait=True)
            display_tabs()
                              
        upload.observe(update_uploaded_files, names='value')

        tabs.observe(on_tab_change, names='selected_index')

        """ Plotting utility """

        def togglelorch(change):
            if change['new']:
                lorch_mod_button.description = 'Lorch modification (ON)'
            else:
                lorch_mod_button.description = 'Lorch modification (OFF)'

        lorch_mod_button.observe(togglelorch, 'value')

        @sas_preset_button.on_click
        def sas_preset(b=None):
            # Change scale type
            scale_type_button.value = 'logarithmic'

            # Hide all but IQ
            show_iq_button.value = True
            show_fq_button.value = False
            show_sq_button.value = False
            show_gr_button.value = False

            # Set qmin and qmax
            qslider.value = [0.0, 3.0]
            qstep_box.value = 0.01
        
        @pd_preset_button.on_click
        def pd_preset(b=None):
            # Change scale type
            scale_type_button.value = 'linear'

            # Hide all but IQ
            show_iq_button.value = True
            show_fq_button.value = False
            show_sq_button.value = False
            show_gr_button.value = False

            # Set qmin and qmax
            qslider.value = [1.0, 8.0]
            qstep_box.value = 0.1
        
        @ts_preset_button.on_click
        def ts_preset(b=None):
            # Change scale type
            scale_type_button.value = 'linear'

            # Hide all but IQ
            show_iq_button.value = True
            show_fq_button.value = True
            show_sq_button.value = False
            show_gr_button.value = True

            # Set qmin and qmax
            qslider.value = [1.0, 30.0]
            qstep_box.value = 0.05
        
        @reset_button.on_click
        def reset(b=None):
            # Change scale type
            scale_type_button.value = 'linear'

            # Hide all but IQ
            show_iq_button.value = True
            show_fq_button.value = True
            show_sq_button.value = True
            show_gr_button.value = True

            # Set qmin and qmax
            qslider.value = [1.0, 30.0]
            rslider.value = [0.0, 20.0]
            qstep_box.value = 0.1
            rstep_box.value = 0.01
            biso_box.value = 0.3
            qdamp_box.value = 0.04
            rthres_box.value = 0.0

        def update_figure(debye_outputs, _unity_sq=True):

            xseries, yseries = [], []
            xlabels, ylabels = [], []
            scales, titles = [], []
            axis_ids = []

            normalize_iq_text = ' [counts]' if not normalize_iq.value else ' [normalized]'
            normalize_sq_text = '' if not normalize_iq.value else ' [normalized]'
            normalize_fq_text = '' if not normalize_iq.value else ' [normalized]'
            normalize_gr_text = '' if not normalize_iq.value else ' [normalized]'
            
            labels = [out[0] for out in debye_outputs]
            for do in [out[1] for out in debye_outputs]:
                if show_iq_button.value:
                    axis_ids.append(0)
                    xseries.append(do[1]) # q
                    iq_ = do[2] if not normalize_iq.value else do[2]/max(do[2]) 
                    yseries.append(iq_) # iq
                    xlabels.append('$Q$ [$Å^{-1}$]')
                    ylabels.append('$I(Q)$' + normalize_iq_text)
                    if scale_type_button.value == 'logarithmic':
                        scales.append('log')
                    else:
                        scales.append('linear')
                    scale = scale_type_button.value
                    titles.append('Scattering Intensity, I(Q)')
                if show_sq_button.value:
                    axis_ids.append(1)
                    xseries.append(do[1]) # q
                    sq_ = do[3] if not normalize_sq.value else do[3]/max(do[3]) 
                    yseries.append(sq_) # sq
                    xlabels.append('$Q$ [$Å^{-1}$]')
                    ylabels.append('$S(Q)$' + normalize_sq_text)
                    scales.append('linear')
                    titles.append('Structure Function, S(Q)')
                if show_fq_button.value:
                    axis_ids.append(2)
                    xseries.append(do[1]) # q
                    fq_ = do[4] if not normalize_fq.value else do[4]/max(do[4]) 
                    yseries.append(fq_) # fq
                    xlabels.append('$Q$ [$Å^{-1}$]')
                    ylabels.append('$F(Q)$'+ normalize_fq_text)
                    scales.append('linear')
                    titles.append('Reduced Structure Function, F(Q)')
                if show_gr_button.value:
                    axis_ids.append(3)
                    xseries.append(do[0]) # r
                    gr_ = do[5] if not normalize_gr.value else do[5]/max(do[5]) 
                    yseries.append(gr_) # gr
                    xlabels.append('$r$ [$Å$]')
                    ylabels.append('$G(r)$' + normalize_gr_text)
                    scales.append('linear')
                    titles.append('Reduced Pair Distribution Function, G(r)')

            num_plots = int(show_iq_button.value) + int(show_sq_button.value) + int(show_fq_button.value) + int(show_gr_button.value) 
            if num_plots == 4:
                fig, axs = plt.subplots(2,2,figsize=(12, 8), dpi=75)
                axs = axs.ravel()
            elif num_plots == 3:
                fig, axs = plt.subplots(3,1,figsize=(12,8), dpi=75)
            elif num_plots == 2:
                fig, axs = plt.subplots(2,1,figsize=(12,8), dpi=75)
            elif num_plots == 1:
                fig, axs = plt.subplots(figsize=(12,6), dpi=75)
                axs = [axs]
            else:
                return

            for i,(x,y,xl,yl,s,t,l) in enumerate(zip(xseries, yseries, xlabels, ylabels, scales, titles, np.repeat(labels, num_plots))):
                
                ii = i % num_plots
                axs[ii].set_xscale(s)
                axs[ii].set_yscale(s)
                axs[ii].plot(x,y, label=l)
                axs[ii].set(xlabel=xl, ylabel=yl, title=t)
                axs[ii].relim()
                axs[ii].autoscale_view()
                axs[ii].grid(alpha=0.2, which='both')
                axs[ii].legend()

            fig.tight_layout()

        @plot_button.on_click
        def update_parameters(b=None):
            global debye_outputs
            global upload

            debye_outputs = []
            download_button.reset()

            # Collect Metadata
            metadata ={
                'qmin': qslider.value[0],
                'qmax': qslider.value[1],
                'qdamp': qdamp_box.value,
                'qstep': qstep_box.value,
                'rmin': rslider.value[0], 
                'rmax': rslider.value[1],
                'rstep': rstep_box.value, 
                'rthres': rthres_box.value,
                'biso': biso_box.value,
                'device': hardware_button.value,
                'batch_size': batch_size_box.value, 
                'lorch_mod': lorch_mod_button.value,
                'radiation_type': radtype_button.value
            }

            # Loop thorugh all the files
            for i, upload_file in enumerate(upload.value):
                name = upload_file['name']
                suffix = name.split('.')[-1]
                if checkboxes[name].value:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.' + suffix, mode = 'w') as temp_file:
                        temp_content = BytesIO(upload_file['content']).read().decode()
                        temp_filename = temp_file.name
                        temp_file.write(temp_content)
                        temp_file.flush()
                        try:
                            # TODO if not changed, dont make new object
                            debye_calc = DebyeCalculator(
                                device=hardware_button.value,
                                batch_size=batch_size_box.value,
                                radiation_type=radtype_button.value,
                                qmin=qslider.value[0],
                                qmax=qslider.value[1],
                                qstep=qstep_box.value, 
                                qdamp=qdamp_box.value,
                                rmin=rslider.value[0],
                                rmax=rslider.value[1], 
                                rstep=rstep_box.value,
                                rthres=rthres_box.value, 
                                biso=biso_box.value,
                                lorch_mod=lorch_mod_button.value
                            )
                            if radii_inputs[name].layout.visibility == 'visible' and radii_inputs[name].value > 8:
                                print(f'Generating nanoparticle of radius {radii_inputs[name].value} Å, using {name} ...')
                            if suffix == 'cif':
                                temp_structure = generate_nanoparticles(temp_filename, radii=radii_inputs[name].value, disable_pbar=True,
                                                                        _return_ase=True, device=hardware_button.value)[0].ase_structure
                                download_button.add_file_structure(ase_structure = temp_structure, filename='structure.xyz', subfolder=name)
                                all_tuple = debye_calc._get_all(temp_structure)
                            else:
                                all_tuple = debye_calc._get_all(temp_filename)

                            debye_outputs.append((name, all_tuple))

                            download_button.add_file_csv(x=all_tuple.q, y=all_tuple.i, filename='I(Q).csv', subfolder=name, metadata=metadata)
                            download_button.add_file_csv(x=all_tuple.q, y=all_tuple.s, filename='S(Q).csv', subfolder=name, metadata=metadata)
                            download_button.add_file_csv(x=all_tuple.q, y=all_tuple.f, filename='F(Q).csv', subfolder=name, metadata=metadata)
                            download_button.add_file_csv(x=all_tuple.r, y=all_tuple.g, filename='G(r).csv', subfolder=name, metadata=metadata)

                        except Exception as e:
                            print(f'FAILED: Could not load data file: {name}', end='\r')
                            raise e

            # Clear and display
            clear_output(wait=True)
            display_tabs()
            
            #print(debye_outputs)

            if len(debye_outputs) < 1:
                print('FAILED: Please select data file(s)', end="\r")
                return

            update_figure(debye_outputs)

        # Display tabs when function is called
        display_tabs()

class DownloadButton(widgets.Button):
    def __init__(self, zip_filename: str, **kwargs):
        super(DownloadButton, self).__init__(**kwargs)
        self.files = {}  # Dictionary to store filenames and contents by subfolder
        self.zip_filename = zip_filename
        self.on_click(self.__on_click)

    def reset(self):
         self.files = {}

    def add_file_csv(self, x, y, filename: str, subfolder: str, metadata: dict):
        output = ''
        content = "\n".join([",".join(map(str, np.around(row,len(str(metadata['qstep']))+5))) for row in np.stack([x, y]).T])
        for k,v in metadata.items():
            output += f'{k}:{v}\n'
        output += '\n'
        output += content

        if subfolder not in self.files:
            self.files[subfolder] = []
        self.files[subfolder].append((filename, output))

    def add_file_structure(self, ase_structure, filename: str, subfolder: str):
        # Get atomic properties
        positions = ase_structure.get_positions()
        elements = ase_structure.get_chemical_symbols()
        num_atoms = len(ase_structure)
        
        # Make header
        header = str(num_atoms) + "\n\n"
        
        # Join content 
        output = header + "\n".join([el + '\t' + "\t".join(map(str,np.around(row, 5))) for row, el in zip(positions, elements)])

        if subfolder not in self.files:
            self.files[subfolder] = []
        self.files[subfolder].append((filename, output))

    def __on_click(self, b):
        if not self.files:
            raise ValueError("Files must be added before clicking the button.")

        zip_buffer = BytesIO()

        with zipfile.ZipFile(zip_buffer, 'a', zipfile.ZIP_DEFLATED, False) as zip_file:
            for subfolder, file_list in self.files.items():
                for filename, content in file_list:
                    zip_file.writestr(f"{subfolder}/{filename}", content)

        zip_buffer.seek(0)
        zip_payload = base64.b64encode(zip_buffer.read()).decode()
        zip_digest = hashlib.md5(zip_buffer.getvalue()).hexdigest()  # bypass browser cache
        zip_id = f'dl_{zip_digest}'

        display(
            HTML(
                f"""
                    <html>
                    <body>
                    <a id="{zip_id}" download="{self.zip_filename}" href="data:application/zip;base64,{zip_payload}" download>
                    </a>

                    <script>
                    (function download() {{
                    document.getElementById('{zip_id}').click();
                    }})()
                    </script>

                    </body>
                    </html>
                """
            )
        )
