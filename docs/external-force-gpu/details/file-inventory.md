# File Inventory

[← Back to Overview](../README.md) · [Constraints & Issues](constraints-and-issues.md)

---

All modifications are annotated with the tag **`hclu`** for traceability.

## New Files

| File | Description |
|---|---|
| [`external_force_comm_gpu.h`](../../../src/gromacs/mdlib/external_force_comm_gpu.h) | Public header: `ExternalForceCommConfig`, `ExternalForceCommGpu` class |
| [`external_force_comm_gpu.cpp`](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp) | CUDA kernels, IPC setup, socket server, per-step communication (~587 lines) |

## Modified Files (GROMACS C++ / CUDA)

| File | Lines | Change |
|---|---|---|
| [`CMakeLists.txt`](../../../src/gromacs/mdlib/CMakeLists.txt) | L65, L78 | Added source to build lists |
| [`sim_util.cpp`](../../../src/gromacs/mdlib/sim_util.cpp) | [L1610-L1615](../../../src/gromacs/mdlib/sim_util.cpp#L1610-L1615) | GPU buffer clear guard for virial steps |
| [`sim_util.cpp`](../../../src/gromacs/mdlib/sim_util.cpp) | [L2587-L2670](../../../src/gromacs/mdlib/sim_util.cpp#L2587-L2670) | External force block in `do_force()` |
| [`runner.cpp`](../../../src/gromacs/mdrun/runner.cpp) | [L2326-L2430](../../../src/gromacs/mdrun/runner.cpp#L2326-L2430) | Init in `Mdrunner::mdrunner()` |
| [`md.cpp`](../../../src/gromacs/mdrun/md.cpp) | — | Annotations (commented-out debug prints) |
| [`forcerec.h`](../../../src/gromacs/mdtypes/forcerec.h) | — | `externalForceComm` unique_ptr member |
| [`mdrunoptions.h`](../../../src/gromacs/mdtypes/mdrunoptions.h) | — | `externalForceEnabled`, `externalForcePort` fields |
| [`legacymdrunoptions.h`](../../../src/gromacs/mdrun/legacymdrunoptions.h) | — | `-extforcegpu`, `-extport` CLI options |
| [`leapfrog_gpu.cpp`](../../../src/gromacs/mdlib/leapfrog_gpu.cpp) | — | Debug prints (commented out) |
| [`leapfrog_gpu_internal.cu`](../../../src/gromacs/mdlib/leapfrog_gpu_internal.cu) | — | Debug prints (commented out) |
| [`gmxManageFFTLibraries.cmake`](../../../cmake/gmxManageFFTLibraries.cmake) | — | MKL target duplicate guard |

## Python Client Files

Located in `MolFM/interface/gmx/`:

| File | Description |
|---|---|
| `base_wrapper.py` | `ExternalForceBaseWrapper` (ABC): subprocess, socket, IPC, loop, cleanup. `ExternalForceTest`: constant-force test. |
| `utils.py` | `parse_gmx_args()`: shared CLI argument definitions |
| `ase_wrapper.py` | `ASECalculatorWrapper`: generic ASE calculator interface. `MACEForceWrapper`: MACE convenience subclass. |
| `mace_wrapper.py` | `MACEForceWrapper` (legacy standalone): direct MACE integration without ASE abstraction |
| `e2former_wrapper.py` | `E2FormerWrapper`: E2Former/MolFM via `ModelInterface`, GPU-native data path |
| `harmonic_wrapper.py` | `HarmonicForceTest`: PBC harmonic test potential |

## Topology Tool

| File | Description |
|---|---|
| `MolFM/gromacs_interface/tools/gen_zero_top3.py` | Zeroes all classical force-field parameters (bonds k=0, angles k=0, dihedrals removed, charges=0, LJ ε=0, SETTLE preserved) |

---

[← Back to Overview](../README.md) · [Previous: Constraints & Issues](constraints-and-issues.md)
