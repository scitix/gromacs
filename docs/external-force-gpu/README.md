# External Force GPU Communication

> **Author:** Haocheng Lu  
> **Tag:** `hclu`  
> **Base GROMACS Version:** 2025.3  
> **Date:** 2026-03-01  

---

## What Is This

This module extends GROMACS to support **real-time coupling with an external GPU-based force calculator** (e.g., a neural-network potential running in Python/PyTorch). GROMACS and the external process share a contiguous GPU memory buffer via **CUDA IPC**; a lightweight **TCP socket** provides step-level synchronisation signals. No scientific data traverses host memory on the fast path.

```
┌──────────────────────────────────────────────────────────────┐
│                    GROMACS  (C++ / CUDA)                     │
│  1. Write positions → shared GPU buffer [0, 3N)             │
│  2. Send "done" ──── TCP socket ────►                        │
│  3. Recv "done" ◄── TCP socket ────                          │
│  4. Read forces from shared GPU buffer [3N, 6N)              │
└──────────────────────────────────────────────────────────────┘
                          ▲
                          │  CUDA IPC  (zero-copy shared GPU memory)
                          ▼
┌──────────────────────────────────────────────────────────────┐
│                    Python  (PyTorch / CuPy)                  │
│  1. Recv "done" — positions ready                            │
│  2. Read positions, run ML model on GPU                      │
│  3. Write forces + energy to shared buffer                   │
│  4. Send "done" — forces ready                               │
└──────────────────────────────────────────────────────────────┘
```

> **Details →** [Architecture & Design Principles](details/architecture.md)

---

## Constraints

| # | Constraint | Reason |
|---|---|---|
| 1 | **Single GPU only** | CUDA IPC handle bound to one device context. Multi-GPU rejected at startup. |
| 2 | **Single MPI rank only** | No domain decomposition. Shared buffer sized for all *N* atoms on one rank. |
| 3 | **GPU update required** (`-update gpu`) | Relies on `StatePropagatorDataGpu` for device-resident coordinates/forces. |
| 4 | **GROMACS compiled without MPI** | Use `-ntmpi 1 -ntomp 1`. External force interface does not support MPI-parallelised runs. |
| 5 | **Blocking synchronisation** | Each MD step blocks until the external process finishes. |
| 6 | **Zeroed topology required** | All classical force-field parameters must be zero. See [Preparing a Zeroed Topology](#preparing-a-zeroed-topology). |
| 7 | **No pressure coupling** | Set `pcoupl = no`. Virial steps still occur at energy/log output intervals — this is normal. |
| 8 | **Single precision only** | Energy copy uses `sizeof(float)`. Double-precision builds produce incorrect results. |

> **Details →** [Full constraint analysis, known issues & future work](details/constraints-and-issues.md)

---

## Shared GPU Memory Layout

Let *N* = number of atoms. Total allocation: **(7N + 1) × 4 bytes**.

| Offset (floats) | Size | Content | Writer |
|---|---|---|---|
| `[0, 3N)` | 3N | Positions *(x, y, z)* per atom — **nm** | GROMACS (every step) |
| `[3N, 6N)` | 3N | Forces *(fx, fy, fz)* per atom — **kJ/(mol·nm)** | Python (every step) |
| `[6N, 7N)` | N | Atomic numbers (int32 as float) | GROMACS (once, at init) |
| `[7N, 7N+1)` | 1 | Scalar potential energy — **kJ/mol** | Python (every step) |

**Unit convention:** positions in nm, forces in kJ/(mol·nm), energy in kJ/mol.  
If your ML model uses eV/Å (e.g., MACE): `E_kJ = E_eV × 96.4853`, `F_kJ_nm = F_eV_Å × 964.853`.

> **Details →** [Buffer geometry, CUDA kernels, BaseData struct](details/memory-layout.md)

---

## Per-Step Communication Protocol

```
Step i:
  GROMACS                                 Python
  ───────                                 ──────
  1. Kernel: copy positions
     float3* → shared[0,3N)
  2. cudaDeviceSynchronize()
  3. send("done\0")  ─────────────►
                                          4. recv("done")
                                          5. Read shared[0,3N) as (N,3) float32
                                          6. ML model inference on GPU
                                          7. Write forces → shared[3N,6N)
                                          8. Write energy → shared[7N]
                      ◄───────────────    9. send("done\0")
  10. recv("done")
  11. Kernel: accumulate forces
      shared[3N,6N) → GROMACS force buffer
  12. cudaMemcpyAsync energy → host
  13. cudaDeviceSynchronize()
```

On **virial steps** (energy/log output intervals), forces are on the CPU. The module automatically handles the extra CPU↔GPU round-trip:

```
  0a. copyForcesToGpu(cpu_f → gpu_f)        ← upload zero forces
  1–13. (same as above)
  14. copyForcesFromGpu(gpu_f → cpu_f)       ← download external forces
  15. waitForcesReadyOnHost()
```

> **Details →** [Full protocol spec, init sequence, sync semantics](details/protocol.md)  
> **Details →** [Force pipeline integration, dual-buffer architecture](details/force-pipeline.md)

---

## Initialisation Handshake

At startup, GROMACS sends an 80-byte packed structure over the TCP socket:

```c
#pragma pack(push, 1)
struct BaseData {
    cudaIpcMemHandle_t handle;       // 64 bytes
    uint64_t           numAtoms;     //  8 bytes
    int32_t            totalCharge;  //  4 bytes
    int32_t            multiplicity; //  4 bytes
};                                   // 80 bytes total
#pragma pack(pop)
```

Python unpacks it and opens the shared GPU memory:

```python
data = sock.recv(80)
info = GMXMoleculeInfoData.from_buffer_copy(data)
d_shared = cp.cuda.runtime.ipcOpenMemHandle(bytes(info.handle), ...)
```

> **Details →** [BaseData derivation, topology extraction](details/memory-layout.md#initialisation-handshake-data)

---

## Usage

### GROMACS Side

```bash
gmx mdrun -s production.tpr \
          -ntmpi 1 -ntomp 1 \
          -gpu_id 0 \
          -update gpu \
          -extforcegpu \
          -extport 5102 \
          -v
```

| Flag | Description |
|---|---|
| `-extforcegpu` | Enable external force GPU communication. |
| `-extport <int>` | TCP port (default: 5102). |
| `-update gpu` | **Required.** Coordinates and forces must be GPU-resident. |
| `-gpu_id <id>` | CUDA device ordinal. Must match the Python side. |

GROMACS blocks at startup until the Python client connects.

### Python Side

The Python client is in `MolFM/interface/gmx/`. Subclass `ExternalForceBaseWrapper` and implement `_calculate_forces()`.

> **Details →** [Python client architecture, data pipeline, wrapper implementations](details/python-client.md)

#### Quick Start

```bash
python -m interface.gmx.base_wrapper \
    --gmx-path /path/to/gmx \
    --work-dir /path/to/simulation/ \
    --tpr test.tpr \
    --port 5102 \
    --device-id 0
```

#### Writing a Custom Force Calculator

```python
from interface.gmx.base_wrapper import ExternalForceBaseWrapper

class MyForceWrapper(ExternalForceBaseWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = load_my_model(device=f"cuda:{self.device_id}")

    def _calculate_forces(self, positions_cupy_view):
        """
        Args:
            positions_cupy_view: CuPy (N,3) float32 on GPU — zero-copy view into shared buffer.
        Returns:
            forces:  torch.Tensor (N,3) float32, GPU — kJ/(mol·nm)
            energy:  torch.Tensor (1,)  float32, GPU — kJ/mol
        """
        from torch.utils.dlpack import from_dlpack
        positions = from_dlpack(positions_cupy_view.toDlpack())  # zero-copy
        forces, energy = self.model(positions, self.h_atom_types)
        return forces, energy
```

**Key points:**
- `positions_cupy_view` is a zero-copy CuPy view. Convert to PyTorch via DLPack without any memory copy.
- Return PyTorch tensors **on GPU**. The base class writes them back to shared memory via DLPack.
- All values in GROMACS units: nm, kJ/mol, kJ/(mol·nm).
- `self.h_atom_types` is a NumPy array of atomic numbers (host), available after `connect()`.

> **⚠ Pre-run verification:** Atom types are auto-checked against the geometry file via `check_atomic_numbers()`. However, **charge and multiplicity** are currently derived independently by each side (GROMACS from topology, Python from geometry file / hardcoded). Verify these match before each run. See [details](details/python-client.md#charge-and-multiplicity--important-caveat).

#### Available Wrappers

| Wrapper | File | Description |
|---|---|---|
| `ExternalForceTest` | `base_wrapper.py` | Constant zero-force test. |
| `HarmonicForceTest` | `harmonic_wrapper.py` | Harmonic potential with PBC minimum-image. |
| `MACEForceWrapper` | `mace_wrapper.py` | MACE ML force field (eV/Å → kJ/(mol·nm) conversion). |
| `E2FormerWrapper` | `e2former_wrapper.py` | E2Former neural network potential. |
| `ASEWrapper` | `ase_wrapper.py` | Generic ASE calculator interface. |

#### MACE Example

```bash
python -m interface.gmx.mace_wrapper \
    --gmx-path /path/to/gmx \
    --work-dir /path/to/simulation/ \
    --tpr test.tpr \
    --geom system.pdb \
    --port 5102 \
    --device-id 0
```

### Checkpoint Restart

```bash
python -m interface.gmx.mace_wrapper \
    --gmx-path /path/to/gmx \
    --work-dir /path/to/simulation/ \
    --tpr test.tpr \
    --geom system.pdb \
    --checkpoint state.cpt \
    --port 5102 \
    --device-id 0
```

Passes `-cpi state.cpt -append` to `gmx mdrun`.

### Preparing a Zeroed Topology

The external ML potential **replaces** (not supplements) the classical force field. Zero all internal force-field parameters so GROMACS internal forces are nil.

```bash
python gen_zero_top3.py -i processed.top -o zero_topol.top
gmx grompp -f md.mdp -c conf.gro -p zero_topol.top -o production.tpr
```

| Parameter | Action |
|---|---|
| Bonds | Force constant `k` → 0; equilibrium length preserved |
| Angles | Force constant `k` → 0; equilibrium angle preserved |
| Dihedrals / RB torsions | Completely removed |
| Charges | All → 0 |
| LJ (van der Waals) | All `ε` → 0 |
| SETTLE (rigid water) | **Preserved** — constraints still needed for integration |

> **Why not skip CPU force calculation?**  
> GROMACS's pipeline requires a valid force-computation pass every step (virial, energy output, etc.). Zeroing parameters keeps the code flow intact while ensuring all physical forces come from the external potential. CPU forces are zero, but the data path must remain functional for correct `.edr`, `.log`, `.trr` output.

---

## Energy Output

External energy is accumulated into `F_COM_PULL`:

```cpp
if (stepWork.computeEnergy)
    enerd->term[F_COM_PULL] += nnEnergy;
```

Extract from the `.edr` file:

```bash
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg
```

---

## File Inventory

> **Details →** [Complete file inventory (new files, modified C++/CUDA, Python client, topology tool)](details/file-inventory.md)

---

## Application Guides

Step-by-step tutorials for running MLFF simulations on specific systems, including MDP templates and post-processing recipes:

| System | Guide | Description |
|---|---|---|
| **Overview** | [application/overview.md](application/overview.md) | Universal 5-stage pipeline, post-processing (trjconv, RDF, energy), tips |
| Pure water box | [application/water-box/](application/water-box/) | 216 H₂O, simplest setup, O–O RDF validation |
| NaCl solution | [application/nacl-solution/](application/nacl-solution/) | 500 H₂O + 6 NaCl, ion handling, multi-pair RDF |
| Solvated protein | [application/protein/](application/protein/) | Full pipeline.sh workflow: pdb2gmx → solvate → EM → zero → MLFF |

Each system directory contains a README with exact commands, plus ready-to-use MDP files for energy minimisation, classical equilibration, and MLFF production.

---

## Documentation Index

| Document | Scope |
|---|---|
| **This file** | High-level overview, usage guide, quick reference |
| [Architecture & Design](details/architecture.md) | Design principles, two-layer communication, class hierarchy, Pimpl pattern |
| [Memory Layout](details/memory-layout.md) | Buffer geometry, CUDA kernel implementations, BaseData handshake struct |
| [Communication Protocol](details/protocol.md) | Init sequence, per-step protocol, synchronisation semantics, energy accumulation |
| [Force Pipeline Integration](details/force-pipeline.md) | Dual force-buffer architecture, branching logic, buffer clearing, virial handling, MTS |
| [Python Client](details/python-client.md) | Base wrapper lifecycle, zero-copy data pipeline, atom verification, charge/multiplicity caveat, all wrappers |
| [Constraints & Known Issues](details/constraints-and-issues.md) | Runtime constraints, known bugs, future work |
| [File Inventory](details/file-inventory.md) | New files, modified C++/CUDA files with line numbers, Python client files, topology tool |
| [Application Overview](application/overview.md) | Universal pipeline, post-processing recipes, tips & pitfalls |
| [↳ Water Box](application/water-box/) | 216 H₂O tutorial with MDP files |
| [↳ NaCl Solution](application/nacl-solution/) | Ionic solution tutorial with multi-pair RDF |
| [↳ Protein](application/protein/) | Solvated protein tutorial based on pipeline.sh |
