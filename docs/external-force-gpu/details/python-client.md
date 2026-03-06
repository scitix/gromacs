# Python Client Implementation

[← Back to Overview](../README.md) · [Protocol](protocol.md)

---

## Class Hierarchy

```
ExternalForceBaseWrapper  (ABC)                    ← base_wrapper.py
├── ExternalForceTest                              ← base_wrapper.py  (constant-force test)
├── HarmonicForceTest                              ← harmonic_wrapper.py  (PBC harmonic test)
├── E2FormerWrapper                                ← e2former_wrapper.py  (E2Former / MolFM)
├── MACEForceWrapper                               ← mace_wrapper.py  (standalone MACE, legacy)
└── ASECalculatorWrapper                           ← ase_wrapper.py  (generic ASE calculator)
    └── MACEForceWrapper                           ← ase_wrapper.py  (MACE via ASE, recommended)
```

The abstract base class `ExternalForceBaseWrapper` handles all GROMACS communication, CUDA IPC, and lifecycle management. Subclasses only need to implement `_calculate_forces()`.

All files are located in `MolFM/interface/gmx/`.

---

## Base Wrapper Lifecycle

### Constructor

```python
ExternalForceBaseWrapper(
    gmx_path,        # path to gmx executable
    work_dir,        # GROMACS working directory
    tpr_file,        # .tpr file path
    log_file,        # output log name
    logger,          # Python logging.Logger
    port=5102,       # TCP port
    device_id=0,     # CUDA device
    distributed=False,  # NCCL multi-GPU (experimental)
    checkpoint=None  # .cpt file for restart
)
```

On construction (rank 0 only):

1. Set CUDA device via `cp.cuda.Device(device_id).use()`
2. Start GROMACS as a non-blocking subprocess via `subprocess.Popen`
3. GROMACS is invoked with: `gmx mdrun -s {tpr} -ntmpi 1 -ntomp 1 -gpu_id {id} -update gpu -extforcegpu -extport {port} -v`
4. If `checkpoint` is set, appends `-cpi {checkpoint} -append`
5. Wait ~5 seconds for GROMACS to initialise

### connect()

Called at the start of `run()` (rank 0 only):

```
1. TCP socket connect to localhost:{port}  (retry up to 5 times, 2s interval)
2. Receive 80-byte BaseData from GROMACS
3. Extract: IPC handle, numAtoms, totalCharge, multiplicity
4. cudaIpcOpenMemHandle → d_shared  (device pointer)
5. Create CuPy array views over shared buffer:
   - d_positions  = shared[0, 3N)     → shape (N, 3), float32
   - d_forces     = shared[3N, 6N)    → shape (N, 3), float32
   - d_atom_types = shared[6N, 7N)    → shape (N,),   int32  (view)
   - d_energy     = shared[7N, 7N+1)  → shape (1,),   float32
6. Copy atom types to host: h_atom_types = cp.asnumpy(d_atom_types)
```

### run() — Main Simulation Loop

```python
def run(self):
    connect()                         # socket + IPC setup
    check_atomic_numbers()            # validate atom types (see below)

    while True:
        signal = client.recv(16)      # wait for "done\0" from GROMACS
        if signal != "done":
            break                     # GROMACS finished or error

        if step == 0:
            skip force calculation    # first step: positions not yet valid
        else:
            forces, energy = _calculate_forces(d_positions)
            _write_forces_and_energy(forces, energy)

        client.sendall(b"done")       # signal GROMACS: forces ready
        step += 1

    # Cleanup: IPC close, socket close, terminate GROMACS
```

**Step 0 skip:** The first step's positions may not yet be meaningful (pre-integration), so force calculation is skipped. Zero forces remain in the shared buffer from initialisation.

### _write_forces_and_energy()

Writes PyTorch tensors back to shared GPU memory via DLPack (zero-copy):

```python
def _write_forces_and_energy(self, forces_tensor, energy_tensor):
    forces_cupy = cp.from_dlpack(to_dlpack(forces_tensor))
    energy_cupy = cp.from_dlpack(to_dlpack(energy_tensor))
    self.d_forces[:] = forces_cupy      # write to shared[3N, 6N)
    self.d_energy[:] = energy_cupy      # write to shared[7N, 7N+1)
    torch.cuda.current_stream().synchronize()
    cp.cuda.Stream.null.synchronize()
```

---

## Zero-Copy Data Pipeline

The entire data path avoids host-memory copies:

```
GROMACS GPU buffers
      │
      ▼  (CUDA kernel: float3 → flat float)
Shared GPU memory  [d_sharedData_]
      │
      ▼  (cudaIpcOpenMemHandle — same physical memory)
CuPy array view  [d_positions, d_forces, d_energy]
      │
      ▼  (DLPack — zero-copy pointer exchange)
PyTorch tensor
      │
      ▼  (ML model inference)
PyTorch output tensors  [forces, energy]
      │
      ▼  (DLPack — zero-copy pointer exchange)
CuPy array  →  write to shared views  →  visible to GROMACS kernels
```

The only host-memory copy is `h_atom_types = cp.asnumpy(d_atom_types)` — a one-time copy at init for convenience (used by some wrappers to construct ASE `Atoms` objects).

---

## Atom Number Verification

### The Problem

Atomic numbers (element identities) are provided by **two independent sources**:

| Source | Origin | When |
|---|---|---|
| **GROMACS** | Topology file (`.top` → `.tpr`): `atom[a].atomnumber` | Sent via shared memory `[6N, 7N)` at init |
| **Python / ASE** | Geometry file (`.pdb`, `.xyz`, `.gro`): `Atoms.get_atomic_numbers()` | Read from `--geom` file at wrapper init |

These two sources can disagree if:
- The topology and geometry files describe different systems
- Atom ordering differs between `.top` and `.pdb`/`.xyz`
- The topology has incorrect element assignments (e.g., from force-field type names that don't map cleanly to elements)
- The geometry file uses different atom ordering or contains extra/fewer atoms

### check_atomic_numbers()

Called after `connect()` and before the simulation loop. Implemented in `ASECalculatorWrapper`, `MACEForceWrapper`, and `E2FormerWrapper`:

```python
def check_atomic_numbers(self):
    gmx_atomic_numbers = self.h_atom_types.astype(int)       # from shared memory
    ase_atomic_numbers = self.atomic_numbers.cpu().numpy().astype(int)  # from geometry

    if not np.array_equal(gmx_atomic_numbers, ase_atomic_numbers):
        not_match = np.where(gmx_atomic_numbers != ase_atomic_numbers)[0]
        raise ValueError(
            f"Atomic numbers mismatch at indices {not_match}: "
            f"GROMACS {gmx_atomic_numbers[not_match]}, "
            f"ASE {ase_atomic_numbers[not_match]}"
        )
    else:
        self.logger.info("Atomic numbers from GROMACS and ASE match correctly.")
```

> **Note:** The base class `ExternalForceBaseWrapper.check_atomic_numbers()` is a no-op (`...`). Only subclasses that load a geometry file can perform this validation.

### When This Fails

Common failure modes:
- **Wrong `.pdb` file:** Using a geometry file from a different system than the `.tpr`
- **Atom reordering:** `gmx grompp` may reorder atoms relative to the input `.pdb`; ensure the geometry file matches the processed topology order
- **Dummy atoms / virtual sites:** The topology may include virtual sites that are absent from the geometry file
- **Element misassignment:** Some force fields encode atom types that don't correspond to correct atomic numbers

**Recommendation:** Always verify that `gmx dump -s production.tpr | grep atomnumber` matches the atomic numbers in your geometry file before starting a simulation.

---

## Charge and Multiplicity — Important Caveat

### What GROMACS Sends

GROMACS derives `totalCharge` and `multiplicity` from the molecular topology and sends them in the 80-byte `BaseData` handshake:

```
totalCharge  = Σ round(atom[a].q)     over all atoms
multiplicity = 1 if total_electrons is even, 2 if odd
```

These values are logged by `connect()` but **not used by any wrapper for force calculation**.

### What the Python Wrappers Actually Use

Each wrapper independently determines charge and multiplicity from the **geometry file** or hardcoded defaults:

| Wrapper | Charge source | Multiplicity source |
|---|---|---|
| `E2FormerWrapper` | `sum(initial_atoms.get_initial_charges())` from ASE | **Hardcoded to 1** |
| `ASECalculatorWrapper` | Not explicitly set (ASE calculator default) | Not explicitly set |
| `MACEForceWrapper` (legacy) | Not explicitly set (ASE calculator default) | Not explicitly set |
| `MACEForceWrapper` (ase) | Not explicitly set (ASE calculator default) | Not explicitly set |

### The Risk

Since GROMACS and Python derive charge/multiplicity independently, they may disagree:

- **Charge:** GROMACS computes from topology partial charges (`atom[a].q`). With a zeroed topology, all charges are 0, so `totalCharge = 0`. The geometry file's `get_initial_charges()` may return non-zero values from the original PDB (e.g., charged residues).
- **Multiplicity:** GROMACS derives from electron count parity. E2Former hardcodes multiplicity = 1, which is correct for most closed-shell systems but wrong for radicals or transition metals.

### Pre-Run Verification Checklist

Before starting a simulation, verify:

```
1. ✓ Atom count matches:    len(Atoms) == numAtoms from BaseData
2. ✓ Atom types match:      check_atomic_numbers() passes
3. ⚠ Charge is consistent:  compare BaseData.totalCharge vs ASE charge
4. ⚠ Multiplicity is correct: check if your system is truly singlet (mult=1)
```

Items 1–2 are validated automatically. Items 3–4 **require manual verification** before each run. For charged systems or open-shell species, ensure the values used by your ML model match the physical system.

> **Recommendation:** After `connect()`, log and compare:
> ```python
> self.logger.info(f"GROMACS totalCharge={base_data.totalCharge}, "
>                  f"multiplicity={base_data.multiplicity}")
> self.logger.info(f"Python  charge={my_charge}, multiplicity={my_mult}")
> ```
> A future improvement would be to add an automatic consistency check, similar to `check_atomic_numbers()`.

---

## Wrapper Implementations

### ExternalForceTest

**File:** `base_wrapper.py`  
**Purpose:** Minimal test — returns constant zero forces and a trivial energy.

```python
forces = torch.zeros(N, 3)
energy = torch.tensor([2.0 + positions.sum()])
```

Useful for verifying the communication pipeline without any ML model.

### HarmonicForceTest

**File:** `harmonic_wrapper.py`  
**Purpose:** Atom-wise harmonic potential with PBC minimum-image convention.

$$E = \frac{1}{2} K \sum_i |\Delta\mathbf{r}_i|^2, \quad F_i = -K \, \Delta\mathbf{r}_i$$

where $\Delta\mathbf{r}_i = \mathbf{r}_i - \mathbf{r}_{0,i} - L \cdot \text{round}\!\left(\frac{\mathbf{r}_i - \mathbf{r}_{0,i}}{L}\right)$

- Reference positions `r0` loaded from a geometry file at init
- K = 150 kJ/(mol·nm²) (configurable)
- Box size assumed cubic (hardcoded)

### ASECalculatorWrapper

**File:** `ase_wrapper.py`  
**Purpose:** Generic wrapper accepting any ASE `Calculator` instance.

Data flow per step:

```
CuPy positions (nm, GPU)
    → cp.asnumpy()              ← host copy (unavoidable for ASE)
    → × 10.0                    ← nm → Å
    → atoms.set_positions()
    → atoms.get_potential_energy()  → × 96.4853      → energy (kJ/mol)
    → atoms.get_forces()           → × 964.853       → forces (kJ/(mol·nm))
    → torch.tensor(..., device=cuda)
```

> **Note:** This wrapper involves a GPU→CPU→GPU round-trip because ASE calculators generally operate on NumPy arrays. The zero-copy DLPack pipeline is not fully utilised. For purely GPU-native models, use `E2FormerWrapper` or write a custom wrapper that keeps everything on GPU.

### MACEForceWrapper (via ASECalculatorWrapper)

**File:** `ase_wrapper.py`  
**Purpose:** Convenience wrapper that auto-initialises a MACE calculator.

```python
wrapper = MACEForceWrapper(
    geom="system.pdb",
    model="medium",        # MACE model size: small / medium / large
    mace_type="mp",        # mp / off / omol
    ...
)
```

Supports three MACE variants:
- `mp` — MACE-MP (Materials Project pretrained)
- `off` — MACE-OFF (organic force field)
- `omol` — MACE-oMol (organic molecules)

Includes `check_atomic_numbers()` validation.

### MACEForceWrapper (legacy, standalone)

**File:** `mace_wrapper.py`  
**Purpose:** Older standalone MACE wrapper (does not inherit from `ASECalculatorWrapper`).

Similar to the ASE version but directly instantiates `mace_off(model="medium")`. Does **not** include `check_atomic_numbers()`. Prefer the `ase_wrapper.py` version for new work.

### E2FormerWrapper

**File:** `e2former_wrapper.py`  
**Purpose:** Connects GROMACS to E2Former/MolFM via `ModelInterface`.

Key differences from ASE-based wrappers:
- Uses MolFM's `ModelInterface` and `dict_to_model_input` for batch construction
- Pre-computes a model input dict at init; only updates positions each step
- Keeps positions on GPU (DLPack zero-copy) — converts nm→Å in PyTorch, no host copy
- Wraps positions into the simulation box (orthorhombic only) before inference
- Charge from `initial_atoms.get_initial_charges()`, multiplicity hardcoded to 1
- Includes `check_atomic_numbers()` validation

```python
# Per step (GPU-resident):
pos_ang = from_dlpack(positions_cupy.toDlpack()) * 10.0   # nm → Å, on GPU
# wrap into box (orthorhombic)
for i in range(3):
    pos_ang[:, i] -= cell_length[i] * torch.floor(pos_ang[:, i] / cell_length[i])
model_input['pos'] = pos_ang.view(1, -1, 3)
outputs = self.wrapper.predict(model_input)
```

---

## Unit Conversion Reference

All ML models typically work in eV/Å; GROMACS uses kJ/mol/nm.

| Quantity | From | To | Factor |
|---|---|---|---|
| Position | nm | Å | × 10 |
| Position | Å | nm | × 0.1 |
| Energy | eV | kJ/mol | × 96.4853 |
| Force | eV/Å | kJ/(mol·nm) | × 964.853 |

Constants defined in each wrapper:
```python
EV_TO_KJ_MOL = 96.485307487
EV_PER_A_TO_KJ_MOL_PER_NM = 964.85307487  # = EV_TO_KJ_MOL × 10
```

---

## Distributed Mode (Experimental)

`ExternalForceBaseWrapper` supports multi-GPU inference via `torch.distributed` / NCCL:

```python
wrapper = MyForceWrapper(..., distributed=True)
```

When `distributed=True`:
- Rank 0 handles all GROMACS communication (socket, IPC)
- `num_atoms` is broadcast to all ranks via `dist.broadcast`
- Termination signals are broadcast via `dist.broadcast`
- Non-rank-0 processes create empty position arrays for the model

This is experimental and intended for large models that require model parallelism. The GROMACS side remains single-rank.

---

## CLI Arguments

All wrappers share a common CLI interface defined in `utils.py`:

```
--gmx-path     Path to gmx executable            (default: gmx)
--work-dir     GROMACS working directory           (default: ./)
--tpr          Input .tpr file name                (default: test.tpr)
--log          Log file name                       (default: gmxlog.txt)
--port         TCP port                            (default: 5102)
--device-id    CUDA device ID                      (default: 0)
--geom         Path to initial geometry file       (required for ASE wrappers)
--checkpoint   Checkpoint .cpt file for restart    (optional)
```

---

[← Back to Overview](../README.md) · [Previous: Force Pipeline](force-pipeline.md) · [Next: Constraints & Issues →](constraints-and-issues.md)
