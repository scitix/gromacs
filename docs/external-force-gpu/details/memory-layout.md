# Shared GPU Memory Layout

[← Back to Overview](../README.md) · [Architecture](architecture.md)

---

## Buffer Geometry

The module allocates a single contiguous `float*` buffer on the GPU device. The buffer is partitioned into four contiguous regions, addressed by flat float-offset arithmetic relative to the base pointer `d_sharedData_`. Let *N* = number of atoms (`mtop.natoms`).

| Offset (floats) | Size (floats) | Content | Writer |
|---|---|---|---|
| [0, 3N) | 3N | Cartesian positions (x, y, z) per atom | GROMACS (kernel, every step) |
| [3N, 6N) | 3N | External forces (fx, fy, fz) per atom | Python (every step) |
| [6N, 7N) | N | Atomic numbers (int32 reinterpreted as float) | GROMACS (once, at init) |
| [7N, 7N+1) | 1 | Scalar potential energy E_ext | Python (every step) |

Total allocation:

$$S = (7N + 1) \times \texttt{sizeof(float)} \;\text{bytes}$$

For a system of 10 000 atoms: *S* ≈ 273 KB.

> Source: [`external_force_comm_gpu.cpp` L205-L210](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L205-L210) — `cudaMalloc` with `7 * numAtoms_ * sizeof(float) + sizeof(float)`

```
d_sharedData_
│
├───────────────────────────────────────────────────────────────────┐
│  [0, 3N)           │  [3N, 6N)          │  [6N, 7N)  │ [7N,7N+1)│
│  Positions (float) │  Forces (float)    │  AtomTypes  │  Energy  │
│  Written: GROMACS  │  Written: Python   │  Init only  │  Python  │
│  Read: Python      │  Read: GROMACS     │  Read: Py   │  Read:GMX│
└───────────────────────────────────────────────────────────────────┘
```

---

## Data Types and Packing

### Positions

Stored as flat `float` triples. GROMACS internally represents positions as `float3` (equivalently `RVec`), so the CUDA kernel `copyPositionsToSharedKernel` performs an element-wise unpack:

```cuda
__global__ void copyPositionsToSharedKernel(
    float*        __restrict__ shared_data,      // → shared[0, 3N)
    const float3* __restrict__ gmx_positions,    // GROMACS GPU positions
    const int                  numAtoms)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAtoms)
    {
        shared_data[3 * idx + 0] = gmx_positions[idx].x;
        shared_data[3 * idx + 1] = gmx_positions[idx].y;
        shared_data[3 * idx + 2] = gmx_positions[idx].z;
    }
}
```

> Source: [`external_force_comm_gpu.cpp` L121-L135](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L121-L135)

**Note the parameter order:** `shared_data` (output) is the first parameter, `gmx_positions` (input) is the second.

### Forces

Read from the shared buffer and **accumulated** (not overwritten) into the GROMACS GPU force buffer by `addForcesFromSharedKernel`:

```cuda
__global__ void addForcesFromSharedKernel(
    float3*       __restrict__ gmx_forces,       // GROMACS forces (in/out)
    const float*  __restrict__ shared_forces,    // ← shared[3N, 6N)
    const int                  numAtoms)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAtoms)
    {
        float fx = shared_forces[3 * idx + 0];
        float fy = shared_forces[3 * idx + 1];
        float fz = shared_forces[3 * idx + 2];
        gmx_forces[idx].x += fx;
        gmx_forces[idx].y += fy;
        gmx_forces[idx].z += fz;
    }
}
```

> Source: [`external_force_comm_gpu.cpp` L142-L162](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L142-L162)

The **additive semantics** (`+=`) are essential: the external forces are accumulated on top of whatever internal GROMACS forces already reside in the force buffer. In the intended usage scenario (zeroed topology), the internal forces are all zero, so the result contains only external forces. The additive design is preserved for future extensibility where the external potential might supplement rather than replace classical forces.

The kernel reads into local variables (`fx`, `fy`, `fz`) before accumulating — standard CUDA practice for coalesced memory access patterns.

### Atom Types

Stored as `int32_t` values cast to `float` storage width. This avoids a mixed-type buffer while preserving integer atomic-number values exactly within the `float` mantissa (exact for all integers |n| ≤ 2²⁴). Written once during initialisation via `cudaMemcpy` and read-only thereafter.

> Source: [`external_force_comm_gpu.cpp` L218-L236](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L218-L236) — atom type copy

### Energy

A single `float` at offset 7N. Copied from device to host via `cudaMemcpyAsync` after force accumulation and added to `enerd->term[F_COM_PULL]` when energy output is requested.

> Source: [`external_force_comm_gpu.cpp` L478-L479](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L478-L479) — `cudaMemcpyAsync` for energy

**⚠ Precision constraint:** The copy uses `sizeof(float)` but the host pointer is declared `real*`. In a double-precision build (`real = double`), only 4 of 8 bytes are written → incorrect energy. **Single-precision only.** See [Constraints](constraints-and-issues.md#7-single-precision-only).

---

## Initialisation Handshake Data

Before the per-step loop begins, GROMACS sends a `BaseData` structure to the Python client over the TCP socket:

```cpp
#pragma pack(push, 1)
struct BaseData
{
    cudaIpcMemHandle_t handle;       // 64 bytes — CUDA IPC handle
    uint64_t           numAtoms;     //  8 bytes
    int32_t            totalCharge;  //  4 bytes
    int32_t            multiplicity; //  4 bytes
};                                   // 80 bytes total
#pragma pack(pop)
```

> Source: [`external_force_comm_gpu.cpp` L105-L112](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L105-L112)

The `#pragma pack(push, 1)` directive ensures no padding is inserted, yielding a deterministic wire format of exactly **80 bytes**. The GROMACS side uses the GCC `__attribute__((packed))` syntax (equivalent effect).

### Field Derivation

| Field | Source | Computed in |
|---|---|---|
| `handle` | `cudaIpcGetMemHandle(&ipcHandle, d_sharedData_)` | `Impl::initialize()` |
| `numAtoms` | `mtop.natoms` | [`runner.cpp` L2414](../../../src/gromacs/mdrun/runner.cpp#L2414) |
| `totalCharge` | Σ round(atom[a].q) over all atoms | [`runner.cpp` L2388](../../../src/gromacs/mdrun/runner.cpp#L2388) |
| `multiplicity` | 1 if (Σ atomnumber − totalCharge) is even, else 2 | [`runner.cpp` L2399-L2413](../../../src/gromacs/mdrun/runner.cpp#L2399-L2413) |

### Python Receiver

```python
import ctypes
import cupy as cp

class GMXMoleculeInfoData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("handle",       ctypes.c_ubyte * 64),
        ("numAtoms",     ctypes.c_uint64),
        ("totalCharge",  ctypes.c_int32),
        ("multiplicity", ctypes.c_int32),
    ]

data = sock.recv(80)
info = GMXMoleculeInfoData.from_buffer_copy(data)

# Open shared GPU memory — zero-copy access
d_shared = cp.cuda.runtime.ipcOpenMemHandle(
    bytes(info.handle),
    cp.cuda.runtime.cudaIpcMemLazyEnablePeerAccess
)
```

After this, the Python process creates CuPy array views over the shared buffer:
- `positions_view = cp.ndarray((N, 3), dtype=cp.float32, memptr=...)` — shared[0, 3N)
- `forces_view = cp.ndarray((N, 3), dtype=cp.float32, memptr=...)` — shared[3N, 6N)
- `energy_view = cp.ndarray((1,), dtype=cp.float32, memptr=...)` — shared[7N, 7N+1)

These views are zero-copy: writes by Python are immediately visible to GROMACS kernels (after stream synchronisation).

---

[← Back to Overview](../README.md) · [Previous: Architecture](architecture.md) · [Next: Protocol →](protocol.md)
