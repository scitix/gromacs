# Architecture and Design Principles

[← Back to Overview](../README.md)

---

## Overview

The External Force GPU Communication module extends GROMACS to support real-time coupling with an external process — typically a machine-learning (ML) force calculator implemented in Python — through zero-copy GPU memory sharing. The design objective is to enable a hybrid simulation workflow in which neural-network potentials evaluated externally replace classical forces, without incurring the latency of host-memory round-trips on the critical path of every integration step.

The module is implemented in two files:

- [`external_force_comm_gpu.h`](../../../src/gromacs/mdlib/external_force_comm_gpu.h) — public header
- [`external_force_comm_gpu.cpp`](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp) — CUDA implementation

and integrated into the simulation infrastructure through modifications to:

| File | Role |
|---|---|
| [`runner.cpp`](../../../src/gromacs/mdrun/runner.cpp#L2326-L2430) | Object construction and initialisation |
| [`sim_util.cpp`](../../../src/gromacs/mdlib/sim_util.cpp#L1610-L1615) | GPU buffer clear guard |
| [`sim_util.cpp`](../../../src/gromacs/mdlib/sim_util.cpp#L2587-L2670) | External force block in `do_force()` |
| [`md.cpp`](../../../src/gromacs/mdrun/md.cpp) | Debug annotations (commented out) |
| [`forcerec.h`](../../../src/gromacs/mdtypes/forcerec.h) | `externalForceComm` unique_ptr member |
| [`mdrunoptions.h`](../../../src/gromacs/mdtypes/mdrunoptions.h) | `externalForceEnabled`, `externalForcePort` fields |
| [`legacymdrunoptions.h`](../../../src/gromacs/mdrun/legacymdrunoptions.h) | `-extforcegpu`, `-extport` CLI flags |

All modifications are annotated with the tag **`hclu`** for traceability.

---

## Design Principles

### 1. Zero-Copy GPU Data Exchange

Atomic positions, forces, and auxiliary data (atom types, energy) reside in a single contiguous GPU allocation shared between GROMACS and the external process via the **CUDA Inter-Process Communication (IPC)** mechanism. Neither process performs explicit host-memory copies for data flowing through the shared buffer.

The allocation is performed once at init via `cudaMalloc`, and a `cudaIpcMemHandle_t` is transmitted to the external process so it can map the same physical GPU memory into its own address space with `cudaIpcOpenMemHandle`.

> Source: [`external_force_comm_gpu.cpp` L205-L215](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L205-L215) — `cudaMalloc` + `cudaIpcGetMemHandle`

### 2. Minimal Synchronisation Overhead

A lightweight **TCP socket** channel is used exclusively for step-level signalling (position-ready / force-ready). The socket carries no scientific data; all numerical payload traverses the GPU-shared buffer.

The signal is a null-terminated 5-byte string `"done\0"`, sent and received with standard POSIX `send()` / `recv()`.

> Source: [`external_force_comm_gpu.cpp` L405-L430](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L405-L430) — socket send/recv

### 3. Transparent Integration with the Dual Force-Buffer Architecture

GROMACS maintains two independent force buffers:

| Buffer | Storage | Source |
|---|---|---|
| **CPU buffer** | `forceWithShiftForces().force()` — host `ArrayRef<RVec>` | CPU-computed forces (listed interactions, free-energy, special forces) |
| **GPU buffer** | `stateGpu->getForces()` — device memory | GPU-computed forces (NBNXM, PME, bonded on GPU) |

On any step, exactly one is authoritative. The flag `stepWork.useGpuFBufferOps` selects which:

- **Normal steps** (`computeVirial = false`): GPU buffer authoritative → GPU fast path
- **Virial steps** (`computeVirial = true`): CPU buffer authoritative → CPU fallback path with GPU round-trip

The external-force module handles both paths without modifying existing force-reduction logic.

> Detail: [Force Pipeline Integration](force-pipeline.md)

### 4. Pimpl Encapsulation

The public class `ExternalForceCommGpu` delegates all state and CUDA-specific logic to a private `ExternalForceCommGpu::Impl` class, insulating the rest of the codebase from CUDA headers and socket internals.

> Source: [`external_force_comm_gpu.h` L46-L98](../../../src/gromacs/mdlib/external_force_comm_gpu.h#L46-L98) — public interface  
> Source: [`external_force_comm_gpu.cpp` L167-L560](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L167-L560) — `Impl` class

---

## Two-Layer Communication Architecture

The communication subsystem consists of two orthogonal layers:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Data Plane: CUDA IPC                         │
│                                                                     │
│  GROMACS (C++/CUDA)                    Python (CuPy/PyTorch)        │
│  ┌──────────────────┐                  ┌──────────────────┐         │
│  │  d_sharedData_   │ ◄── same GPU ──► │  d_shared        │         │
│  │  (cudaMalloc)    │     memory       │  (ipcOpenMemH.)  │         │
│  └──────────────────┘                  └──────────────────┘         │
│                                                                     │
│  Zero-copy: both processes read/write the same physical device      │
│  memory. No host involvement.                                       │
├─────────────────────────────────────────────────────────────────────┤
│                    Control Plane: TCP Socket                         │
│                                                                     │
│  GROMACS                               Python                       │
│  socket(AF_INET) → bind → listen       connect(addr, port)          │
│  accept() → clientSock_                                             │
│                                                                     │
│  Per step:                                                          │
│    send("done\0") ──────────────────►  recv("done")                 │
│    recv("done")   ◄──────────────────  send("done\0")              │
│                                                                     │
│  No scientific data. Control only.                                  │
│  SO_REUSEADDR for rapid dev restarts.                               │
└─────────────────────────────────────────────────────────────────────┘
```

**Layer 1 — CUDA IPC (data plane):**
GROMACS allocates a contiguous `float*` buffer via `cudaMalloc` and obtains a `cudaIpcMemHandle_t`. This 64-byte handle is sent to the Python process during the [initialisation handshake](protocol.md#initialisation-sequence). The Python process calls `cudaIpcOpenMemHandle` (via CuPy) to map the same physical GPU memory. Thereafter, both processes read/write using standard CUDA operations — no host memory involved.

**Layer 2 — TCP socket (control plane):**
A TCP server socket is bound to a configurable port (default 5102) on `INADDR_ANY`. GROMACS listens for exactly one client connection during init. Each step, two 5-byte `"done\0"` messages traverse the socket for synchronisation. The socket is configured with `SO_REUSEADDR`.

---

## Class Hierarchy

```
ExternalForceCommGpu                    (public, pimpl wrapper)
└── ExternalForceCommGpu::Impl          (private, holds all state)
        ├── ExternalForceCommConfig   config_
        ├── int                       numAtoms_
        ├── int                       serverFd_        (TCP server fd)
        ├── int                       clientSock_       (accepted client fd)
        ├── float*                    d_sharedData_     (GPU shared buffer)
        └── bool                      initialized_
```

> Source: [`external_force_comm_gpu.cpp` L167-L182](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L167-L182) — `Impl` members

### ExternalForceCommConfig

```cpp
struct ExternalForceCommConfig
{
    bool enabled  = false;   // whether external force mode is active
    int  port     = 5102;    // TCP port for control-plane socket
    int  deviceId = 0;       // CUDA device ordinal
};
```

> Source: [`external_force_comm_gpu.h` L26-L31](../../../src/gromacs/mdlib/external_force_comm_gpu.h#L26-L31)

### Public Interface

| Method | Purpose |
|---|---|
| `ExternalForceCommGpu(config)` | Constructor — creates `Impl` |
| `initialize(numAtoms, atomTypes, totalCharge, multiplicity, stream)` | One-time GPU alloc, IPC handle, socket setup, client handshake |
| `communicateGpu(d_x, d_f, numAtoms, stream, h_energy)` | Per-step: copy positions → signal → wait → accumulate forces → copy energy |

> Source: [`external_force_comm_gpu.h` L46-L98](../../../src/gromacs/mdlib/external_force_comm_gpu.h#L46-L98)

### Ownership

The `ExternalForceCommGpu` instance is owned by the force record as a `std::unique_ptr`:

```cpp
// In src/gromacs/mdtypes/forcerec.h
std::unique_ptr<gmx::ExternalForceCommGpu> externalForceComm;
```

Constructed in [`runner.cpp` L2370](../../../src/gromacs/mdrun/runner.cpp#L2370) and persists for the lifetime of the simulation. A null pointer indicates the feature is disabled — no overhead in standard simulations.

---

## Initialisation Code Path

The initialisation is performed in `Mdrunner::mdrunner()` and follows this sequence:

```
1. Guard checks ──► useGpuForUpdate && externalForceEnabled
2. Constraint validation ──► single GPU, single rank; gmx_fatal otherwise
3. Config ──► ExternalForceCommConfig{port, deviceId}
4. Construction ──► make_unique<ExternalForceCommGpu>(config)
5. Topology extraction ──► atomTypes, totalCharge, multiplicity from mtop
6. Device init ──► initialize() → cudaMalloc, IPC handle, socket, client accept, BaseData send
```

> Source: [`runner.cpp` L2326-L2430](../../../src/gromacs/mdrun/runner.cpp#L2326-L2430) — full init sequence

The topology extraction iterates over all molecule blocks in `mtop` to collect:
- **Atomic numbers** (`atom[a].atomnumber`) → `atomTypes` vector
- **Total charge** (sum of `round(atom[a].q)`) → `totalCharge`
- **Total electrons** (sum of atomic numbers minus total charge) → determines `multiplicity` (1 if even, 2 if odd)

---

[← Back to Overview](../README.md) · [Next: Memory Layout →](memory-layout.md)
