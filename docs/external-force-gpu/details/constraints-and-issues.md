# Constraints, Known Issues, and Future Work

[← Back to Overview](../README.md) · [Force Pipeline](force-pipeline.md)

---

## Runtime Constraints

The following constraints are enforced at runtime via `gmx_fatal` guards in `Mdrunner::mdrunner()`:

> Source: [`runner.cpp` L2326-L2355](../../../src/gromacs/mdrun/runner.cpp#L2326-L2355) — guard checks

### 1. Single GPU Only

The module requires exactly one CUDA device. Multi-GPU configurations (e.g., `-gpu_id 01`) are rejected because the CUDA IPC handle is associated with a single device context, and the shared buffer allocation does not account for domain decomposition across devices.

```cpp
if (numGpusRequested > 1)
    gmx_fatal(FARGS, "External force GPU communication requires exactly 1 GPU, ...");
```

### 2. Single MPI Rank Only

Domain decomposition is not supported. The module assumes all *N* atoms are local to a single rank, and the shared buffer is sized accordingly. The guard `cr->nnodes > 1` triggers a fatal error.

```cpp
if (numRanks > 1)
    gmx_fatal(FARGS, "External force GPU communication is only supported with a single rank ...");
```

### 3. GPU Update Required

The initialisation guard checks `useGpuForUpdate`. The module relies on `StatePropagatorDataGpu` for coordinate and force device buffers, and on the GPU update stream for kernel launches.

### 4. Blocking Synchronisation

The per-step protocol is fully synchronous. GROMACS blocks on `recv()` until the external process completes its force computation. No overlap between external force calculation and GROMACS internal work is exploited.

### 5. Main Rank Only

The `MAIN(cr)` guard restricts initialisation and execution to the main (rank 0) process, consistent with the single-rank constraint.

### 6. No Pressure Coupling

Because the topology is zeroed (all bonded and non-bonded parameters set to zero), pressure coupling (barostat) is not meaningful and should be disabled in the MDP file (`pcoupl = no`).

> **Note:** Virial-computation steps still occur periodically — triggered by energy output (`nstenergy`), energy calculation (`nstcalcenergy`), and log output (`nstlog`) — even without pressure coupling. On these steps the CPU fallback path is used. See [Force Pipeline Integration](force-pipeline.md).
>
> Source: [`md.cpp` L1119-L1138](../../../src/gromacs/mdrun/md.cpp#L1119-L1138)

### 7. Single Precision Only

The `communicateGpu()` method copies external energy from device to host using `cudaMemcpyAsync(..., sizeof(float))`, but the host pointer is declared as `real*`. In a double-precision build (`real = double`), only 4 of 8 bytes would be written, producing an incorrect energy value.

**Compile GROMACS in single precision (the default).**

> Source: [`external_force_comm_gpu.cpp` L478-L479](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L478-L479)

---

## Known Issues

### DeviceBuffer Redeclaration in Header

The header `external_force_comm_gpu.h` contains:

```cpp
template<typename T>
using DeviceBuffer = T*;
```

This type alias may shadow the canonical `DeviceBuffer` definition in `gromacs/gpu_utils/devicebuffer.h`, which is also included in the same header. In practice, the two definitions are equivalent for CUDA builds (where `DeviceBuffer<T>` is indeed `T*`), but this redundancy should be removed to avoid potential conflicts with non-CUDA backends (OpenCL, SYCL) where `DeviceBuffer` has a different underlying type.

> Source: [`external_force_comm_gpu.h` L17-L18](../../../src/gromacs/mdlib/external_force_comm_gpu.h#L17-L18)

### Potential Force Overwrite on PME-PP Communication Path

In `md.cpp`, the call `stateGpu->copyForcesToGpu(f.view().force(), ...)` executes when `useGpuPme && useCpuPmePpCommunication` or `!useGpuFBufferOps`. If the former condition were true while external forces had been accumulated in the GPU buffer, the `copyForcesToGpu` call would overwrite the GPU buffer with CPU-only forces, discarding the external contribution.

**Under the current single-rank constraint, `useCpuPmePpCommunication` is always false** (PP-PME communication is intra-rank), so this path is unreachable. If the module is extended to multi-rank configurations, this interaction must be addressed.

### Energy Storage Slot Reuse

The external energy is accumulated into `enerd->term[F_COM_PULL]`, nominally reserved for COM-pull restraint energies. If a simulation uses both external forces and COM pulling, energies will be conflated. A dedicated energy term should be introduced.

### No Error Recovery on Socket Failure

If the TCP connection is lost mid-simulation (e.g., the Python process crashes), the `send()` or `recv()` call fails and `gmx_fatal` terminates GROMACS. No checkpoint-restart logic is implemented for the external force subsystem.

### Redundant Device-Wide Synchronisation

The `communicateGpu()` implementation calls both `cudaStreamSynchronize(stream)` and `cudaDeviceSynchronize()` at two points per step (after position copy and after force accumulation). Since all GPU work is enqueued on a single stream, `cudaStreamSynchronize` alone would suffice. `cudaDeviceSynchronize()` is a heavier full-device barrier and introduces unnecessary overhead.

> Source: [`external_force_comm_gpu.cpp` L399-L401](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L399-L401) — after position copy  
> Source: [`external_force_comm_gpu.cpp` L483-L484](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L483-L484) — after force accumulation

---

## Future Work

### 1. Asynchronous Communication

The synchronous `recv()` block could be replaced with an asynchronous polling mechanism or CUDA event-based signalling, allowing GROMACS to overlap external force computation with its own bonded-force or PME calculations on subsequent steps.

### 2. Multi-GPU / Multi-Rank Support

Extending the module to domain-decomposed simulations would require per-rank shared buffers, atom-index remapping, and coordination of multiple IPC handles.

### 3. SYCL / OpenCL Backend

The current implementation is CUDA-specific. Porting to SYCL would require replacing `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` with equivalent Level Zero or platform-specific IPC mechanisms.

### 4. Dedicated Energy Term

Introducing a new `F_EXTERNAL_NN` energy term in the GROMACS energy infrastructure would cleanly separate the external-force energy from other contributions and avoid conflicts with `F_COM_PULL`.

### 5. Graceful Shutdown Protocol

Implementing a shutdown handshake (e.g., sending a termination message over the socket) would allow the Python process to clean up resources and release the IPC memory mapping in an orderly fashion.

### 6. Non-Blocking Socket with Timeout

Adding a configurable timeout to the `recv()` call would prevent indefinite hangs if the external process becomes unresponsive, allowing GROMACS to report a meaningful error before terminating.

### 7. Double-Precision Support

Replace `sizeof(float)` with `sizeof(real)` in the energy `cudaMemcpyAsync` call, and ensure the shared buffer uses `real` storage width throughout, to support double-precision builds.

### 8. Remove Redundant Synchronisation

Replace the `cudaDeviceSynchronize()` + `cudaStreamSynchronize()` pairs with a single `cudaStreamSynchronize()` per sync point, reducing per-step overhead.

---

---

[← Back to Overview](../README.md) · [Previous: Force Pipeline](force-pipeline.md) · [Next: File Inventory →](file-inventory.md)
