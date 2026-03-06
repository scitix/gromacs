# Communication Protocol

[← Back to Overview](../README.md) · [Memory Layout](memory-layout.md)

---

## Initialisation Sequence

The initialisation is performed once in `Mdrunner::mdrunner()` after the GPU state propagator has been constructed and before the MD integration loop begins.

```
GROMACS (main rank)                           Python process
──────────────────                            ──────────────
1.  cudaMalloc(d_sharedData_, S)
2.  cudaMemcpy atom types → [6N, 7N)
3.  cudaMemset forces  [3N, 6N) → 0
4.  cudaMemset energy   [7N, 7N+1) → 0
5.  cudaIpcGetMemHandle → ipcHandle
6.  socket(AF_INET, SOCK_STREAM) → serverFd_
7.  bind(serverFd_, port)
8.  listen(serverFd_, 1)
                                              a. connect(addr, port)
9.  accept() → clientSock_
10. send(BaseData{ipcHandle, N,
         totalCharge, multiplicity})
                                              b. recv(BaseData, 80 bytes)
                                              c. cudaIpcOpenMemHandle(handle)
                                                 → d_shared (device ptr)
```

After step 10, both processes hold valid device pointers to the same physical GPU memory. The simulation enters the MD integration loop.

> Source: [`external_force_comm_gpu.cpp` L185-L345](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L185-L345) — `Impl::initialize()`  
> Source: [`runner.cpp` L2326-L2430](../../../src/gromacs/mdrun/runner.cpp#L2326-L2430) — caller in `Mdrunner::mdrunner()`

---

## Per-Step Communication Sequence

At every MD step where forces are computed (`stepWork.computeForces` is true and `fr->externalForceComm` is non-null), the following synchronous protocol is executed. The sequence differs depending on whether forces reside on the GPU or CPU at the point of invocation (see [Force Pipeline Integration](force-pipeline.md) for the branching logic).

### GPU Fast Path (`!forcesOnCpu`)

This is the normal-step path where the GPU buffer is authoritative.

```
GROMACS                                       Python
───────                                       ──────
 1. Launch copyPositionsToSharedKernel
    (d_x → shared[0, 3N), stream)
 2. cudaStreamSynchronize(stream)
    cudaDeviceSynchronize()           ← [see Known Issue below]
 3. send("done\0") ──────────────────►
                                               4. Read shared[0, 3N) positions
                                               5. ML model inference on GPU
                                               6. Write forces → shared[3N, 6N)
                                               7. Write energy → shared[7N]
                    ◄──────────────────        8. send("done\0")
 9. recv("done")
10. Launch addForcesFromSharedKernel
    (shared[3N, 6N) → d_f, stream)
11. cudaMemcpyAsync(h_energy ←
    shared[7N], sizeof(float), D2H)
12. cudaStreamSynchronize(stream)
    cudaDeviceSynchronize()           ← [see Known Issue below]
```

> Source: [`external_force_comm_gpu.cpp` L349-L500](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L349-L500) — `Impl::communicateGpu()`

The kernel launches use 256 threads per block:

```cpp
const int threadsPerBlock = 256;
const int blocksPerGrid = (numAtoms + threadsPerBlock - 1) / threadsPerBlock;

copyPositionsToSharedKernel<<<blocksPerGrid, threadsPerBlock, 0, deviceStream.stream()>>>(
    d_sharedData_,                                    // output: shared buffer
    reinterpret_cast<const float3*>(d_x),             // input: GROMACS positions
    numAtoms);
```

> Source: [`external_force_comm_gpu.cpp` L385-L395](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L385-L395)

### CPU Fallback Path (`forcesOnCpu`)

On virial steps, the CPU buffer is authoritative. The module must round-trip through the GPU:

```
GROMACS                                       Python
───────                                       ──────
 0a. copyForcesToGpu(cpu_f → gpu_f)           ← upload (zero) CPU forces
 1–12. (identical to GPU fast path)
 13. copyForcesFromGpu(gpu_f → cpu_f)         ← download external forces
 14. waitForcesReadyOnHost()
```

The additional host↔device copies (steps 0a and 13–14) are required because the authoritative force buffer resides in host memory during virial-computation steps.

> Source: [`sim_util.cpp` L2635-L2665](../../../src/gromacs/mdlib/sim_util.cpp#L2635-L2665) — CPU fallback path

> **Note on virial steps:** Virial computation is **not** triggered only by pressure coupling. Even with `pcoupl = no`, virial steps occur at energy output intervals (`nstenergy`), energy calculation intervals (`nstcalcenergy`), and log output intervals (`nstlog`). On these steps, `computeVirial = true`, `useGpuFBufferOps = false`, and the CPU fallback path is taken. With the zeroed topology, the CPU forces uploaded in step 0a are all zero, so the GPU buffer after step 11 contains only the external forces.
>
> Source: [`md.cpp` L1119-L1138](../../../src/gromacs/mdrun/md.cpp#L1119-L1138) — `bCalcVir` logic

---

## Synchronisation Semantics

The protocol is **fully synchronous**: each MD step blocks until the external process has completed its force calculation and signalled readiness. This design simplifies correctness guarantees at the cost of potential idle time on the GPU.

The blocking points are:

| Point | Operation | Purpose |
|---|---|---|
| **After position copy** | `cudaStreamSynchronize` + `cudaDeviceSynchronize` | Ensure shared buffer is fully written before socket signal |
| **Socket recv** | `recv()` on TCP socket | Block until Python signals forces are ready |
| **After force accumulation** | `cudaStreamSynchronize` + `cudaDeviceSynchronize` | Ensure all GPU work complete before next pipeline phase |

### Known Issue: Redundant Device-Wide Synchronisation

The implementation calls both `cudaStreamSynchronize(stream)` and `cudaDeviceSynchronize()` at two points per step. Since all GPU work is enqueued on a single stream, `cudaStreamSynchronize` alone would suffice. `cudaDeviceSynchronize()` is a heavier full-device barrier that introduces unnecessary overhead. This can be removed in a future optimisation pass.

> Source: [`external_force_comm_gpu.cpp` L399-L401](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L399-L401) — after position copy  
> Source: [`external_force_comm_gpu.cpp` L483-L484](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L483-L484) — after force accumulation

---

## Signal Format

The socket signal is a null-terminated string:

```cpp
const char* signal = "done";
send(clientSock_, signal, strlen(signal) + 1, 0);  // sends 5 bytes: "done\0"
```

The Python side performs:

```python
data = sock.recv(16)   # reads "done\0"
# ... compute forces ...
sock.sendall(b"done\0")
```

> Source: [`external_force_comm_gpu.cpp` L404-L406](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L404-L406) — GROMACS send  
> Source: [`external_force_comm_gpu.cpp` L414-L420](../../../src/gromacs/mdlib/external_force_comm_gpu.cpp#L414-L420) — GROMACS recv

---

## Energy Accumulation

The scalar potential energy $E_{\text{ext}}$ is read from the shared buffer at offset 7N via an asynchronous device-to-host copy. After stream synchronisation at step 12, the host variable `nnEnergy` contains the value, which is accumulated into GROMACS energy bookkeeping:

```cpp
if (stepWork.computeEnergy)
{
    enerd->term[F_COM_PULL] += nnEnergy;
}
```

The `F_COM_PULL` energy term is reused as a convenient storage slot. This energy appears in the standard GROMACS `.edr` output and can be extracted with:

```bash
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg
```

> Source: [`sim_util.cpp` L2587-L2590](../../../src/gromacs/mdlib/sim_util.cpp#L2587-L2590) — energy accumulation in `do_force()`

**Note:** If a simulation uses both external forces and COM pulling, the energies will be conflated. A dedicated `F_EXTERNAL_NN` energy term should be introduced in future versions. See [Future Work](constraints-and-issues.md#future-work).

---

[← Back to Overview](../README.md) · [Previous: Memory Layout](memory-layout.md) · [Next: Force Pipeline →](force-pipeline.md)
