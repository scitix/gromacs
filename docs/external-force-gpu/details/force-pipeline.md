# Integration with the GROMACS Force Pipeline

[← Back to Overview](../README.md) · [Protocol](protocol.md)

---

## Force Buffer Dual-Path Architecture

GROMACS maintains two independent force accumulation buffers:

| Buffer | Type | Location | Typical contents |
|---|---|---|---|
| **CPU buffer** | `forceWithShiftForces().force()` — `ArrayRef<RVec>` | Host memory | Listed interactions, free-energy kernels, special forces |
| **GPU buffer** | `stateGpu->getForces()` — `DeviceBuffer<RVec>` | Device memory | Non-bonded (NBNXM), PME, GPU-offloaded bonded |

On any given step, **exactly one** of these is authoritative for the final force vector passed to the integrator. The selection is governed by `stepWork.useGpuFBufferOps`, set in `setupStepWorkload()`:

```cpp
stepWork.useGpuFBufferOps =
    simulationWork.useGpuFBufferOpsWhenAllowed && !flags.computeVirial;
```

The key invariant:

| Step type | `computeVirial` | `useGpuFBufferOps` | Authoritative buffer | External force path |
|---|---|---|---|---|
| **Normal** | false | true | GPU | GPU fast path (direct) |
| **Virial** | true | false | CPU | CPU fallback (round-trip) |

> **When do virial steps occur?** The flag `bCalcVir` is set by:
>
> ```cpp
> bCalcVir = bCalcEnerStep || needEnergyAndVirial || doPressureCoupling(step)
> ```
>
> Since the external-force module requires `pcoupl = no`, virial steps are triggered entirely by energy output (`nstenergy`), energy calculation (`nstcalcenergy`), and log output (`nstlog`).
>
> Source: [`md.cpp` L1119-L1138](../../../src/gromacs/mdrun/md.cpp#L1119-L1138)

---

## External Force Block Placement

The external-force communication block is positioned in `do_force()` ([sim_util.cpp](../../../src/gromacs/mdlib/sim_util.cpp)) **after** all internal GROMACS force computations and reductions have completed, and immediately **before** `launchGpuEndOfStepTasks()`.

At this point:
- **Normal steps:** GPU buffer contains all accumulated internal forces; CPU buffer may be stale.
- **Virial steps:** CPU buffer contains all accumulated internal forces; GPU buffer has been cleared (see [GPU Force Buffer Clearing](#gpu-force-buffer-clearing)).

> Source: [`sim_util.cpp` L2587](../../../src/gromacs/mdlib/sim_util.cpp#L2587) — entry point of external force block

---

## Branching Logic

The external-force block branches on two conditions:

```cpp
const bool forcesOnCpu = stepWork.computeVirial || !stepWork.useGpuFBufferOps;

if (stateGpu && !forcesOnCpu)
{
    // ── GPU fast path ──
    fr->externalForceComm->communicateGpu(
        stateGpu->getCoordinates(),
        stateGpu->getForces(),
        mdatoms->homenr,
        *stateGpu->getUpdateStream(),
        &nnEnergy);
}
else
{
    if (stateGpu)
    {
        // ── CPU fallback path ──
        stateGpu->copyForcesToGpu(
            forceOutForExternalForces->forceWithShiftForces().force(),
            AtomLocality::Local);

        fr->externalForceComm->communicateGpu(
            stateGpu->getCoordinates(),
            stateGpu->getForces(),
            mdatoms->homenr,
            *stateGpu->getUpdateStream(),
            &nnEnergy);

        stateGpu->copyForcesFromGpu(
            forceOutForExternalForces->forceWithShiftForces().force(),
            AtomLocality::Local);
        stateGpu->waitForcesReadyOnHost(AtomLocality::Local);
    }
}
```

> Source: [`sim_util.cpp` L2619-L2665](../../../src/gromacs/mdlib/sim_util.cpp#L2619-L2665)

### GPU Fast Path (`!forcesOnCpu`)

The GPU buffer already contains all internal forces. `communicateGpu()` launches `addForcesFromSharedKernel` which accumulates external forces directly into `stateGpu->getForces()`. **No host-memory copy.**

```
stateGpu->getForces()  ──┐
                          ├──► addForcesFromSharedKernel (+=)
shared[3N, 6N)  ─────────┘
```

### CPU Fallback Path (`forcesOnCpu`)

The CPU buffer is authoritative, so the module must:

1. **Upload** CPU forces to GPU buffer (`copyForcesToGpu`)
2. **Execute** GPU communication protocol (kernels + socket sync)
3. **Download** augmented GPU forces back to CPU (`copyForcesFromGpu` + `waitForcesReadyOnHost`)

This round-trip is necessary because `communicateGpu()` operates exclusively on GPU buffers — positions reside on the GPU (`stateGpu`), and the kernels operate on device pointers.

```
CPU force buffer                              GPU force buffer
────────────────                              ────────────────
[zeros]  ────copyForcesToGpu────►  [zeros]
                                              ▼ addForcesFromSharedKernel
                                   [external forces only]
[external forces] ◄──copyForcesFromGpu────  [external forces only]
```

> **With zeroed topology:** The CPU forces uploaded in step 1 are identically zero. After `addForcesFromSharedKernel`, the GPU buffer contains only external forces. These are copied back to the CPU for virial processing and output.

---

## GPU Force Buffer Clearing

On virial steps (`!stepWork.useGpuFBufferOps`), the standard GROMACS code path does **not** clear the GPU force buffer because it is not expected to be used. However, the external-force CPU fallback path uploads CPU forces to the GPU buffer and later reads back the result. If the GPU buffer contained stale forces from a previous step, the additive `addForcesFromSharedKernel` would produce incorrect results.

To prevent this, the module inserts an explicit GPU buffer clear at the beginning of `do_force()`:

```cpp
if (!stepWork.useGpuFBufferOps && stateGpu && fr->externalForceComm)
{
    stateGpu->clearForcesOnGpu(AtomLocality::Local, nullptr);
}
```

> Source: [`sim_util.cpp` L1610-L1615](../../../src/gromacs/mdlib/sim_util.cpp#L1610-L1615)

This guard fires only when **all three conditions** are met:

1. GPU force buffer operations are disabled for this step (virial step)
2. A GPU state propagator exists (GPU update is active)
3. External force communication is enabled

On normal steps, the GPU buffer is cleared by the standard `clearGpuFBufferEarly` mechanism and this guard is a no-op.

---

## CPU Force Buffer Clearing

The CPU force buffer is cleared at every step by `setupForceOutputs()`, which calls `clearRVecs()` on the shift-force array. This ensures that when the CPU fallback path uploads forces to the GPU, the buffer reflects only forces accumulated during the current step, not residual values from previous steps.

> **With zeroed topology:** All classical force-field parameters are zeroed out (bonds k=0, angles k=0, dihedrals removed, charges=0, LJ ε=0) using the `gen_zero_top3.py` tool. This means CPU-accumulated forces are **identically zero** on every step.
>
> The CPU force buffer path is preserved for two reasons:
>
> 1. **GROMACS pipeline compatibility.** The virial-step code path (shift-force summation, constraint virial) requires a well-formed CPU force buffer to traverse without error, even when values are zero.
>
> 2. **Output correctness.** Energy terms, the `.edr` file, and the `.log` file are populated through standard GROMACS accounting routines that read from CPU force and energy structures. The external energy is added to `enerd->term[F_COM_PULL]` and appears correctly only if the normal bookkeeping path executes.
>
> Consequently, the CPU fallback path on virial steps effectively: uploads zero-force buffer → accumulates external forces on GPU → copies result (external forces only) back to CPU for virial processing and output.

---

## Step-by-Step Scenario Analysis

### Scenario 1: Normal Step (GPU fast path)

| Phase | CPU buffer | GPU buffer | Notes |
|---|---|---|---|
| After internal force computation | stale/empty | all internal forces | GPU is authoritative |
| After `communicateGpu()` | stale/empty | internal + external forces | `addForcesFromSharedKernel` accumulates |
| Integrator input | — | internal + external forces | GPU leapfrog reads GPU buffer directly |

### Scenario 2: Virial Step (CPU fallback)

| Phase | CPU buffer | GPU buffer | Notes |
|---|---|---|---|
| After internal force computation | all internal forces (= 0) | cleared by guard | CPU is authoritative |
| After `copyForcesToGpu` | 0 | 0 | Upload zeros |
| After `communicateGpu()` | 0 | external forces only | Accumulate on GPU |
| After `copyForcesFromGpu` | external forces | external forces | Download to CPU |
| Virial calculation | external forces | — | Shift-force virial on CPU |
| Energy output | external forces | — | `.edr` and `.log` written |

---

## MTS (Multiple Time Stepping) Considerations

When MTS is active, the external-force block selects the appropriate force output object:

```cpp
ForceOutputs* forceOutForExternalForces = &forceOutMtsLevel0;
if (simulationWork.useMts && stepWork.computeSlowForces && !nonbondedAtMtsLevel1)
{
    forceOutForExternalForces = forceOutMtsLevel1;
}
```

> Source: [`sim_util.cpp` L2593-L2597](../../../src/gromacs/mdlib/sim_util.cpp#L2593-L2597)

This ensures external forces are accumulated into the correct MTS level buffer. The subsequent `combineMtsForces` step incorporates the external contribution with the appropriate time-step scaling factor.

---

## Potential Edge Cases

### PME-PP Communication Path

In `md.cpp`, the call `stateGpu->copyForcesToGpu(f.view().force(), ...)` executes when `useGpuPme && useCpuPmePpCommunication` or when `!useGpuFBufferOps`. If `useCpuPmePpCommunication` were true while external forces had already been accumulated in the GPU buffer, the `copyForcesToGpu` would overwrite the GPU buffer, discarding external forces.

**Under the current single-rank constraint, this path is unreachable** — `useCpuPmePpCommunication` is always false (PP-PME communication is intra-rank). If the module is extended to multi-rank configurations, this interaction must be addressed.

### Energy Term Collision

The external energy reuses `enerd->term[F_COM_PULL]`. If a simulation uses both external forces and COM pulling, energies will be conflated. See [Future Work](constraints-and-issues.md#future-work).

---

[← Back to Overview](../README.md) · [Previous: Protocol](protocol.md) · [Next: Constraints & Issues →](constraints-and-issues.md)
