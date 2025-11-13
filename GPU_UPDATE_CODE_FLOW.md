# GROMACS GPU Update (-update gpu) 代码流程分析

## 概述

当启用 `-update gpu` 选项时，GROMACS 会在 GPU 上执行坐标和速度的更新（Leap-Frog 积分），以及约束（LINCS/SETTLE）。

---

## 🔑 关键标志

```cpp
// 在代码中判断是否使用 GPU update
const bool useGpuForUpdate = simulationWork.useGpuUpdate;
```

这个标志在整个代码中控制 GPU update 的分支选择。

---

## 📍 主要代码路径

### 1. **初始化阶段** (md.cpp: ~430行)

**文件**: `src/gromacs/mdrun/md.cpp`

```cpp
// 第 435 行
std::unique_ptr<UpdateConstrainGpu> integrator;

// 第 440-502 行：创建 GPU integrator
if (useGpuForUpdate) {
    // 各种检查和断言
    GMX_RELEASE_ASSERT(!haveDDAtomOrdering(*cr_) || ddUsesUpdateGroups(*cr_->dd) ...);
    GMX_RELEASE_ASSERT(ir->eI == IntegrationAlgorithm::MD, ...);
    // ... 更多检查
    
    // 第 493-500 行：创建 UpdateConstrainGpu 对象
    integrator = std::make_unique<UpdateConstrainGpu>(
            *ir,
            topGlobal_,
            ekind_->numTemperatureCouplingGroups(),
            fr_->deviceStreamManager->context(),
            fr_->deviceStreamManager->stream(gmx::DeviceStreamType::UpdateAndConstraints),
            wallCycleCounters_);
    
    // 设置事件同步
    stateGpu->setXUpdatedOnDeviceEvent(integrator->xUpdatedOnDeviceEvent());
    
    // 设置 PBC
    integrator->setPbc(PbcType::Xyz, state_->box);
}
```

**关键类**:
- `UpdateConstrainGpu` - GPU 更新和约束的主类
- 定义在: `src/gromacs/mdlib/update_constrain_gpu.h`

---

### 2. **MD 主循环中的分支** (md.cpp: ~1600行)

**文件**: `src/gromacs/mdrun/md.cpp`

#### A. GPU Update 路径 (第 1599-1625 行)

```cpp
if (useGpuForUpdate) {
    // 如果需要，从 GPU 拷贝力到 GPU
    if (stepWork.useGpuFBufferOps) {
        if (stepWork.computeSlowForces) {
            // PME 力在主机上接收并在 CPU 上归约
            stateGpu->copyForcesToGpu(f.view().force(), AtomLocality::Local);
        }
    }
    
    // 温度缩放
    const bool doTemperatureScaling = 
        (ir->etc != TemperatureCoupling::No && 
         do_per_step(step + ir->nsttcouple - 1, ir->nsttcouple));
    
    // ⭐ 关键：调用 GPU 积分器
    integrator->integrate(
        stateGpu->getLocalForcesReadyOnDeviceEvent(...),
        ir->delta_t,
        true,                    // updateVelocities
        bCalcVir,               // computeVirial
        shake_vir,              // virial tensor
        doTemperatureScaling,
        ekind_->tcstat,
        doParrinelloRahman,
        ir->pressureCouplingOptions.nstpcouple * ir->delta_t,
        parrinelloRahmanM);
}
```

#### B. CPU Update 路径 (第 1630+ 行)

```cpp
else {
    // CPU 上的更新
    upd.update_coords(*ir, step, ...);
    
    // CPU 上的约束
    constrain_coordinates(constr_, ...);
    
    upd.update_sd_second_half(...);
}
```

---

### 3. **GPU Update 核心实现**

#### 文件: `src/gromacs/mdlib/update_constrain_gpu_impl.cpp`

```cpp
// 第 74 行：UpdateConstrainGpu::Impl::integrate()
void UpdateConstrainGpu::Impl::integrate(
    GpuEventSynchronizer* fReadyOnDevice,
    const real dt,
    const bool updateVelocities,
    const bool computeVirial,
    tensor virial,
    const bool doTemperatureScaling,
    gmx::ArrayRef<const t_grp_tcstat> tcstat,
    const bool doParrinelloRahman,
    const float dtPressureCouple,
    const Matrix3x3& prVelocityScalingMatrix)
{
    wallcycle_start_nocount(wcycle_, WallCycleCounter::LaunchGpuPp);
    wallcycle_sub_start(wcycle_, WallCycleSubCounter::LaunchGpuUpdateConstrain);
    
    // 清空 virial 矩阵
    clear_mat(virial);
    
    // ⭐ 等待力在设备上准备好
    fReadyOnDevice->enqueueWaitEvent(deviceStream_);
    
    if (numAtoms_ != 0) {
        // ⭐⭐ 调用 Leap-Frog 积分器（在 GPU 上）
        integrator_->integrate(
            d_x_, d_x0_, d_v_, d_f_, dt, 
            doTemperatureScaling, tcstat, 
            doParrinelloRahman, dtPressureCouple, 
            prVelocityScalingMatrix);
        
        // ⭐⭐ 应用约束（LINCS 和 SETTLE，在 GPU 上）
        if (sc_haveGpuConstraintSupport) {
            lincsGpu_->apply(d_x0_, d_x_, updateVelocities, d_v_, 
                           1.0/dt, computeVirial, virial, pbcAiuc_);
            settleGpu_->apply(d_x0_, d_x_, updateVelocities, d_v_, 
                            1.0/dt, computeVirial, virial, pbcAiuc_);
        }
        
        // 缩放 virial
        float scaleFactor = 0.5F / (dt * dt);
        for (int i = 0; i < DIM; i++) {
            for (int j = 0; j < DIM; j++) {
                virial[i][j] = scaleFactor * virial[i][j];
            }
        }
    }
    
    // ⭐ 标记坐标已在设备上更新的事件
    xUpdatedOnDeviceEvent_.markEvent(deviceStream_);
    
    wallcycle_sub_stop(wcycle_, WallCycleSubCounter::LaunchGpuUpdateConstrain);
    wallcycle_stop(wcycle_, WallCycleCounter::LaunchGpuPp);
}
```

**关键成员**:
- `integrator_` - `LeapFrogGpu` 对象，执行 Leap-Frog 积分
- `lincsGpu_` - GPU LINCS 约束求解器
- `settleGpu_` - GPU SETTLE 约束求解器（用于水分子）

---

### 4. **Leap-Frog GPU 积分器**

#### 文件: `src/gromacs/mdlib/leapfrog_gpu.h`

```cpp
class LeapFrogGpu {
public:
    void integrate(DeviceBuffer<Float3> d_x,      // 坐标
                   DeviceBuffer<Float3> d_x0,     // 保存初始坐标
                   DeviceBuffer<Float3> d_v,      // 速度
                   DeviceBuffer<Float3> d_f,      // 力
                   float dt,                       // 时间步长
                   bool doTemperatureScaling,
                   gmx::ArrayRef<const t_grp_tcstat> tcstat,
                   bool doParrinelloRahman,
                   float dtPressureCouple,
                   const Matrix3x3& prVelocityScalingMatrix);
};
```

**GPU Kernel** (CUDA/SYCL):
- 文件: `src/gromacs/mdlib/leapfrog_gpu_internal.h` (kernel 声明)
- 实际的 CUDA kernel 执行 Leap-Frog 算法:
  ```
  v(t+Δt/2) = v(t-Δt/2) + a(t)·Δt
  x(t+Δt) = x(t) + v(t+Δt/2)·Δt
  ```

---

### 5. **GPU Update 在 do_force 中的影响**

#### 文件: `src/gromacs/mdlib/sim_util.cpp`

```cpp
// 第 1047 行：提前清空 GPU force buffer
if (stepWork.clearGpuFBufferEarly && simulationWork.useGpuUpdate) {
    // Event is consumed by force clearing which waits for the update to complete
    result++;
}

// 第 1052 行：GPU update 与 CPU 本地力计算的同步
if (simulationWork.useGpuUpdate && domainWork.haveCpuLocalForceWork) {
    // 等待 GPU update 完成
    // ...
}

// 第 1589 行：坐标已经在设备上的判断
auto* localXReadyOnDevice = 
    (stepWork.haveGpuPmeOnThisRank || stepWork.useGpuXBufferOps || 
     simulationWork.useGpuUpdate || pmeSendCoordinatesFromGpu)
        ? stateGpu->getCoordinatesReadyOnDeviceEvent(...)
        : nullptr;

// 第 1631-1638 行：从 GPU 拷贝坐标（如果需要在 CPU 上使用）
if (simulationWork.useGpuUpdate && !stepWork.doNeighborSearch
    && (runScheduleWork.domainWork.haveCpuLocalForceWork || 
        stepWork.computeVirial || ...)) {
    stateGpu->copyCoordinatesFromGpu(x.unpaddedArrayRef(), AtomLocality::Local);
    haveCopiedXFromGpu = true;
}

// 第 1654-1662 行：坐标传输到 GPU
if (!simulationWork.useGpuUpdate || stepWork.doNeighborSearch) {
    // 如果不使用 GPU update，需要拷贝坐标到 GPU
    stateGpu->copyCoordinatesToGpu(x.unpaddedArrayRef(), ...);
} else if (simulationWork.useGpuUpdate) {
    // 如果使用 GPU update，坐标已经在 GPU 上
    stateGpu->setXUpdatedOnDeviceEventExpectedConsumptionCount(...);
}

// 第 1732-1738 行：非键力计算前的坐标准备
if (simulationWork.useGpuUpdate) {
    GMX_ASSERT(stateGpu, "need a valid stateGpu object");
    GMX_ASSERT(haveCopiedXFromGpu, ...);
    stateGpu->waitCoordinatesReadyOnHost(AtomLocality::Local);
}
```

---

## 🔄 完整的 GPU Update 数据流

```
[Step N]
    ↓
1. do_force()
    → 计算力 (GPU/CPU)
    → 力累加到 GPU force buffer
    → 标记事件: fReadyOnDevice
    ↓
2. integrator->integrate()  [GPU]
    → 等待: fReadyOnDevice
    → LeapFrog 积分 (GPU kernel)
        • v(t+Δt/2) = v(t-Δt/2) + F/m·Δt
        • x(t+Δt) = x(t) + v(t+Δt/2)·Δt
    → LINCS 约束 (GPU)
    → SETTLE 约束 (GPU)
    → 标记事件: xUpdatedOnDevice
    ↓
3. [可选] 压力耦合缩放
    → integrator->scaleCoordinates()  [GPU]
    ↓
4. [Step N+1 开始]
    → 坐标已在 GPU 上
    → 继续力计算...
```

---

## 🌟 外部力场集成点

### 在 GPU Update 模式下添加外部力

**关键位置**: 在 `do_force()` 中，**力计算完成后、积分器调用前**

```cpp
// src/gromacs/mdlib/sim_util.cpp

void do_force(...) {
    // 1. 计算所有力（非键、键合、PME等）
    // ...
    
    // 2. ⭐ 在这里添加外部力！
    if (useExternalForces && useGpuForUpdate) {
        // 外部力直接累加到 GPU force buffer
        // d_forces 已经在 GPU 上
        addExternalForcesGpu(stateGpu->getForcesDeviceBuffer(), 
                            numAtoms, stream);
    }
    
    // 3. 标记力已准备好
    stateGpu->markLocalForcesReadyOnDevice();
    
    // ... 返回到 md.cpp
}

// 然后在 md.cpp 中调用
integrator->integrate(
    stateGpu->getLocalForcesReadyOnDeviceEvent(), // 包含外部力
    ...);
```

### 具体实现方案

#### 方案 A: 在 ForceProvider 中处理 GPU 力

```cpp
class ExternalForceProviderGpu : public IForceProvider {
public:
    void calculateForces(const ForceProviderInput& input,
                        ForceProviderOutput* output) override {
        if (useGpuUpdate_) {
            // GPU 模式：直接在 GPU 上累加力
            auto* stateGpu = getStateGpu(); // 需要访问 StateGpu
            auto d_forces = stateGpu->getForcesDeviceBuffer();
            
            // 从 CUDA IPC 共享内存读取并累加
            addExternalForcesKernel<<<...>>>(
                d_forces, 
                d_externalForces_ipc_,  // CUDA IPC 共享内存
                numAtoms_);
        } else {
            // CPU 模式：在主机上累加
            auto forces = output->forceWithVirial_.force_;
            // ... CPU 实现
        }
    }
};
```

#### 方案 B: 在 sim_util.cpp 中直接处理

在 `do_force()` 的末尾，所有力计算完成后：

```cpp
// src/gromacs/mdlib/sim_util.cpp, do_force() 末尾

void do_force(...) {
    // ... 所有标准力计算
    
    wallcycle_stop(wcycle, WallCycleCounter::Force);
    
    // ⭐ 添加外部力（GPU 路径）
    if (fr->externalForceGpu && simulationWork.useGpuUpdate) {
        fr->externalForceGpu->addForcesOnGpu(
            stateGpu->getForces(),
            mdatoms->homenr,
            stateGpu->getLocalForcesStream());
    }
    
    // ... 其余代码
}
```

---

## 📊 性能考虑

### GPU Update 的优势
1. **减少 CPU-GPU 数据传输**
   - 坐标、速度、力始终在 GPU 上
   - 每步减少 3 次数据传输（x, v, f）

2. **流水线化**
   - 力计算和更新可以在不同 CUDA stream 中重叠
   - 更好的 GPU 利用率

3. **约束求解在 GPU 上**
   - LINCS 和 SETTLE 都在 GPU 上执行
   - 避免约束数据的传输

### 外部力的性能影响

**使用 CUDA IPC 的优势**:
- ✅ 零拷贝：外部力直接在 GPU 内存中
- ✅ 无主机同步：完全在 GPU 上完成
- ✅ 最小延迟：直接访问共享内存

**实现建议**:
```cuda
// 外部力 kernel - 非常简单快速
__global__ void addExternalForcesKernel(
    float3* gmx_forces,        // GROMACS 力 buffer
    const float3* ext_forces,  // 外部力（CUDA IPC）
    int numAtoms)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numAtoms) {
        gmx_forces[i].x += ext_forces[i].x;
        gmx_forces[i].y += ext_forces[i].y;
        gmx_forces[i].z += ext_forces[i].z;
    }
}

// 调用（在 GROMACS 的 force stream 中）
int blockSize = 256;
int numBlocks = (numAtoms + blockSize - 1) / blockSize;
addExternalForcesKernel<<<numBlocks, blockSize, 0, stream>>>(
    d_forces, d_external_forces_ipc, numAtoms);
```

---

## 🎯 总结

### 启用 -update gpu 后的关键变化

| 阶段 | CPU Update | GPU Update |
|------|-----------|------------|
| **力计算后** | 力在 CPU → 需要传到 GPU | 力在 GPU → 保持在 GPU |
| **积分** | CPU 上执行 `upd.update_coords()` | GPU 上执行 `integrator->integrate()` |
| **约束** | CPU 上执行 LINCS/SETTLE | GPU 上执行 LINCS/SETTLE |
| **坐标位置** | CPU → GPU (每步拷贝) | 始终在 GPU 上 |
| **外部力添加** | CPU 上累加 | **GPU 上累加（推荐）** |

### 外部力集成的最佳时机

**GPU Update 模式下**:
```
do_force() 结束前
    → 所有标准力已在 GPU 上
    → ⭐ 在这里添加外部力（GPU kernel）
    → 标记 fReadyOnDevice
        ↓
integrator->integrate()
    → 等待 fReadyOnDevice
    → 使用总力（包含外部力）进行积分
```

这样外部力无缝集成到 GPU 计算流程中，无需任何 CPU-GPU 数据传输！
