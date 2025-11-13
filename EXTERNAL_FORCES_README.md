# GROMACS 外部力场集成指南

## 概述

本文档说明如何在 GROMACS 中集成外部力场，通过 CUDA IPC 共享内存在 GPU 上进行通信。

## 核心位置

### 1. 总力计算入口
**文件**: `src/gromacs/mdlib/sim_util.cpp`
**函数**: `do_force()` (第 1504 行)

这是 GROMACS 中**所有力计算的总接口**，包括：
- 非键力 (non-bonded forces)
- 键合力 (bonded/listed forces)  
- PME 长程静电力
- 特殊力 (special forces) ← **外部力在这里添加**

### 2. 特殊力计算
**文件**: `src/gromacs/mdlib/sim_util.cpp`
**函数**: `computeSpecialForces()` (第 628 行)

此函数处理：
- Pull forces (拉伸力)
- Enforced rotation (强制旋转)
- IMD (交互式分子动力学)
- **ForceProviders** ← **这是插入外部力的标准接口**

关键代码：
```cpp
void computeSpecialForces(...) {
    // 1. 调用所有注册的 ForceProvider
    forceProviders->calculateForces(forceProviderInput, &forceProviderOutput);
    
    // 2. Pull forces
    if (doPulling) {
        pull_apply_forces(...);
    }
    
    // 3. 其他特殊力...
}
```

### 3. ForceProvider 接口
**文件**: `src/gromacs/mdtypes/iforceprovider.h`

这是 GROMACS 提供的**标准力提供者接口**：
```cpp
class IForceProvider {
    virtual void calculateForces(
        const ForceProviderInput& input,
        ForceProviderOutput* output) = 0;
};
```

## 实现方案

### 架构设计

```
外部力场程序 (CUDA)
    ↓ 
CUDA IPC 共享内存 (GPU 内存)
    ↓
ExternalForceProviderGpu::calculateForces()
    ↓
computeSpecialForces()
    ↓
do_force()
    ↓
MD 主循环
```

### 文件组织

```
src/gromacs/mdlib/
├── external_force_gpu.h          # 外部力 Provider 头文件
├── external_force_gpu.cpp        # CPU/CUDA 实现
└── external_force_gpu.cu         # CUDA kernels (可选)
```

## 实现步骤

### 步骤 1: 实现 ForceProvider

已创建的文件：
- `src/gromacs/mdlib/external_force_gpu.h`
- `src/gromacs/mdlib/external_force_gpu.cpp`

核心类：
```cpp
class ExternalForceProviderGpu : public IForceProvider {
public:
    void initialize(int numAtoms);
    void calculateForces(const ForceProviderInput& input,
                        ForceProviderOutput* output) override;
private:
    void* d_externalForces_;  // CUDA IPC 共享内存指针
};
```

### 步骤 2: CUDA IPC 通信实现

**外部程序端（力场计算程序）**：
```cpp
// 1. 分配 GPU 内存
float3* d_forces;
cudaMalloc(&d_forces, numAtoms * sizeof(float3));

// 2. 创建 IPC handle
cudaIpcMemHandle_t handle;
cudaIpcGetMemHandle(&handle, d_forces);

// 3. 将 handle 传给 GROMACS (通过文件/网络/命名管道等)
// 例如写入共享文件
FILE* fp = fopen("/tmp/gromacs_force_ipc_handle", "wb");
fwrite(&handle, sizeof(handle), 1, fp);
fclose(fp);

// 4. 每步计算力并写入 d_forces
calculateExternalForces<<<...>>>(d_forces, positions, ...);
```

**GROMACS 端**：
```cpp
void ExternalForceProviderGpu::Impl::initialize(int numAtoms) {
    // 1. 读取 IPC handle
    cudaIpcMemHandle_t handle;
    FILE* fp = fopen("/tmp/gromacs_force_ipc_handle", "rb");
    fread(&handle, sizeof(handle), 1, fp);
    fclose(fp);
    
    // 2. 打开共享内存
    cudaIpcOpenMemHandle(&d_externalForces_, handle, 
                        cudaIpcMemLazyEnablePeerAccess);
    
    numAtoms_ = numAtoms;
    initialized_ = true;
}

void ExternalForceProviderGpu::Impl::calculateForces(...) {
    // 从 d_externalForces_ 读取力并添加到 force buffer
    auto forces = output->forceWithVirial_.force_;
    
    // GPU 版本：直接在 GPU 上累加
    if (useGpuForces) {
        applyExternalForcesKernel<<<...>>>(
            d_forces_gmx, d_externalForces_, numAtoms);
    }
    // CPU 版本：拷贝到 host 再累加
    else {
        cudaMemcpy(h_buffer, d_externalForces_, ...);
        for (int i = 0; i < numAtoms; i++) {
            forces[i] += h_buffer[i];
        }
    }
}
```

### 步骤 3: 注册到 GROMACS

需要修改的位置（示例）：

**文件**: `src/gromacs/mdrun/runner.cpp` 或模块初始化代码

```cpp
#include "gromacs/mdlib/external_force_gpu.h"

// 在 MD 初始化阶段
void setupForceProviders(...) {
    // 创建外部力 provider
    if (inputrec->useExternalForces) {  // 需要添加此选项到 inputrec
        ExternalForceConfig config;
        config.enabled = true;
        config.sharedMemName = inputrec->externalForceMemName;
        config.useGpu = true;
        
        auto externalForceProvider = 
            std::make_unique<ExternalForceProviderGpu>(config);
        externalForceProvider->initialize(mtop->natoms);
        
        // 注册到 ForceProviders
        forceProviders->addForceProvider(
            externalForceProvider.get(), 
            "External-Force-GPU");
    }
}
```

### 步骤 4: 添加 TPR 文件配置选项

**方法 A: 通过 MDP 文件参数**（推荐）

修改文件：
1. `api/legacy/include/gromacs/mdtypes/inputrec.h` - 添加字段
2. `src/gromacs/mdrunutility/mdmodulesnotifiers.cpp` - 读取参数
3. MDP 文件中添加：

```mdp
; 外部力场配置
external-forces         = yes          ; 启用外部力场
external-force-ipc-name = force_shm_01 ; 共享内存名称
```

**在 inputrec.h 中添加**：
```cpp
struct t_inputrec {
    // ...existing code...
    
    //! Whether to use external forces via GPU IPC
    bool useExternalForces = false;
    //! Name/identifier for external force IPC shared memory
    std::string externalForceMemName;
};
```

**方法 B: 通过环境变量**（快速测试）

```bash
export GMX_EXTERNAL_FORCES=1
export GMX_EXTERNAL_FORCE_IPC_NAME="force_shm_01"
gmx mdrun -s topol.tpr ...
```

## 调用流程

每个 MD 步骤的力计算流程：

```
1. do_force() 开始
   ↓
2. 计算非键力 (GPU/CPU)
   ↓
3. 计算键合力
   ↓
4. 计算 PME 长程力 (如果需要)
   ↓
5. computeSpecialForces()
   ├─ forceProviders->calculateForces()  ← 你的外部力在这里！
   │   └─ ExternalForceProviderGpu::calculateForces()
   │       └─ 从 CUDA IPC 共享内存读取力
   │       └─ 累加到总力 buffer
   ├─ Pull forces
   ├─ Rotation forces
   └─ IMD forces
   ↓
6. 后处理力 (virial, 约束等)
   ↓
7. 返回到 MD 积分器
```

## 性能优化建议

### GPU 端到端方案（最快）

如果 GROMACS 使用 GPU 计算非键力，可以实现全 GPU 流程：

1. 外部程序在 GPU 计算力 → `d_externalForces`
2. GROMACS 通过 CUDA IPC 直接访问 GPU 内存
3. 在 GPU 上累加外部力到 GROMACS 的力 buffer
4. 无需 CPU-GPU 拷贝！

```cpp
// GPU kernel 直接累加
__global__ void addExternalForcesKernel(
    float3* gmx_forces,        // GROMACS 力 buffer (GPU)
    const float3* ext_forces,  // 外部力 (CUDA IPC)
    int numAtoms)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numAtoms) {
        gmx_forces[i].x += ext_forces[i].x;
        gmx_forces[i].y += ext_forces[i].y;
        gmx_forces[i].z += ext_forces[i].z;
    }
}
```

### 同步策略

**选项 1: 主动轮询**
```cpp
// GROMACS 每步等待外部力就绪
while (!externalForcesReady()) { 
    usleep(1); 
}
```

**选项 2: CUDA Event 同步**（推荐）
```cpp
// 外部程序：
cudaEvent_t event;
cudaEventCreate(&event);
calculateForces<<<...>>>(d_forces, ...);
cudaEventRecord(event);
// 通过 IPC 共享 event

// GROMACS：
cudaEventSynchronize(external_event);  // 等待外部计算完成
```

**选项 3: CUDA Stream**
```cpp
// 将外部力计算作为异步操作插入 GROMACS stream
cudaStreamWaitEvent(gromacs_stream, external_ready_event, 0);
```

## 编译配置

修改 `src/gromacs/mdlib/CMakeLists.txt`:

```cmake
gmx_add_libgromacs_sources(
    # ...existing files...
    external_force_gpu.cpp
)

if(GMX_GPU_CUDA)
    gmx_add_libgromacs_sources(
        external_force_gpu.cu  # 如果需要单独的 CUDA 文件
    )
endif()
```

## 测试示例

### 简单测试程序

```cpp
// test_external_force.cu
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int numAtoms = 1000;
    float3* d_forces;
    
    // 分配共享内存
    cudaMalloc(&d_forces, numAtoms * sizeof(float3));
    
    // 获取 IPC handle
    cudaIpcMemHandle_t handle;
    cudaIpcGetMemHandle(&handle, d_forces);
    
    // 保存 handle 到文件
    FILE* fp = fopen("/tmp/gromacs_ipc_handle.bin", "wb");
    fwrite(&handle, sizeof(handle), 1, fp);
    fclose(fp);
    
    printf("IPC handle saved. Ready for GROMACS.\n");
    
    // 模拟每步更新力
    for (int step = 0; step < 1000; step++) {
        // 这里计算力并写入 d_forces
        // ...
        sleep(1);  // 模拟计算时间
    }
    
    cudaFree(d_forces);
    return 0;
}
```

## 注意事项

1. **只适用于单 GPU 或同一物理 GPU**：CUDA IPC 只能在同一 GPU 上或支持 peer access 的 GPU 之间工作

2. **进程必须在同一节点**：CUDA IPC 不支持跨节点通信

3. **内存对齐**：确保共享内存适当对齐（通常 cudaMalloc 已对齐）

4. **错误处理**：添加健壮的错误检查，处理外部程序崩溃的情况

5. **性能监控**：使用 GROMACS 的 wallcycle 机制测量外部力计算开销

## 总结

要在 GROMACS 中每步添加外部力场，推荐方案：

✅ **使用 ForceProvider 接口** - 这是 GROMACS 的标准扩展机制  
✅ **在 `computeSpecialForces()` 中自动调用** - 无需修改核心力计算代码  
✅ **通过 CUDA IPC 共享内存通信** - GPU 端到端，零拷贝  
✅ **通过 MDP 文件配置** - 用户友好，与 TPR 集成  

关键文件：
- 实现：`src/gromacs/mdlib/external_force_gpu.{h,cpp}`
- 集成点：`src/gromacs/mdlib/sim_util.cpp::computeSpecialForces()`
- 配置：`api/legacy/include/gromacs/mdtypes/inputrec.h`
