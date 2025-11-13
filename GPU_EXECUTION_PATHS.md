# GROMACS 单GPU vs 多GPU 执行路径完整对比

## 关键判断：Domain Decomposition (DD) 的使用

**核心区别**：
- **单 GPU / 单 rank** → **不使用 DD**，所有原子在一个 rank 上，不需要分发
- **多 GPU / 多 rank** → **使用 DD**，原子分布到不同 rank，需要分发和通信

---

## 1. 程序入口到决策点

### 共同路径（单/多GPU都一样）

```
main()  [mdrun_main.cpp:52]
  └─> CommandLineModuleManager::runAsMainCMainWithSettings()
      └─> gmx_mdrun()
          └─> Mdrunner::mdrunner()  [runner.cpp:600+]
```

### 关键决策点 1: 是否使用 Domain Decomposition

**位置**: `runner.cpp` 第 1125 行

```cpp
// 判断是否可以使用 DD
const bool canUseDomainDecomposition =
    (inputrec->eI != IntegrationAlgorithm::LBFGS 
     && !hasCustomParallelization
     && gmx_mtop_particletype_count(mtop)[ParticleType::Shell] == 0);

// 判断是否实际使用 DD
const bool useDomainDecomposition =
    canUseDomainDecomposition
    && (PAR(cr)  // ⬅️ 关键：是否是多 rank (MPI/tMPI)
        || (!useGpuForNonbonded && usingFullElectrostatics(inputrec->coulombtype)
            && useDDWithSingleRank != 0)
        || useDDWithSingleRank == 1);
```

**关键条件**:
- `PAR(cr)` → `cr->nnodes > 1` → **多个 MPI/tMPI rank**
- 单 GPU 时: `PAR(cr) == false` → `useDomainDecomposition = false`
- 多 GPU 时: `PAR(cr) == true` → `useDomainDecomposition = true`

---

## 2. 单GPU执行路径（无Domain Decomposition）

### 2.1 初始化阶段

```
Mdrunner::mdrunner()  [runner.cpp]
  |
  ├─> [Line 1125] useDomainDecomposition = false
  |    └─> PAR(cr) = false (单 rank)
  |
  ├─> [Line 1500] if (useDomainDecomposition) → ❌ 跳过
  |    └─> ddBuilder 不创建
  |
  ├─> [Line 1530] else 分支 ✅
  |    ├─> cr->mpi_comm_mygroup = cr->mpiDefaultCommunicator
  |    ├─> cr->nnodes = 1
  |    ├─> cr->nodeid = 0
  |    ├─> cr->npmenodes = 0
  |    └─> cr->duty = (DUTY_PP | DUTY_PME)  // 单节点做所有任务
  |
  ├─> [Line 1587] if (ddBuilder) → ❌ 跳过
  |    └─> localState = globalState  // 本地状态就是全局状态
  |
  └─> [Line 2346] simulator->run()
       └─> LegacySimulator::run() 或 ModularSimulator::run()
```

### 2.2 do_md() 执行（单GPU）

```cpp
void do_md()  [md.cpp:187]
{
    // ...

    // [Line 385] 判断是否使用 DD
    if (haveDDAtomOrdering(*cr_))  // ❌ false (单GPU)
    {
        // ⚠️ 多GPU才会执行这里（跳过）
        dd_init_local_state(*cr_->dd, stateGlobal_, state_);
        dd_partition_system(...);  // 不执行
    }
    else  // ✅ 单GPU执行这里
    {
        // ⭐ 不分块，直接使用全局拓扑
        mdAlgorithmsSetupAtomData(
            cr_, *ir, topGlobal_, top_, fr_, &f, mdAtoms_, 
            constr_, virtualSites_, shellfc);
        
        // state_ 就是 globalState_
        // mdAtoms_->homenr = 全部原子数
    }

    // MD 主循环
    while (!bLastStep) {
        // ...
        
        // [Line 1574] 邻居搜索步
        if (bNS && (bFirstStep || haveDDAtomOrdering(*cr_) || bExchanged))
        {
            // haveDDAtomOrdering(*cr_) = false
            // 不需要重新分块
        }
        
        // [Line 2072] 重新分块判断
        if (bNeedRepartition && haveDDAtomOrdering(*cr_))  // ❌ 跳过
        {
            dd_partition_system(...);  // 不执行
        }
        
        // [Line 1800+] 坐标 Halo Exchange
        if (stepWork.useGpuXHalo)  // ❌ false (单GPU无需通信)
        {
            communicateGpuHaloCoordinates(...);  // 不执行
        }
        else if (haveDDAtomOrdering(*cr_))  // ❌ 跳过
        {
            dd_move_x(...);  // 不执行
        }
        
        // [Line 1850+] 力计算
        do_force(
            ...,
            mdatoms->homenr,  // ⭐ 所有原子 (N)
            ...
        );
        // 计算所有原子的力，无需额外通信
        
        // [Line 1950+] 力 Halo Exchange
        if (stepWork.useGpuFHalo)  // ❌ false
        {
            communicateGpuHaloForces(...);  // 不执行
        }
        else if (haveDDAtomOrdering(*cr_))  // ❌ 跳过
        {
            dd_move_f(...);  // 不执行
        }
        
        // [Line 2000+] 积分
        integrator->integrate(...);  // 更新所有原子
    }
}
```

### 单GPU关键特征：
✅ **不分块**: `state_` 包含全部 N 个原子
✅ **无通信**: 没有 Halo Exchange (dd_move_x/dd_move_f)
✅ **全局索引**: 每个原子的 local index = global index
✅ **简单**: 代码路径直接，无 DD 开销

---

## 3. 多GPU执行路径（有Domain Decomposition）

### 3.1 初始化阶段

```
Mdrunner::mdrunner()  [runner.cpp]
  |
  ├─> [Line 1125] useDomainDecomposition = true
  |    └─> PAR(cr) = true (多 rank)
  |
  ├─> [Line 1500] if (useDomainDecomposition) → ✅ 执行
  |    ├─> ddBuilder = std::make_unique<DomainDecompositionBuilder>(...)
  |    └─> 创建 DD builder，准备空间分解
  |
  ├─> [Line 1587] if (ddBuilder) → ✅ 执行
  |    ├─> cr->setDD(ddBuilder->build(...))
  |    │    └─> 创建 gmx_domdec_t 结构
  |    │         ├─> 确定每个 rank 的空间分区
  |    │         ├─> 设置 MPI 通信拓扑
  |    │         └─> 初始化 Halo 通信模式
  |    │
  |    ├─> localStateInstance = std::make_unique<t_state>()
  |    └─> localState = localStateInstance.get()  // 独立的本地状态
  |
  └─> [Line 2346] simulator->run()
       └─> LegacySimulator::run() 或 ModularSimulator::run()
```

### 3.2 do_md() 执行（多GPU）

```cpp
void do_md()  [md.cpp:187]
{
    // ...

    // [Line 385] 判断是否使用 DD
    if (haveDDAtomOrdering(*cr_))  // ✅ true (多GPU)
    {
        // ⭐ 初始化本地状态
        dd_init_local_state(*cr_->dd, stateGlobal_, state_);
        
        // ⭐⭐ 第一次分块和分发坐标
        dd_partition_system(
            fpLog_,
            mdLog_,
            ir->init_step,
            cr_,
            TRUE,              // bMainState = true (main rank 有全局状态)
            stateGlobal_,      // 全局状态 (只在 main rank 有效)
            topGlobal_,        // 全局拓扑
            *ir,
            ...,
            state_,            // ⬅️ 输出：本地状态
            &f,                // ⬅️ 输出：本地力缓冲
            mdAtoms_,          // ⬅️ 输出：本地原子数据
            top_,              // ⬅️ 输出：本地拓扑
            ...
        );
        // 执行后：
        // - state_->x 只包含本 rank 的原子
        // - mdAtoms_->homenr = 本 rank 的原子数 (N/nranks)
        // - cr_->dd->globalAtomIndices 存储 local → global 映射
    }
    else  // ❌ 多GPU不执行这里
    {
        mdAlgorithmsSetupAtomData(...);  // 跳过
    }

    // MD 主循环
    while (!bLastStep) {
        // ...
        
        // [Line 1574] 邻居搜索步
        if (bNS && (bFirstStep || haveDDAtomOrdering(*cr_) || bExchanged))
        {
            // ⭐ 邻居搜索时需要重新分块判断
        }
        
        // [Line 2072] 重新分块判断
        if (bNeedRepartition && haveDDAtomOrdering(*cr_))  // ✅ 执行
        {
            // ⭐ 动态负载平衡：重新分块
            dd_partition_system(
                ...,
                FALSE,        // bMainState = false (不从全局状态重新开始)
                nullptr,      // state_global 为空
                ...
            );
            // 原子可能会在 rank 之间迁移
            // mdAtoms_->homenr 可能改变
        }
        
        // [Line 1800+] ⭐⭐ 坐标 Halo Exchange
        if (stepWork.useGpuXHalo)  // ✅ GPU Direct Halo (可选)
        {
            communicateGpuHaloCoordinates(
                *cr, 
                box, 
                localXReadyOnDevice
            );
            // GPU-GPU 直接通信，交换边界原子坐标
        }
        else if (haveDDAtomOrdering(*cr_))  // ✅ CPU Halo
        {
            dd_move_x(cr_->dd, box, x.unpaddedArrayRef(), wcycle);
            // MPI 通信：发送边界坐标给邻居 rank
            // 接收邻居的边界坐标（ghost atoms）
        }
        
        // [Line 1850+] 力计算
        do_force(
            ...,
            mdatoms->homenr,  // ⭐ 只有本 rank 的原子数 (N/nranks)
            ...
        );
        // 每个 rank 只计算自己的原子的力
        // 但会计算与 ghost atoms 的相互作用
        
        // [Line 1950+] ⭐⭐ 力 Halo Exchange
        if (stepWork.useGpuFHalo)  // ✅ GPU Direct Halo (可选)
        {
            communicateGpuHaloForces(*cr, ...);
            // GPU-GPU 直接通信，收集边界力
        }
        else if (haveDDAtomOrdering(*cr_))  // ✅ CPU Halo
        {
            dd_move_f(cr_->dd, &forceBuffer, wcycle);
            // MPI 通信：从邻居 rank 收集边界原子的力并累加
        }
        
        // [Line 2000+] 积分
        integrator->integrate(...);  
        // 只更新本 rank 的原子（mdatoms->homenr 个）
    }
}
```

### 多GPU关键特征：
✅ **分块**: 每个 rank 只存储 N/nranks 个原子
✅ **通信**: 
   - 坐标 Halo Exchange (dd_move_x / GPU Direct)
   - 力 Halo Exchange (dd_move_f / GPU Direct)
✅ **本地索引**: local index ≠ global index，需要 `globalAtomIndices` 映射
✅ **复杂**: 需要处理负载平衡、原子迁移、边界通信

---

## 4. dd_partition_system() 详细流程

这是多GPU路径中最关键的函数：

```cpp
// src/gromacs/domdec/partition.cpp:2589
void dd_partition_system(
    ...,
    bool         bMainState,      // 是否从全局状态开始
    t_state*     state_global,    // 全局状态（只在 main rank）
    ...,
    t_state*     state_local,     // 输出：本地状态
    ...
)
{
    gmx_domdec_t* dd = cr->dd;
    
    // ⭐ 步骤 1: 如果需要，收集全局状态（用于负载平衡）
    if (bMainState && DDMAIN(dd)) {
        // Main rank: 已有全局坐标
    } else if (needGlobalState) {
        // 所有 rank: 收集全局坐标到 main rank
        dd_collect_state(dd, state_local, state_global);
    }
    
    // ⭐ 步骤 2: 计算新的域分解（动态负载平衡）
    if (bDoDLB) {
        dd_setup_dlb_resource_sharing(...);
        // 根据计算负载调整每个 rank 的空间分区大小
    }
    
    // ⭐ 步骤 3: 分发坐标（核心）
    dd_distribute_state(dd, state_global, state_local, ...);
    /*
     * 伪代码：
     * if (DDMAIN(dd)) {
     *     // Main rank: 将全局坐标分片
     *     for (rank = 0; rank < nranks; rank++) {
     *         int start = atomRanges[rank].start;
     *         int end   = atomRanges[rank].end;
     *         auto coords = state_global->x[start:end];
     *         
     *         if (rank == myrank) {
     *             state_local->x = coords;  // 本地拷贝
     *         } else {
     *             MPI_Send(coords, rank);   // 发送给其他 rank
     *         }
     *     }
     * } else {
     *     // 其他 ranks: 接收自己的坐标
     *     MPI_Recv(state_local->x, DDMAIN_RANK);
     * }
     * 
     * state_local->numAtoms = dd->numHomeAtoms;  // N/nranks
     */
    
    // ⭐ 步骤 4: 更新本地拓扑
    make_local_top(dd, top_global, top_local, ...);
    // 只包含本 rank 的键、角、二面角等
    
    // ⭐ 步骤 5: 设置原子数据
    dd_make_local_atoms(...);
    // mdAtoms->homenr = dd->numHomeAtoms
    
    // ⭐ 步骤 6: 设置 Halo 通信
    setup_dd_communication(dd, ...);
    // 确定哪些原子需要与邻居 rank 通信
}
```

---

## 5. 索引映射对比

### 单GPU（无DD）

```
原子索引: 0, 1, 2, 3, ..., N-1

Local Index = Global Index

例子：
local[5] → global[5]
local[100] → global[100]

无需映射表
```

### 多GPU（有DD）- 以3个GPU为例

```
全局原子: 0, 1, 2, ..., 299  (N=300)

Rank 0: local[0..99]   → global[0..99]
Rank 1: local[0..99]   → global[100..199]
Rank 2: local[0..99]   → global[200..299]

每个 rank 都从 local[0] 开始！

需要映射：cr->dd->globalAtomIndices[]
Rank 0: globalAtomIndices = [0, 1, 2, ..., 99]
Rank 1: globalAtomIndices = [100, 101, 102, ..., 199]
Rank 2: globalAtomIndices = [200, 201, 202, ..., 299]

转换：
global_index = cr->dd->globalAtomIndices[local_index]
```

---

## 6. 外部力场集成的影响

### 单GPU情况

```cpp
// 在 do_force() 中
void do_force(...) {
    // mdatoms->homenr = N (所有原子)
    
    // ⭐ 外部力场：直接访问所有原子
    if (fr->externalForceComm) {
        // 1. 坐标已经在 GPU 上（或 CPU）
        // 2. 调用外部程序计算力
        fr->externalForceComm->sendCoordinates(x_gpu, N);
        fr->externalForceComm->receiveForces(f_gpu, N);
        
        // 3. 累加到力缓冲区
        // 不需要任何索引转换或通信！
    }
}
```

✅ **优点**：
- 不需要收集全局坐标（已经有了）
- 不需要分发力（直接累加）
- 不需要索引映射
- 无 MPI 通信开销

### 多GPU情况

```cpp
// 在 do_force() 中
void do_force(...) {
    // mdatoms->homenr = N/nranks (本 rank 的原子)
    
    // ⭐ 外部力场：需要全局坐标
    if (fr->externalForceComm) {
        // ⚠️ 问题：只有本 rank 的坐标！
        
        // 方案 1: 收集全局坐标（推荐）
        if (haveDDAtomOrdering(*cr)) {
            // 1.1 收集所有 rank 的坐标到一个数组
            collectGlobalCoordinates(cr, x_local, x_global, mdatoms->homenr);
            // x_global 现在包含所有 N 个原子的坐标
            
            // 1.2 发送给外部程序（可以在 main rank 或所有 rank）
            if (DDMAIN(cr)) {
                fr->externalForceComm->sendCoordinates(x_global, N);
                fr->externalForceComm->receiveForces(f_global, N);
            }
            
            // 1.3 分发力回各个 rank
            scatterGlobalForces(cr, f_global, f_local, mdatoms->homenr);
            
            // 1.4 累加到力缓冲区
            // 使用 local index
            for (int i = 0; i < mdatoms->homenr; i++) {
                force[i] += f_local[i];
            }
        }
        
        // 方案 2: 只计算本地原子的外部力（如果外部力不需要全局信息）
        else {
            // 直接用本地坐标，用 globalAtomIndices 告诉外部程序
            fr->externalForceComm->sendPartialCoordinates(
                x_local, 
                mdatoms->homenr,
                cr->dd->globalAtomIndices);
            
            fr->externalForceComm->receivePartialForces(
                f_local, 
                mdatoms->homenr);
            
            for (int i = 0; i < mdatoms->homenr; i++) {
                force[i] += f_local[i];
            }
        }
    }
}
```

❌ **挑战**：
- **需要收集全局坐标**（如果外部力依赖全局信息）
- **需要分发力**回各个 rank
- **需要索引映射** (local ↔ global)
- **有 MPI/GPU 通信开销**

✅ **优化**：
- 如果外部力只依赖局部原子 → 不需要收集全局坐标
- 使用 GPU Direct / NVSHMEM → 减少 CPU-GPU 拷贝
- 使用共享内存 → 减少 MPI 开销

---

## 7. 是否需要索引分发？

### 回答：取决于外部力场的需求

#### 情况 A: 外部力场需要全局原子信息

**例子**：长程静电力、全局约束、集体变量

**单GPU**: ❌ **不需要分发**
- 已经有所有原子
- Local index = Global index
- 直接计算

**多GPU**: ✅ **需要分发**
1. 收集全局坐标: `x_global = collectFromAllRanks(x_local)`
2. 计算外部力: `f_global = externalForce(x_global)`
3. 分发力: `f_local = scatterToRanks(f_global)`
4. 需要索引映射: `globalAtomIndices`

#### 情况 B: 外部力场只需要局部原子信息

**例子**：局部偏置势、单原子外力

**单GPU**: ❌ **不需要分发**
- 直接计算

**多GPU**: ❌ **不需要分发**（简化版）
1. 每个 rank 独立计算自己的原子: `f_local = externalForce(x_local)`
2. 外部程序需要知道 global indices: 传递 `globalAtomIndices`
3. 不需要 MPI 通信

---

## 8. 命令行对比

### 单GPU运行

```bash
# 方式 1: 显式指定
gmx mdrun -s topol.tpr -gpu_id 0 -ntmpi 1 -ntomp 8

# 方式 2: 默认（如果只有1个GPU）
gmx mdrun -s topol.tpr

# 结果：
# - PAR(cr) = false
# - useDomainDecomposition = false
# - haveDDAtomOrdering(*cr) = false
# - mdatoms->homenr = N (全部原子)
```

### 多GPU运行

```bash
# 2个GPU
gmx mdrun -s topol.tpr -gpu_id 0,1 -ntmpi 2 -ntomp 4

# 4个GPU
gmx mdrun -s topol.tpr -gpu_id 0,1,2,3 -ntmpi 4 -ntomp 2

# 结果：
# - PAR(cr) = true
# - useDomainDecomposition = true
# - haveDDAtomOrdering(*cr) = true
# - mdatoms->homenr = N/ntmpi (每个rank)
```

---

## 9. 关键代码位置总结

| 功能 | 文件 | 行号 | 单GPU | 多GPU |
|------|------|------|-------|-------|
| **DD判断** | runner.cpp | 1125 | `false` | `true` |
| **创建DD** | runner.cpp | 1500-1530 | 跳过 | 执行 |
| **设置DD** | runner.cpp | 1587-1599 | 跳过 | 执行 |
| **初始分块** | md.cpp | 385-415 | 跳过 | 执行 `dd_partition_system` |
| **坐标Halo** | md.cpp | 1800+ | 跳过 | `dd_move_x` 或 GPU Direct |
| **力Halo** | md.cpp | 1950+ | 跳过 | `dd_move_f` 或 GPU Direct |
| **重新分块** | md.cpp | 2072-2090 | 跳过 | 执行 `dd_partition_system` |
| **分块实现** | partition.cpp | 2589 | 不调用 | 调用 |

---

## 10. 流程图对比

### 单GPU完整流程

```
main() 
  → Mdrunner::mdrunner()
     ├─ [1125] useDomainDecomposition = false
     ├─ [1530] cr->nnodes = 1, cr->dd = nullptr
     └─ [2346] simulator->run()
        → do_md()
           ├─ [385] if (haveDDAtomOrdering) → false
           ├─       else → mdAlgorithmsSetupAtomData()  ✅
           │                └─ 使用全局拓扑，state_=globalState_
           │
           └─ while (!bLastStep) {
              │
              ├─ [1574] if (bNS && haveDDAtomOrdering) → false
              │
              ├─ [1800] if (stepWork.useGpuXHalo) → false
              │         if (haveDDAtomOrdering) → false
              │         → 不执行坐标通信 ✅
              │
              ├─ [1850] do_force(mdatoms->homenr=N)  ✅
              │         └─ 计算所有N个原子的力
              │
              ├─ [1950] if (stepWork.useGpuFHalo) → false
              │         if (haveDDAtomOrdering) → false
              │         → 不执行力通信 ✅
              │
              ├─ [2000] integrator->integrate()  ✅
              │         └─ 更新所有N个原子
              │
              └─ [2072] if (bNeedRepartition && haveDDAtomOrdering) → false
                        → 不重新分块 ✅
              }
```

### 多GPU完整流程

```
main() 
  → Mdrunner::mdrunner()
     ├─ [1125] useDomainDecomposition = true  ⭐
     ├─ [1500] ddBuilder = new DomainDecompositionBuilder()  ⭐
     ├─ [1587] cr->setDD(ddBuilder->build())  ⭐
     │          └─ 创建 gmx_domdec_t，设置空间分解
     │
     └─ [2346] simulator->run()
        → do_md()
           ├─ [385] if (haveDDAtomOrdering) → true  ⭐
           │         ├─ dd_init_local_state()  ⭐
           │         └─ dd_partition_system()  ⭐⭐
           │              ├─ dd_distribute_state()
           │              │  └─ Main rank: 分发坐标到各rank
           │              │     Other ranks: 接收自己的坐标
           │              ├─ make_local_top()
           │              │  └─ 构建本地拓扑 (只有本rank的键等)
           │              └─ 设置 Halo 通信模式
           │
           └─ while (!bLastStep) {
              │
              ├─ [1574] if (bNS && haveDDAtomOrdering) → true
              │         → 可能需要重新分块判断
              │
              ├─ [2072] if (bNeedRepartition && haveDDAtomOrdering) → true  ⭐
              │         └─ dd_partition_system()  ⭐
              │              └─ 动态负载平衡，重新分配原子
              │
              ├─ [1800] if (stepWork.useGpuXHalo) → true/false
              │         ├─ true: communicateGpuHaloCoordinates()  ⭐
              │         │         └─ GPU-GPU直接通信边界坐标
              │         └─ false: dd_move_x()  ⭐
              │                   └─ MPI通信：发送/接收边界坐标
              │
              ├─ [1850] do_force(mdatoms->homenr=N/nranks)  ⭐
              │         └─ 只计算本rank的原子 + ghost atoms
              │
              ├─ [1950] if (stepWork.useGpuFHalo) → true/false
              │         ├─ true: communicateGpuHaloForces()  ⭐
              │         │         └─ GPU-GPU直接通信边界力
              │         └─ false: dd_move_f()  ⭐
              │                   └─ MPI通信：收集边界力并累加
              │
              ├─ [2000] integrator->integrate()  ⭐
              │         └─ 只更新本rank的原子
              │
              └─ 下一步
              }
```

---

## 11. 总结：关键区别

| 特性 | 单GPU | 多GPU |
|------|-------|-------|
| **PAR(cr)** | `false` | `true` |
| **useDomainDecomposition** | `false` | `true` |
| **cr->dd** | `nullptr` | 有效指针 |
| **state_** | = globalState_ | 独立的 localState |
| **mdatoms->homenr** | N (全部) | N/nranks (部分) |
| **dd_partition_system** | 不调用 | 调用（初始+定期） |
| **dd_move_x** | 不调用 | 调用（每步） |
| **dd_move_f** | 不调用 | 调用（每步） |
| **do_force 原子数** | N | N/nranks |
| **索引映射** | 不需要 | 需要 globalAtomIndices |
| **外部力-坐标** | 直接访问全部 | 需要收集 |
| **外部力-力** | 直接累加 | 需要分发或映射 |
| **通信开销** | 无 | Halo Exchange |
| **代码路径** | 简单 | 复杂（DD分支） |

---

## 12. 外部力场集成建议

### 单GPU（推荐）

```cpp
// 最简单：直接在 do_force() 中调用
void do_force(...) {
    // 标准力计算
    // ...
    
    // 外部力
    if (externalForceComm) {
        externalForceComm->computeAndAddForces(
            x,              // 所有坐标 (N)
            force,          // 力缓冲区 (N)
            mdatoms->homenr // = N
        );
    }
}
```

### 多GPU（需要全局坐标）

```cpp
// 复杂：需要收集和分发
void do_force(...) {
    // 标准力计算
    // ...
    
    // 外部力
    if (externalForceComm && haveDDAtomOrdering(*cr)) {
        // 步骤1: 收集全局坐标
        RVec* x_global = nullptr;
        if (DDMAIN(cr)) {
            x_global = new RVec[N];
        }
        collectGlobalCoordinates(cr, x, x_global, mdatoms->homenr);
        
        // 步骤2: 计算外部力 (只在 main rank)
        RVec* f_global = nullptr;
        if (DDMAIN(cr)) {
            f_global = new RVec[N];
            externalForceComm->computeForces(x_global, f_global, N);
        }
        
        // 步骤3: 分发力
        RVec* f_local = new RVec[mdatoms->homenr];
        scatterGlobalForces(cr, f_global, f_local, mdatoms->homenr);
        
        // 步骤4: 累加
        for (int i = 0; i < mdatoms->homenr; i++) {
            force[i] += f_local[i];
        }
        
        // 清理
        delete[] f_local;
        if (DDMAIN(cr)) {
            delete[] x_global;
            delete[] f_global;
        }
    }
}
```

**结论**：
- ✅ **单GPU不需要索引分发** - 代码最简单
- ⚠️ **多GPU需要坐标收集和力分发** - 如果外部力依赖全局信息
- ✅ **多GPU不需要分发** - 如果外部力只依赖局部信息（罕见）
