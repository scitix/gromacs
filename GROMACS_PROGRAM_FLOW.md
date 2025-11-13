# GROMACS 程序执行流程完整解析

## 1. 程序入口点

### **主入口**: `src/programs/mdrun_main.cpp`

```cpp
int main(int argc, char* argv[])
{
    return gmx::CommandLineModuleManager::runAsMainCMainWithSettings(
            argc, argv, &gmx::gmx_mdrun, &initSettingsNoNice);
}
```

**调用链**:
```
main()
  └─> CommandLineModuleManager::runAsMainCMainWithSettings()
      └─> gmx_mdrun()  // src/gromacs/mdrun/mdrun.cpp
          └─> Mdrunner::mdrunner()  // src/gromacs/mdrun/runner.cpp
              └─> Mdrunner::run()
                  └─> LegacySimulator 创建
                      └─> LegacySimulator::run()  // src/gromacs/mdrun/legacysimulator.cpp
                          └─> do_md()  // src/gromacs/mdrun/md.cpp ⬅️ 这里！
```

---

## 2. GPU ID 命令行参数处理

### **A. 命令行选项定义**

**文件**: `src/gromacs/mdrun/legacymdrunoptions.cpp`

```cpp
// 第 119 行 - 检查环境变量
const char* env = getenv("GMX_GPU_ID");
if (env != nullptr)
{
    if (!hw_opt.userGpuTaskAssignment.empty())
    {
        gmx_fatal(FARGS, "GMX_GPU_ID and -gpu_id can not be used at the same time");
    }
    hw_opt.userGpuTaskAssignment = env;
}

// 第 141 行 - 检查冲突
if (!hw_opt.userGpuTaskAssignment.empty() && !hw_opt.gpuIdsAvailable.empty())
{
    gmx_fatal(FARGS, "-gpu_id and -gputasks cannot be used at the same time");
}
```

### **B. GPU ID 解析**

**文件**: `src/gromacs/mdrun/runner.cpp` (第 899-902 行)

```cpp
std::vector<int> userGpuTaskAssignment;
try
{
    // 解析用户指定的 GPU ID 字符串 (如 "0,1,3" 或 "013")
    userGpuTaskAssignment = parseUserTaskAssignmentString(hw_opt.userGpuTaskAssignment);
}
GMX_CATCH_ALL_AND_EXIT_WITH_FATAL_ERROR
```

**解析函数**: `src/gromacs/taskassignment/usergpuids.cpp`

```cpp
// 第 79 行
std::vector<int> parseGpuDeviceIdentifierList(const std::string& gpuIdString)
{
    // 支持两种格式:
    // 1. 逗号分隔: "0,1,3"
    // 2. 连续数字: "013"
    
    auto foundCommaDelimiters = gpuIdString.find(',') != std::string::npos;
    
    if (foundCommaDelimiters) {
        // 解析 "0,1,3" 格式
        std::istringstream ss(gpuIdString);
        std::string token;
        while (std::getline(ss, token, ',')) {
            gpuIds.push_back(std::stoi(token));
        }
    } else {
        // 解析 "013" 格式
        for (const auto& c : gpuIdString) {
            gpuIds.push_back(c - '0');
        }
    }
    
    return gpuIds;
}
```

### **C. GPU 分配给 MPI Rank**

**文件**: `src/gromacs/mdrun/runner.cpp` (第 986-996 行)

```cpp
// 构建 GPU 任务分配
gpuTaskAssignments = buildTaskAssignment(
        mdlog,
        cr,
        ms,
        hwinfo_,
        *inputrec,
        userGpuTaskAssignment,  // ⬅️ 用户指定的 GPU IDs
        availableDevices,
        ...);
```

**关键数据结构**: `GpuTaskAssignment`
```cpp
struct GpuTaskAssignment {
    // 每个 MPI rank 对应的 GPU 设备 ID
    std::vector<int> deviceIdsPerRank;
    
    // 任务类型 -> 设备 ID 的映射
    std::map<GpuTask, int> taskDeviceMap;
};
```

---

## 3. 体系分块 (Domain Decomposition)

### **A. 初始分块**

**位置**: `src/gromacs/mdrun/md.cpp` (第 389-423 行)

```cpp
void do_md() {
    // ...
    
    if (haveDDAtomOrdering(*cr_)) {
        // ⭐ 初始化 Domain Decomposition
        dd_init_local_state(*cr_->dd, stateGlobal_, state_);
        
        // ⭐ 第一次分块系统
        dd_partition_system(
            fplog_,
            mdLog_,
            ir->init_step,
            cr_,
            TRUE,                  // bMainState = true (主 rank 有全局状态)
            stateGlobal_,          // 全局状态 (只在 main rank)
            topGlobal_,            // 全局拓扑
            *ir,
            mdModulesNotifiers_,
            imdSession_,
            pullWork_,
            state_,                // 本地状态 (输出)
            &f,                    // 本地力缓冲区
            mdAtoms_,              // 本地原子数据
            top_,                  // 本地拓扑
            fr_,
            virtualSites_,
            constr_,
            nrnb_,
            nullptr,
            FALSE);
        
        upd.updateAfterPartition(state_->numAtoms(), md->cFREEZE, md->cTC, md->cACC);
        fr_->longRangeNonbondeds->updateAfterPartition(*md);
    }
}
```

### **B. 分块实现**

**文件**: `src/gromacs/domdec/partition.cpp` (第 2589 行)

```cpp
void dd_partition_system(
    FILE*                fplog,
    const gmx::MDLogger& mdlog,
    int64_t              step,
    const t_commrec*     cr,
    bool                 bMainState,      // main rank 是否有全局状态
    t_state*             state_global,    // 全局状态 (只在 main rank 有效)
    const gmx_mtop_t&    top_global,      // 全局拓扑
    const t_inputrec&    inputrec,
    ...
    t_state*             state_local,     // 输出：本地状态
    gmx::ForceBuffers*   f,              // 输出：本地力缓冲区
    gmx::MDAtoms*        mdAtoms,        // 输出：本地原子数据
    gmx_localtop_t*      top_local,      // 输出：本地拓扑
    ...
)
{
    gmx_domdec_t* dd = cr->dd;
    
    // ⭐ 步骤 1: 确定盒子尺寸变化
    bool bBoxChanged = (bMainState || inputrecDeform(&inputrec));
    
    // ⭐ 步骤 2: 动态负载平衡决策
    bool bDoDLB = shouldDoLoadBalancing(...);
    
    // ⭐ 步骤 3: 如果需要，收集全局状态
    if (bBoxChanged || bDoDLB) {
        dd_collect_state(dd, state_local, state_global);
    }
    
    // ⭐ 步骤 4: 计算新的域分解
    dd_setup_dlb_resource_sharing(...);
    
    // ⭐ 步骤 5: 分发坐标
    dd_distribute_state(dd, state_global, state_local, ...);
    
    // ⭐ 步骤 6: 更新本地拓扑
    make_local_top(dd, top_global, top_local, ...);
    
    // ⭐ 步骤 7: 设置原子数据
    dd_make_local_atoms(...);
}
```

### **C. 坐标分发的核心逻辑**

```cpp
// 伪代码
void dd_distribute_state(gmx_domdec_t* dd, 
                         t_state*      state_global,  // main rank
                         t_state*      state_local)   // all ranks
{
    if (DDMAIN(dd)) {
        // ⭐ Main rank: 将全局坐标分片
        for (int rank = 0; rank < dd->nnodes; rank++) {
            // 计算这个 rank 负责的原子范围
            int atomStart = dd->atomRanges[rank].start;
            int atomEnd   = dd->atomRanges[rank].end;
            
            // 提取对应的坐标
            auto coordsForRank = state_global->x[atomStart:atomEnd];
            
            if (rank == dd->rank) {
                // 本地拷贝
                state_local->x = coordsForRank;
            } else {
                // MPI 发送
                MPI_Send(coordsForRank.data(), ..., rank, ...);
            }
        }
    } else {
        // ⭐ 其他 ranks: 接收自己的坐标
        MPI_Recv(state_local->x.data(), ..., DDMAINRANK(dd), ...);
    }
    
    // 更新本地原子数
    state_local->numAtoms = dd->numHomeAtoms;
}
```

---

## 4. 力的分发

### **关键点：力不需要分发！**

力是**分布式计算**的，每个 rank 只计算并存储自己负责的原子的力。

### **A. 力计算流程**

```cpp
// do_md() 主循环中
while (!bLastStep) {
    // ...
    
    // ⭐ 步骤 1: 坐标 Halo Exchange (发送边界坐标给邻居)
    if (stepWork.useGpuXHalo) {
        communicateGpuHaloCoordinates(*cr, box, localXReadyOnDevice);
    } else {
        dd_move_x(cr->dd, box, x.unpaddedArrayRef(), wcycle);
    }
    
    // ⭐ 步骤 2: 每个 rank 计算力 (只计算自己的原子)
    do_force(...);  // 计算 Local + NonLocal 力
    
    // ⭐ 步骤 3: 力 Halo Exchange (从邻居收回力)
    if (stepWork.useGpuFHalo) {
        communicateGpuHaloForces(*cr, ...);
    } else {
        dd_move_f(cr->dd, &forceBuffer, wcycle);
    }
    
    // ⭐ 步骤 4: 积分 (每个 rank 独立)
    integrator->integrate(...);  // 或 upd.update_coords(...)
}
```

### **B. 力通信的详细逻辑**

```
假设 3 个 MPI ranks，原子分布：
Rank 0: 原子 0-99     (+ ghost 95-104 from Rank 1)
Rank 1: 原子 100-199  (+ ghost 0-4 from Rank 0, 195-204 from Rank 2)
Rank 2: 原子 200-299  (+ ghost 100-104 from Rank 1)

力计算流程：

1. 坐标 Halo Exchange (dd_move_x):
   Rank 0 发送 [95-99] → Rank 1
   Rank 1 发送 [0-4] → Rank 0, [195-199] → Rank 2
   Rank 2 发送 [100-104] → Rank 1

2. 力计算 (do_force):
   每个 rank 计算:
   - Local 力：自己的 home 原子
   - NonLocal 力：来自 ghost 原子的贡献
   
   Rank 0: 
     - 计算原子 0-99 的力 (Local)
     - 计算原子 95-104 与 0-99 的相互作用 (NonLocal)
       → 原子 95-99 的力 (应该属于 Rank 1)
   
   Rank 1:
     - 计算原子 100-199 的力 (Local)
     - 计算 NonLocal 力
       → 原子 0-4 的力 (应该属于 Rank 0)
       → 原子 195-199 的力 (应该属于 Rank 2)

3. 力 Halo Exchange (dd_move_f):
   将 NonLocal 力发回其 home rank 并累加
   
   Rank 0 收到 Rank 1 的 原子 0-4 的力 → 累加到 f[0-4]
   Rank 1 收到 Rank 0 的 原子 95-99 的力 → 累加到 f[95-99]
   Rank 1 收到 Rank 2 的 原子 100-104 的力 → 累加到 f[100-104]
   Rank 2 收到 Rank 1 的 原子 195-199 的力 → 累加到 f[195-199]
```

### **C. 力通信代码**

**文件**: `src/gromacs/domdec/domdec.cpp`

```cpp
void dd_move_f(gmx_domdec_t* dd, gmx::ForceWithShiftForces* forceWithShiftForces, gmx_wallcycle* wcycle)
{
    wallcycle_start(wcycle, WallCycleCounter::DdMoveF);
    
    auto force = forceWithShiftForces->force();
    
    // ⭐ 从 NonLocal 区域接收力并累加到 Local
    dd_move_f_comm(dd, force, comm->forceRecvBuffer);
    
    // 累加
    for (int i = 0; i < dd->numHomeAtoms; i++) {
        force[i] += comm->forceRecvBuffer[i];
    }
    
    wallcycle_stop(wcycle, WallCycleCounter::DdMoveF);
}
```

---

## 5. 外部力场的集成位置

基于以上分析，外部力场的集成位置：

### **方案 A: 在 `do_force()` 中**（推荐）

```cpp
void do_force(...) {
    // ...
    
    // 标准力计算
    do_nb_verlet(...);
    calc_listed_forces(...);
    computeSpecialForces(...);
    
    // ⭐ 添加外部力
    if (fr->externalForceComm && stepWork.computeNonbondedForces) {
        // 1. 收集全局坐标 (如果需要)
        if (haveDDAtomOrdering(*cr)) {
            collectGlobalCoordinates(cr, x, d_globalX, mdatoms->homenr);
        }
        
        // 2. 通过共享内存发送给外部程序
        fr->externalForceComm->sendCoordinates(d_globalX);
        
        // 3. 接收力（只接收本 rank 的原子的力）
        fr->externalForceComm->receivePartialForces(
            force,                      // 累加到这里
            mdatoms->homenr,           // 本地原子数
            cr->dd->globalAtomIndices); // 全局索引映射
    }
    
    // ...
}
```

### **方案 B: 在 `dd_partition_system()` 中**

如果外部力场需要在分块后立即知道新的原子分布：

```cpp
void dd_partition_system(...) {
    // ...
    
    // 分发坐标
    dd_distribute_state(dd, state_global, state_local);
    
    // ⭐ 通知外部力场新的分块信息
    if (externalForceComm) {
        externalForceComm->updateDomainDecomposition(
            dd->rank,
            dd->numHomeAtoms,
            dd->globalAtomIndices);
    }
}
```

---

## 6. 关键数据结构

### **A. 通信器 (`t_commrec`)**

```cpp
struct t_commrec {
    int            nodeid;           // 本 rank 的 ID
    int            nnodes;           // 总 rank 数
    MPI_Comm       mpi_comm_mygroup; // MPI 通信器
    gmx_domdec_t*  dd;              // Domain Decomposition 数据
};
```

### **B. Domain Decomposition (`gmx_domdec_t`)**

```cpp
struct gmx_domdec_t {
    int    rank;              // DD 中的 rank
    int    nnodes;            // DD 节点数
    int    numHomeAtoms;      // 本地原子数 (homenr)
    
    // 本地原子 → 全局原子的索引映射
    std::vector<int> globalAtomIndices;
    
    // 原子分布范围
    struct {
        int start;  // 全局起始索引
        int end;    // 全局结束索引
    } atomRanges[nnodes];
};
```

---

## 7. 完整调用链总结

```
main()
  ├─> gmx_mdrun()
  │    └─> Mdrunner::mdrunner()
  │         ├─> 解析 GPU IDs (parseUserTaskAssignmentString)
  │         ├─> 构建 GPU 任务分配 (buildTaskAssignment)
  │         └─> Mdrunner::run()
  │              └─> LegacySimulator::run()
  │                   └─> do_md()
  │                        │
  │                        ├─> 初始化阶段:
  │                        │    └─> dd_partition_system()  [第一次分块]
  │                        │         ├─> dd_distribute_state()  [分发坐标]
  │                        │         └─> make_local_top()       [构建本地拓扑]
  │                        │
  │                        └─> MD 主循环:
  │                             │
  │                             ├─> [邻居搜索步]
  │                             │    └─> dd_partition_system()  [重新分块]
  │                             │
  │                             ├─> dd_move_x()  [坐标 Halo Exchange]
  │                             │
  │                             ├─> do_force()   [力计算]
  │                             │    ├─> do_nb_verlet()  [非键力]
  │                             │    ├─> calc_listed_forces()  [键合力]
  │                             │    └─> computeSpecialForces()
  │                             │         └─> forceProviders->calculateForces()
  │                             │              └─> ⭐ 外部力可以在这里
  │                             │
  │                             ├─> dd_move_f()  [力 Halo Exchange]
  │                             │
  │                             └─> integrator->integrate()  [积分]
  │                                  或 upd.update_coords()
  │
  └─> 结束
```

---

## 8. 关键点回答

| 问题 | 答案 |
|------|------|
| **`do_md()` 在哪里调用？** | `LegacySimulator::run()` → `do_md()` |
| **程序入口？** | `src/programs/mdrun_main.cpp::main()` |
| **`-gpu_id` 参数？** | 解析在 `runner.cpp::parseUserTaskAssignmentString()` |
| **GPU 分配给 rank？** | `buildTaskAssignment()` → `gpuTaskAssignments` |
| **体系分块在哪里？** | `dd_partition_system()` (初始 + 邻居搜索步) |
| **坐标分发？** | `dd_distribute_state()` 在 `dd_partition_system()` 中 |
| **需要分发力吗？** | **不需要分发**，每个 rank 独立计算自己的力 |
| **力的通信？** | Halo Exchange: `dd_move_f()` 收集边界力 |

---

## 9. 外部力场集成总结

**推荐方案**：

1. **全局坐标收集**：在 `do_force()` 开始时
2. **发送坐标**：通过共享内存/CUDA IPC 给外部程序
3. **接收力**：只接收本 rank 的原子的力
4. **累加力**：在 `do_force()` 结束前累加到 force buffer

**关键数据**：
- 本地原子数：`mdatoms->homenr`
- 全局索引映射：`cr->dd->globalAtomIndices`
- 力缓冲区：`forceView->forceWithPadding().unpaddedArrayRef()`
