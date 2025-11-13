# GROMACS 模拟器选择机制

## 关键位置总结

GROMACS 在运行时会选择使用 **LegacySimulator** 还是 **ModularSimulator**。这个决策发生在以下位置：

---

## 1. 判断位置：`runner.cpp` (第 1087 行)

```cpp
// src/gromacs/mdrun/runner.cpp, line 1087
const bool useModularSimulator = checkUseModularSimulator(false,
                                                          inputrec.get(),
                                                          doRerun,
                                                          mtop,
                                                          ms,
                                                          replExParams,
                                                          nullptr,
                                                          doEssentialDynamics,
                                                          membedHolder.doMembed(),
                                                          updateTarget == TaskTarget::Gpu);
```

**参数说明**:
- `false`: exitOnFailure (不兼容时不退出，只返回 false)
- `inputrec`: 输入参数（积分器类型、压力控制、温度控制等）
- `doRerun`: 是否是 rerun 模式
- `mtop`: 全局拓扑（用于检查虚拟位点、约束等）
- `ms`: 多模拟设置
- `replExParams`: 副本交换参数
- `nullptr`: force calculation data (可选)
- `doEssentialDynamics`: 是否使用 Essential Dynamics
- `membedHolder.doMembed()`: 是否使用膜嵌入
- `updateTarget == TaskTarget::Gpu`: 是否在 GPU 上更新

---

## 2. 判断函数：`checkUseModularSimulator()`

**定义位置**: `src/gromacs/modularsimulator/modularsimulator.h` (第 139 行)

```cpp
template<typename... Ts>
auto checkUseModularSimulator(Ts&&... args)
        -> decltype(ModularSimulator::isInputCompatible(std::forward<Ts>(args)...))
{
    return ModularSimulator::isInputCompatible(std::forward<Ts>(args)...)
           && getenv("GMX_DISABLE_MODULAR_SIMULATOR") == nullptr;
}
```

**关键点**:
- 调用 `ModularSimulator::isInputCompatible()` 检查兼容性
- 检查环境变量 `GMX_DISABLE_MODULAR_SIMULATOR` 是否设置
  - 如果设置了这个变量，强制使用 LegacySimulator

---

## 3. 兼容性检查：`ModularSimulator::isInputCompatible()`

**定义位置**: `src/gromacs/modularsimulator/modularsimulator.cpp` (第 363 行)

### 环境变量控制

```cpp
// 强制使用 ModularSimulator (即使对不支持的功能)
const auto modularSimulatorExplicitlyTurnedOn = 
    (getenv("GMX_USE_MODULAR_SIMULATOR") != nullptr);

// 强制禁用 ModularSimulator
const auto modularSimulatorExplicitlyTurnedOff = 
    (getenv("GMX_DISABLE_MODULAR_SIMULATOR") != nullptr);
```

### 支持的功能（ModularSimulator 可用）

✅ **积分器**:
- `md-vv` (Velocity Verlet) - **默认使用 ModularSimulator**
- `md` (Leap-Frog) - 需要设置 `GMX_USE_MODULAR_SIMULATOR=1`

✅ **压力控制**:
- Berendsen
- C-rescale
- Parrinello-Rahman (仅 md-vv)
- No (NVE/NVT)

✅ **温度控制**:
- Berendsen
- v-rescale
- Nose-Hoover
- No

✅ **其他**:
- 标准 MD 模拟
- 周期性边界条件
- 领域分解 (Domain Decomposition)
- GPU 非键力计算
- GPU PME

### 不支持的功能（强制使用 LegacySimulator）

❌ **积分器限制**:
```cpp
// 只支持 MD 和 VV
inputrec->eI == IntegrationAlgorithm::MD || inputrec->eI == IntegrationAlgorithm::VV
```

❌ **以下功能不支持**:
```cpp
// Multiple Time Stepping
!inputrec->useMts

// Rerun 模式
!doRerun

// 加速度/外力
!inputrec->useConstantAcceleration && inputrec->cos_accel == 0.0

// 冻结组
!inputrecFrozenAtoms(inputrec)

// 盒子形变
inputrec->deform[...] == 0.0  // 所有分量都为 0

// 虚拟位点
gmx_mtop_interaction_count(globalTopology, IF_VSITE) == 0

// AWH (Adaptive Biasing Force)
!inputrec->bDoAwh

// 距离约束
gmx_mtop_ftype_count(globalTopology, F_DISRES) == 0

// 取向约束
gmx_mtop_ftype_count(globalTopology, F_ORIRES) == 0

// 多模拟
ms == nullptr

// 副本交换
replExParams.exchangeInterval == 0

// 模拟退火
!doSimulatedAnnealing(*inputrec)

// 模拟升温
!inputrec->bSimTemp

// Essential Dynamics
!doEssentialDynamics

// 离子/水交换
inputrec->eSwapCoords == SwapType::No

// 交互式 MD
!inputrec->bIMD

// 膜嵌入
!doMembed

// GPU 更新
!useGpuForUpdate

// 无邻居列表更新
inputrec->nstlist != 0

// FAH Core
!GMX_FAHCORE
```

---

## 4. 实际创建模拟器：`SimulatorBuilder::build()`

**位置**: `src/gromacs/mdrun/simulatorbuilder.cpp` (第 72 行)

```cpp
std::unique_ptr<ISimulator> SimulatorBuilder::build(bool useModularSimulator)
{
    // ... 参数验证 ...
    
    if (useModularSimulator)
    {
        // ⭐ 创建 ModularSimulator
        return std::unique_ptr<ModularSimulator>(
            new ModularSimulator(
                std::make_unique<LegacySimulatorData>(...),
                std::move(modularSimulatorCheckpointData_)
            )
        );
    }
    
    // ⭐ 创建 LegacySimulator (默认)
    return std::unique_ptr<LegacySimulator>(
        new LegacySimulator(...)
    );
}
```

---

## 5. 使用模拟器：`runner.cpp` (第 2346 行)

```cpp
// 构建模拟器
auto simulator = simulatorBuilder.build(useModularSimulator);

// 运行模拟
simulator->run();
```

**多态调用**:
- 如果 `useModularSimulator == true`: 调用 `ModularSimulator::run()`
- 如果 `useModularSimulator == false`: 调用 `LegacySimulator::run()`

---

## 6. 完整决策流程

```
1. Mdrunner::mdrunner()
   |
   ├─> checkUseModularSimulator(...)
   |    |
   |    ├─> 检查环境变量 GMX_DISABLE_MODULAR_SIMULATOR
   |    |    └─> 如果设置 → return false (使用 LegacySimulator)
   |    |
   |    └─> ModularSimulator::isInputCompatible(...)
   |         |
   |         ├─> 检查积分器类型 (MD 或 VV)
   |         ├─> 检查是否有不支持的功能
   |         ├─> 检查环境变量 GMX_USE_MODULAR_SIMULATOR
   |         └─> return true/false
   |
   ├─> 如果 useModularSimulator == true:
   |    └─> simulatorBuilder.build(true)
   |         └─> 创建 ModularSimulator
   |              └─> simulator->run()
   |                   └─> ModularSimulator::run()
   |
   └─> 如果 useModularSimulator == false:
        └─> simulatorBuilder.build(false)
             └─> 创建 LegacySimulator
                  └─> simulator->run()
                       └─> LegacySimulator::run()
                            └─> do_md() / do_steep() / do_cg() / ...
```

---

## 7. 如何强制选择模拟器

### 方法 1: 环境变量

```bash
# 强制使用 ModularSimulator (即使是 md 积分器)
export GMX_USE_MODULAR_SIMULATOR=1
gmx mdrun -s topol.tpr

# 强制禁用 ModularSimulator (使用 LegacySimulator)
export GMX_DISABLE_MODULAR_SIMULATOR=1
gmx mdrun -s topol.tpr
```

### 方法 2: 选择积分器

在 `.mdp` 文件中:

```bash
# 使用 md-vv 积分器 → 自动使用 ModularSimulator
integrator = md-vv

# 使用 md (leap-frog) 积分器 → 默认使用 LegacySimulator
integrator = md
```

---

## 8. 两种模拟器的区别

| 特性 | LegacySimulator | ModularSimulator |
|------|-----------------|------------------|
| **实现方式** | 单体函数 (do_md) | 模块化设计 |
| **支持的积分器** | 所有 (MD, VV, steep, cg, etc.) | 仅 MD 和 VV |
| **特殊功能** | 全部支持 | 受限 |
| **GPU 更新** | ✅ 支持 | ❌ 不支持 |
| **虚拟位点** | ✅ 支持 | ❌ 不支持 |
| **约束** | ✅ 支持 | ❌ 不支持 (某些类型) |
| **代码结构** | 紧密耦合 | 松散耦合，易扩展 |
| **入口函数** | `do_md()` in md.cpp | `ModularSimulator::run()` |

---

## 9. 关键代码位置总结

| 功能 | 文件 | 行号 |
|------|------|------|
| **判断使用哪个模拟器** | `runner.cpp` | 1087 |
| **兼容性检查函数** | `modularsimulator.cpp` | 363-520 |
| **创建模拟器** | `simulatorbuilder.cpp` | 72-217 |
| **运行模拟器** | `runner.cpp` | 2346-2347 |
| **LegacySimulator::run()** | `legacysimulator.cpp` | 60-113 |
| **ModularSimulator::run()** | `modularsimulator.cpp` | 78-360 |
| **do_md() 入口** | `md.cpp` | 187 |

---

## 10. 调试技巧

如果不确定使用了哪个模拟器，可以查看日志输出或使用以下方法：

```bash
# 方法 1: 设置环境变量强制选择
export GMX_USE_MODULAR_SIMULATOR=1
gmx mdrun -s topol.tpr -v

# 方法 2: 查看日志
# LegacySimulator 会输出: "Using legacy simulator"
# ModularSimulator 会输出: "Using modular simulator"

# 方法 3: GDB 调试
gdb --args gmx mdrun -s topol.tpr
(gdb) break ModularSimulator::run
(gdb) break LegacySimulator::run
(gdb) run
# 看哪个断点被触发
```

---

## 总结

**默认行为**:
- `md-vv` 积分器 → **ModularSimulator** (除非设置了 `GMX_DISABLE_MODULAR_SIMULATOR`)
- `md` 积分器 → **LegacySimulator** (除非设置了 `GMX_USE_MODULAR_SIMULATOR`)
- 其他积分器 → **LegacySimulator**
- 有特殊功能（虚拟位点、约束、GPU更新等）→ **LegacySimulator**

**判断位置**: `runner.cpp:1087` → `checkUseModularSimulator()` → `ModularSimulator::isInputCompatible()`

**创建位置**: `simulatorbuilder.cpp:72` → `SimulatorBuilder::build(useModularSimulator)`

**运行位置**: `runner.cpp:2346` → `simulator->run()`
