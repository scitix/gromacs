# GROMACS 与 QM 软件（CP2K、Gaussian等）的集成机制

## 概述

GROMACS 支持两种主要的 QM/MM (Quantum Mechanics / Molecular Mechanics) 集成方式：

1. **CP2K 集成** (通过 libcp2k) - 直接链接库集成
2. **MiMiC 集成** - 通过 MPI 通信的客户端-服务器架构

---

## 1. CP2K 集成方式（ForceProvider 模式）

### 1.1 架构设计

**核心思想**：CP2K 作为动态链接库 (`libcp2k`) 直接嵌入到 GROMACS 中。

```
GROMACS MD Loop
  └─> do_force()
      └─> computeSpecialForces()
          └─> ForceProviders::calculateForces()
              └─> QMMMForceProvider::calculateForces()  ⬅️ 这里调用 CP2K
                  ├─> cp2k_set_positions()         [发送坐标]
                  ├─> cp2k_set_cell()              [发送盒子]
                  ├─> cp2k_calc_energy_force()     [CP2K 计算]
                  ├─> cp2k_get_potential_energy()  [获取能量]
                  └─> cp2k_get_forces()            [获取力]
```

### 1.2 关键代码位置

#### A. ForceProvider 接口

**文件**: `src/gromacs/applied_forces/qmmm/qmmmforceprovider.h`

```cpp
class QMMMForceProvider final : public IForceProvider
{
public:
    QMMMForceProvider(const QMMMParameters& parameters,
                      const LocalAtomSet&   localQMAtomSet,
                      const LocalAtomSet&   localMMAtomSet,
                      PbcType               pbcType,
                      const MDLogger&       logger);
    
    ~QMMMForceProvider();  // 销毁 CP2K 环境
    
    // ⭐ 核心：计算 QM/MM 力
    void calculateForces(const ForceProviderInput& fInput, 
                         ForceProviderOutput* fOutput) override;

private:
    void initCP2KForceEnvironment(const t_commrec& cr);
    
    // CP2K 力环境句柄
    force_env_t force_env_ = -1;
    
    const LocalAtomSet& qmAtoms_;  // QM 原子集
    const LocalAtomSet& mmAtoms_;  // MM 原子集
};
```

#### B. CP2K 初始化

**文件**: `src/gromacs/applied_forces/qmmm/qmmmforceprovider.cpp`

```cpp
void QMMMForceProvider::initCP2KForceEnvironment(const t_commrec& cr)
{
    // 1. 准备 CP2K 输入文件
    const std::string cp2kInputName  = parameters_.qmFileNameBase_ + ".inp";
    const std::string cp2kPdbName    = parameters_.qmFileNameBase_ + ".pdb";
    const std::string cp2kOutputName = parameters_.qmFileNameBase_ + ".out";
    
    // 2. 写入 CP2K 输入文件和 PDB（点电荷）
    if (MAIN(&cr)) {
        writeStringToFile(cp2kInputName, 
                         formatString(parameters_.qmInput_.c_str(), 
                                    cp2kPdbName.c_str()));
        writeStringToFile(cp2kPdbName, parameters_.qmPdb_);
    }
    
    // 3. 初始化 CP2K
    if (GMX_LIB_MPI) {
        // ⭐ 有外部 MPI 库
        cp2k_init_without_mpi();  // CP2K 不调用 MPI_Init()
        cp2k_create_force_env_comm(&force_env_, 
                                   cp2kInputName.c_str(), 
                                   cp2kOutputName.c_str(), 
                                   MPI_Comm_c2f(cr.mpi_comm_mysim));
    } else {
        // ⭐ Thread-MPI 或无 MPI
        if (cr.nnodes > 1) {
            GMX_THROW(NotImplementedError(
                "CP2K with thread-MPI requires -ntmpi 1"));
        }
        cp2k_init();
        cp2k_create_force_env(&force_env_, 
                             cp2kInputName.c_str(), 
                             cp2kOutputName.c_str());
    }
}
```

#### C. 力计算主循环

**文件**: `src/gromacs/applied_forces/qmmm/qmmmforceprovider.cpp`

```cpp
void QMMMForceProvider::calculateForces(const ForceProviderInput& fInput, 
                                        ForceProviderOutput* fOutput)
{
    // 1. 第一次调用时初始化 CP2K
    if (!isCp2kLibraryInitialized_) {
        initCP2KForceEnvironment(fInput.cr_);
    }
    
    // 2. 收集全局坐标（如果使用 Domain Decomposition）
    size_t numAtoms = qmAtoms_.numAtomsGlobal() + mmAtoms_.numAtomsGlobal();
    std::vector<RVec> x(numAtoms, RVec({0.0, 0.0, 0.0}));
    
    // 填充 QM 原子坐标
    for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
        x[qmAtoms_.globalIndex()[qmAtoms_.collectiveIndex()[i]]] = 
            fInput.x_[qmAtoms_.localIndex()[i]] + parameters_.qmTrans_;
    }
    
    // 填充 MM 原子坐标
    for (size_t i = 0; i < mmAtoms_.numAtomsLocal(); i++) {
        x[mmAtoms_.globalIndex()[mmAtoms_.collectiveIndex()[i]]] = 
            fInput.x_[mmAtoms_.localIndex()[i]] + parameters_.qmTrans_;
    }
    
    // ⭐ 如果使用 DD，通过 MPI 收集全局坐标
    if (havePPDomainDecomposition(&fInput.cr_)) {
        gmx_sum(3 * numAtoms, x.data()->as_vec(), &fInput.cr_);
    }
    
    // 3. 转换单位：nm → Bohr
    std::vector<double> x_d(3 * numAtoms, 0.0);
    for (size_t i = 0; i < numAtoms; i++) {
        x_d[3*i]   = static_cast<double>(x[i][XX] / c_bohr2Nm);
        x_d[3*i+1] = static_cast<double>(x[i][YY] / c_bohr2Nm);
        x_d[3*i+2] = static_cast<double>(x[i][ZZ] / c_bohr2Nm);
    }
    
    // 转换盒子：nm → Bohr
    std::vector<double> box_d(9);
    for (size_t i = 0; i < DIM; i++) {
        box_d[3*i]   = static_cast<double>(box_[0][i] / c_bohr2Nm);
        box_d[3*i+1] = static_cast<double>(box_[1][i] / c_bohr2Nm);
        box_d[3*i+2] = static_cast<double>(box_[2][i] / c_bohr2Nm);
    }
    
    // 4. ⭐⭐ 调用 CP2K 计算
    cp2k_set_positions(force_env_, x_d.data(), 3 * numAtoms);
    cp2k_set_cell(force_env_, box_d.data());
    cp2k_calc_energy_force(force_env_);  // 执行 DFT 计算
    
    // 5. 获取能量（只在 main rank）
    if (MAIN(&fInput.cr_)) {
        double qmEner = 0.0;
        cp2k_get_potential_energy(force_env_, &qmEner);
        fOutput->enerd_.term[F_EQM] += 
            qmEner * c_hartree2Kj * c_avogadro;  // Hartree → kJ/mol
    }
    
    // 6. 获取力并转换单位：Hartree/Bohr → kJ/mol/nm
    std::vector<double> cp2kForce(3 * numAtoms, 0.0);
    cp2k_get_forces(force_env_, cp2kForce.data(), 3 * numAtoms);
    
    // 7. 只填充本地原子的力
    for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
        int globalIdx = qmAtoms_.globalIndex()[qmAtoms_.collectiveIndex()[i]];
        int localIdx  = qmAtoms_.localIndex()[i];
        
        fOutput->forceWithVirial_.force_[localIdx][XX] += 
            static_cast<real>(cp2kForce[3*globalIdx]) * c_hartreeBohr2Md;
        fOutput->forceWithVirial_.force_[localIdx][YY] += 
            static_cast<real>(cp2kForce[3*globalIdx+1]) * c_hartreeBohr2Md;
        fOutput->forceWithVirial_.force_[localIdx][ZZ] += 
            static_cast<real>(cp2kForce[3*globalIdx+2]) * c_hartreeBohr2Md;
    }
    
    // MM 原子同理
    for (size_t i = 0; i < mmAtoms_.numAtomsLocal(); i++) {
        int globalIdx = mmAtoms_.globalIndex()[mmAtoms_.collectiveIndex()[i]];
        int localIdx  = mmAtoms_.localIndex()[i];
        
        fOutput->forceWithVirial_.force_[localIdx][XX] += 
            static_cast<real>(cp2kForce[3*globalIdx]) * c_hartreeBohr2Md;
        fOutput->forceWithVirial_.force_[localIdx][YY] += 
            static_cast<real>(cp2kForce[3*globalIdx+1]) * c_hartreeBohr2Md;
        fOutput->forceWithVirial_.force_[localIdx][ZZ] += 
            static_cast<real>(cp2kForce[3*globalIdx+2]) * c_hartreeBohr2Md;
    }
}
```

### 1.3 集成到 GROMACS 流程

**文件**: `src/gromacs/mdlib/sim_util.cpp` (do_force 函数)

```cpp
void do_force(...)
{
    // ... 标准力计算 ...
    
    // ⭐ 调用所有 ForceProviders（包括 QMMMForceProvider）
    computeSpecialForces(fpLog,
                        cr,
                        inputrec,
                        awh,
                        enforcedRotation,
                        imdSession,
                        pull_work,
                        step,
                        t,
                        wallCycleCounters,
                        &forceProviderInput,
                        forceProviderOutput,
                        haveDDAtomOrdering(*cr),
                        simulationWork);
    
    // ... 其余处理 ...
}
```

**文件**: `src/gromacs/mdlib/force.cpp` (computeSpecialForces)

```cpp
void computeSpecialForces(...)
{
    // ...
    
    // ⭐ 调用所有注册的 ForceProviders
    forceProviders.calculateForces(forceProviderInput, forceProviderOutput);
    // 这里会调用 QMMMForceProvider::calculateForces()
}
```

### 1.4 单GPU vs 多GPU 的处理

#### 单GPU（无 DD）

```cpp
// calculateForces() 中
size_t numAtoms = qmAtoms_.numAtomsGlobal() + mmAtoms_.numAtomsGlobal();
std::vector<RVec> x(numAtoms);

// ✅ 直接访问所有原子坐标
for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
    // numAtomsLocal() == numAtomsGlobal() (单GPU)
    x[globalIndex] = fInput.x_[localIndex];
}

// ❌ 不需要 MPI 通信
// if (havePPDomainDecomposition(&fInput.cr_)) { ... } // 跳过
```

#### 多GPU（有 DD）

```cpp
// calculateForces() 中

// ⭐ 步骤 1: 每个 rank 填充自己的原子
for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
    // numAtomsLocal() < numAtomsGlobal() (多GPU)
    x[globalIndex] = fInput.x_[localIndex];  // 只填充部分
}

// ⭐ 步骤 2: 通过 MPI 收集全局坐标
if (havePPDomainDecomposition(&fInput.cr_)) {
    gmx_sum(3 * numAtoms, x.data()->as_vec(), &fInput.cr_);
    // 所有 rank 都有完整坐标
}

// ⭐ 步骤 3: 所有 rank 都调用 CP2K（使用相同的输入）
cp2k_calc_energy_force(force_env_);

// ⭐ 步骤 4: 每个 rank 只提取自己的力
for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
    // 只填充本地索引
    fOutput->force_[localIndex] = cp2kForce[globalIndex];
}
```

---

## 2. MiMiC 集成方式（客户端-服务器模式）

### 2.1 架构设计

**核心思想**：GROMACS 和 QM 程序（CPMD）作为独立进程运行，通过 MPI 通信。

```
┌─────────────────┐         MPI 通信         ┌─────────────────┐
│  GROMACS        │◄─────────────────────────►│  CPMD (或其他)  │
│  (MM 客户端)    │   坐标、盒子、能量、力    │  (QM 服务器)    │
└─────────────────┘                           └─────────────────┘
        ↓                                              ↓
    do_mimic()                                    QM 计算循环
```

### 2.2 关键代码位置

#### A. MiMiC 通信器

**文件**: `src/gromacs/mimic/communicator.h`

```cpp
class MimicCommunicator
{
public:
    // 初始化通信
    static void init();
    
    // ⭐ 发送初始化数据（拓扑、约束等）
    static void sendInitData(gmx_mtop_t* mtop, 
                             ArrayRef<const RVec> coords);
    
    // ⭐ 从 QM 服务器获取要执行的 MD 步数
    static int64_t getStepNumber();
    
    // ⭐ 从 QM 服务器接收更新的坐标
    static void getCoords(ArrayRef<RVec> x, int natoms);
    
    // ⭐ 发送势能到 QM 服务器
    static void sendEnergies(real energy);
    
    // ⭐ 发送经典力到 QM 服务器
    static void sendForces(ArrayRef<gmx::RVec> forces, int natoms);
    
    // 断开连接
    static void finalize();
};
```

#### B. MiMiC 主循环

**文件**: `src/gromacs/mdrun/mimic.cpp` (do_mimic 函数)

```cpp
void gmx::LegacySimulator::do_mimic()
{
    // 1. 初始化 MiMiC 通信
    MimicCommunicator::init();
    
    // 2. 发送初始化数据（拓扑、坐标等）
    if (MAIN(cr_)) {
        MimicCommunicator::sendInitData(topGlobal_, 
                                        makeArrayRef(stateGlobal_->x));
    }
    
    // 3. 主循环
    while (!bLastStep) {
        // ⭐ 步骤 A: 获取本次迭代要执行的 MD 步数
        if (MAIN(cr_)) {
            int64_t step = MimicCommunicator::getStepNumber();
            if (step == -1) {
                break;  // QM 服务器要求停止
            }
        }
        
        // ⭐ 步骤 B: 从 QM 服务器接收新坐标
        if (MAIN(cr_)) {
            MimicCommunicator::getCoords(
                makeArrayRef(stateGlobal_->x), 
                stateGlobal_->numAtoms());
        }
        
        // 广播坐标到所有 ranks（如果有 DD）
        if (PAR(cr_)) {
            gmx_bcast(stateGlobal_->numAtoms() * sizeof(rvec), 
                     stateGlobal_->x.data(), 
                     cr_);
        }
        
        // ⭐ 步骤 C: 计算经典 MM 力
        do_force(fpLog_,
                cr_,
                ms_,
                *ir,
                ...,
                state_->x.arrayRefWithPadding(),
                &f.view(),
                ...);
        
        // ⭐ 步骤 D: 发送能量到 QM 服务器
        if (MAIN(cr_)) {
            MimicCommunicator::sendEnergies(enerd_->term[F_EPOT]);
        }
        
        // ⭐ 步骤 E: 收集并发送力到 QM 服务器
        std::vector<gmx::RVec> forces(stateGlobal_->numAtoms());
        
        // 收集所有 ranks 的力
        if (haveDDAtomOrdering(*cr_)) {
            dd_collect_vec(cr_->dd,
                          state_,
                          f.view().force(),
                          makeArrayRef(forces));
        } else {
            forces = f.view().force();
        }
        
        if (MAIN(cr_)) {
            MimicCommunicator::sendForces(makeArrayRef(forces), 
                                          forces.size());
        }
    }
    
    // 4. 清理
    MimicCommunicator::finalize();
}
```

#### C. 与 LegacySimulator 的集成

**文件**: `src/gromacs/mdrun/legacysimulator.cpp`

```cpp
void LegacySimulator::run()
{
    // 根据积分器类型选择执行函数
    switch (inputRec_->eI)
    {
        case IntegrationAlgorithm::MD:
        case IntegrationAlgorithm::SD1:
        case IntegrationAlgorithm::BD:
        case IntegrationAlgorithm::VV:
        case IntegrationAlgorithm::VVAK:
            do_md();  // 标准 MD
            break;
            
        case IntegrationAlgorithm::Mimic:  // ⭐ MiMiC QM/MM
            do_mimic();
            break;
            
        case IntegrationAlgorithm::Steep:
            do_steep();
            break;
            
        // ...
    }
}
```

### 2.3 MiMiC 数据流

```
循环开始
  │
  ├─> [QM → GROMACS] 获取步数 (getStepNumber)
  │    └─> 如果 -1，退出循环
  │
  ├─> [QM → GROMACS] 接收坐标 (getCoords)
  │    └─> QM 程序通过自己的积分器更新了坐标
  │
  ├─> [GROMACS] 计算经典力
  │    └─> do_force() 只计算 MM 部分
  │
  ├─> [GROMACS → QM] 发送能量 (sendEnergies)
  │
  └─> [GROMACS → QM] 发送力 (sendForces)
       └─> QM 程序用这些力更新 QM 原子
  
回到循环开始
```

---

## 3. 两种方式的对比

| 特性 | CP2K (ForceProvider) | MiMiC (Client-Server) |
|------|---------------------|----------------------|
| **集成方式** | 动态链接库 | MPI 进程间通信 |
| **QM 程序** | 只支持 CP2K | CPMD、Gaussian 等 |
| **编译要求** | 需要 libcp2k | 需要支持 MPI |
| **耦合方式** | 紧密耦合（同一进程） | 松散耦合（独立进程） |
| **坐标更新** | GROMACS 负责 | QM 程序负责 |
| **力计算** | CP2K 计算 QM+MM | GROMACS 只计算 MM |
| **能量** | CP2K 计算总能量 | GROMACS 计算 MM 能量 |
| **性能** | 高效（无进程间通信） | 有通信开销 |
| **灵活性** | 低（固定 CP2K） | 高（可切换 QM 程序） |
| **使用场景** | QM/MM MD | QM 主导的 Car-Parrinello MD |

---

## 4. 如何添加新的 QM 程序（如 Gaussian）

### 方案 A: 扩展 ForceProvider 方式（推荐用于紧密集成）

#### 步骤 1: 创建 Gaussian 包装库

```cpp
// gaussian_wrapper.h
class GaussianWrapper {
public:
    void init(const std::string& inputFile);
    void setCoordinates(const std::vector<double>& coords);
    void setCell(const double* cell);
    void calculate();
    double getEnergy();
    void getForces(std::vector<double>& forces);
    void finalize();
};
```

#### 步骤 2: 实现 GaussianForceProvider

```cpp
// gaussianforceprovider.h
#include "gromacs/mdtypes/iforceprovider.h"

namespace gmx
{

class GaussianForceProvider final : public IForceProvider
{
public:
    GaussianForceProvider(const QMMMParameters& parameters,
                          const LocalAtomSet&   localQMAtomSet,
                          const LocalAtomSet&   localMMAtomSet,
                          PbcType               pbcType,
                          const MDLogger&       logger);
    
    ~GaussianForceProvider();
    
    void calculateForces(const ForceProviderInput& fInput, 
                         ForceProviderOutput* fOutput) override;

private:
    void initGaussian(const t_commrec& cr);
    
    std::unique_ptr<GaussianWrapper> gaussian_;
    const QMMMParameters& parameters_;
    const LocalAtomSet&   qmAtoms_;
    const LocalAtomSet&   mmAtoms_;
};

} // namespace gmx
```

#### 步骤 3: 实现 calculateForces

```cpp
// gaussianforceprovider.cpp
void GaussianForceProvider::calculateForces(const ForceProviderInput& fInput,
                                            ForceProviderOutput* fOutput)
{
    // 1. 初始化 Gaussian（第一次调用）
    if (!gaussian_) {
        initGaussian(fInput.cr_);
    }
    
    // 2. 收集全局坐标（与 CP2K 方式相同）
    size_t numAtoms = qmAtoms_.numAtomsGlobal() + mmAtoms_.numAtomsGlobal();
    std::vector<RVec> x(numAtoms);
    
    // 填充坐标...
    // 如果有 DD，使用 gmx_sum 收集
    
    // 3. 调用 Gaussian
    std::vector<double> x_d = convertToDouble(x);  // 转换单位
    gaussian_->setCoordinates(x_d);
    gaussian_->setCell(convertBox(fInput.box_));
    gaussian_->calculate();  // ⬅️ 调用 Gaussian 计算
    
    // 4. 获取能量和力
    if (MAIN(&fInput.cr_)) {
        double energy = gaussian_->getEnergy();
        fOutput->enerd_.term[F_EQM] += convertEnergy(energy);
    }
    
    std::vector<double> forces_d(3 * numAtoms);
    gaussian_->getForces(forces_d);
    
    // 5. 填充本地原子的力
    for (size_t i = 0; i < qmAtoms_.numAtomsLocal(); i++) {
        int globalIdx = qmAtoms_.globalIndex()[qmAtoms_.collectiveIndex()[i]];
        int localIdx  = qmAtoms_.localIndex()[i];
        
        fOutput->forceWithVirial_.force_[localIdx][XX] += 
            convertForce(forces_d[3*globalIdx], 
                        forces_d[3*globalIdx+1], 
                        forces_d[3*globalIdx+2]);
    }
}
```

#### 步骤 4: 注册到 MDModule

```cpp
// qmmm.cpp
std::unique_ptr<IMDModule> QMMMModuleInfo::create()
{
    // ...
    
    // 根据配置选择 QM 程序
    if (qmProgram == "CP2K") {
        forceProvider = std::make_unique<QMMMForceProvider>(...);
    } else if (qmProgram == "Gaussian") {
        forceProvider = std::make_unique<GaussianForceProvider>(...);
    }
    
    // ...
}
```

### 方案 B: 扩展 MiMiC 方式（用于松散耦合）

#### 步骤 1: 实现 Gaussian 服务器端

```python
# gaussian_mimic_server.py
from MiMiC import MimicServer
import subprocess

class GaussianMimicServer(MimicServer):
    def __init__(self):
        super().__init__()
        
    def initialize(self, topology, coordinates):
        # 创建 Gaussian 输入文件
        self.write_gaussian_input(topology, coordinates)
        
    def calculate_forces(self, coordinates):
        # 1. 更新 Gaussian 输入文件中的坐标
        self.update_coordinates(coordinates)
        
        # 2. 调用 Gaussian 计算
        subprocess.run(['g16', 'input.gjf'])
        
        # 3. 解析输出文件获取力
        forces = self.parse_gaussian_forces('output.log')
        
        return forces
    
    def run(self):
        while True:
            # 从 GROMACS 接收坐标
            coords = self.receive_coordinates()
            
            # 计算 QM 力
            qm_forces = self.calculate_forces(coords[:n_qm_atoms])
            
            # 从 GROMACS 接收 MM 力
            mm_forces = self.receive_mm_forces()
            
            # 组合力并更新坐标
            total_forces = qm_forces + mm_forces
            new_coords = self.integrate(coords, total_forces)
            
            # 发送新坐标回 GROMACS
            self.send_coordinates(new_coords)

if __name__ == '__main__':
    server = GaussianMimicServer()
    server.run()
```

#### 步骤 2: 运行设置

```bash
# 终端 1: 启动 Gaussian MiMiC 服务器
mpirun -np 1 python gaussian_mimic_server.py

# 终端 2: 启动 GROMACS 客户端
mpirun -np 4 gmx_mpi mdrun -s topol.tpr -mimic
```

---

## 5. 实际使用示例

### CP2K QM/MM 示例

#### .mdp 文件
```bash
; 常规 MD 设置
integrator = md
nsteps = 10000
dt = 0.001

; QM/MM 设置（通过 MDModule）
; 在 .tpr 生成时指定 QMMM 模块
```

#### 命令行
```bash
# 1. 准备 CP2K 输入文件 (qm_system.inp)
cat > qm_system.inp << EOF
&GLOBAL
  PROJECT qm_system
  RUN_TYPE ENERGY_FORCE
&END GLOBAL

&FORCE_EVAL
  METHOD QM/MM
  &QM_MM
    E_COUPL GAUSS
    &QM_KIND H
      MM_INDEX 1 2 3
    &END QM_KIND
  &END QM_MM
  
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    &QS
      EPS_DEFAULT 1.0E-10
    &END QS
    &SCF
      MAX_SCF 50
      EPS_SCF 1.0E-6
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  
  &MM
    &FORCEFIELD
      PARMTYPE AMBER
      PARM_FILE_NAME parm.dat
    &END FORCEFIELD
  &END MM
&END FORCE_EVAL
EOF

# 2. 编译带 CP2K 支持的 GROMACS
cmake .. -DGMX_CP2K=ON \
         -DCP2K_DIR=/path/to/cp2k/install

# 3. 运行 QM/MM 模拟
gmx mdrun -s topol.tpr -qmmm cp2k -qmmmcp2kinput qm_system.inp
```

### MiMiC 示例

```bash
# 终端 1: CPMD QM 服务器
mpirun -np 8 cpmd.x cpmd.inp > cpmd.out

# 终端 2: GROMACS MM 客户端  
mpirun -np 4 gmx_mpi mdrun -s topol.tpr -mimic
```

---

## 6. 性能优化建议

### 单GPU

```cpp
// ✅ 优点：
// - 不需要坐标收集/分发
// - 不需要 MPI 通信
// - 代码路径简单

// ⚠️ 注意：
// - CP2K 也应该只使用单个进程/线程
// - 或者使用 OpenMP 并行（CP2K 内部）
```

### 多GPU

```cpp
// ⚠️ 挑战：
// - 需要收集全局坐标 (gmx_sum)
// - 所有 rank 调用 CP2K (重复计算？)
// - 需要分发力回各个 rank

// ✅ 优化：
// 1. 只在 main rank 调用 CP2K
if (MAIN(&cr)) {
    cp2k_calc_energy_force(force_env_);
    cp2k_get_forces(force_env_, forces.data(), n);
}

// 2. 广播力到所有 ranks
MPI_Bcast(forces.data(), 3*n, MPI_DOUBLE, 0, cr.mpi_comm_mysim);

// 3. 每个 rank 提取自己的部分
```

---

## 7. 总结

GROMACS 提供了两种成熟的 QM/MM 集成机制：

1. **CP2K ForceProvider 方式**：
   - ✅ 高性能、紧密集成
   - ✅ 适合标准 QM/MM MD
   - ❌ 只支持 CP2K
   - ❌ 需要编译时链接

2. **MiMiC 方式**：
   - ✅ 灵活、支持多种 QM 程序
   - ✅ 无需重新编译
   - ❌ 有MPI 通信开销
   - ❌ 需要配置客户端-服务器

**建议**：
- 如果使用 CP2K → 使用 ForceProvider 方式
- 如果使用其他 QM 程序 → 使用 MiMiC 或自己实现 ForceProvider
- 性能关键应用 → 优先 ForceProvider
- 需要灵活性 → 优先 MiMiC

**关键文件位置**：
- CP2K 集成：`src/gromacs/applied_forces/qmmm/`
- MiMiC 集成：`src/gromacs/mimic/`
- ForceProvider 接口：`src/gromacs/mdtypes/iforceprovider.h`
- 力计算调用点：`src/gromacs/mdlib/sim_util.cpp::do_force()`

---

## 8. MiMiC 是否支持 CUDA 共享内存通信？

### 答案：❌ **不支持**

**原因分析**：

#### 1. MiMiC 的底层通信机制

通过分析 `src/gromacs/mimic/communicator.cpp`，MiMiC 使用的是 **MPI 消息传递接口**：

```cpp
// MiMiC 通信 API (来自外部 MiMiC 库)
#include <DataTypes.h>
#include <MessageApi.h>

// 所有通信都通过 MCL (MiMiC Communication Layer) 函数
MCL_init_client(path);              // 初始化 MPI 客户端
MCL_send(data, size, TYPE_*, 0);    // 发送数据 (MPI)
MCL_receive(data, size, TYPE_*, 0); // 接收数据 (MPI)
MCL_destroy();                       // 关闭 MPI 连接
```

#### 2. 数据传输路径

```
GROMACS (Host Memory)
    ↓
  [1] GPU → CPU 拷贝 (如果数据在 GPU 上)
    ↓
  [2] 转换单位 (nm → Bohr)
    ↓
  [3] MPI_Send/Recv (通过网络或共享内存 IPC)
    ↓
QM 程序 (Host Memory)
    ↓
  [4] CPU → GPU 拷贝 (如果 QM 程序使用 GPU)
```

**问题**：所有数据必须经过 Host Memory，无法实现 GPU-GPU 直接通信。

#### 3. 代码证据

```cpp
// src/gromacs/mimic/communicator.cpp::sendForces()
void MimicCommunicator::sendForces(ArrayRef<RVec> forces, int natoms)
{
    // ⚠️ 步骤 1: 从 RVec (可能在 GPU) 拷贝到 std::vector (Host)
    std::vector<double> convertedForce;
    for (int j = 0; j < natoms; ++j)
    {
        convertedForce.push_back(static_cast<real>(forces[j][0]) / c_hartreeBohr2Md);
        convertedForce.push_back(static_cast<real>(forces[j][1]) / c_hartreeBohr2Md);
        convertedForce.push_back(static_cast<real>(forces[j][2]) / c_hartreeBohr2Md);
    }
    
    // ⚠️ 步骤 2: 通过 MPI 发送 Host Memory 数据
    MCL_send(&*convertedForce.begin(), convertedForce.size(), TYPE_DOUBLE, 0);
    //       ^^^^^^^^^^^^^^^^^^^^^^^ 
    //       这是 Host 内存指针
}

// 接收坐标时同样如此
void MimicCommunicator::getCoords(ArrayRef<RVec> x, const int natoms)
{
    // ⚠️ 步骤 1: 接收到 Host Memory
    std::vector<double> coords(natoms * 3);
    MCL_receive(&*coords.begin(), 3 * natoms, TYPE_DOUBLE, 0);
    
    // ⚠️ 步骤 2: 转换并拷贝到 ArrayRef (可能会传到 GPU)
    for (int j = 0; j < natoms; ++j)
    {
        x[j][0] = static_cast<real>(coords[j * 3] * c_bohr2Nm);
        x[j][1] = static_cast<real>(coords[j * 3 + 1] * c_bohr2Nm);
        x[j][2] = static_cast<real>(coords[j * 3 + 2] * c_bohr2Nm);
    }
}
```

#### 4. 架构限制

MiMiC 的设计哲学是 **松散耦合**：
- GROMACS 和 QM 程序作为 **独立进程** 运行
- 可能运行在 **不同节点** 上
- 通过 **MPI 网络通信** 交换数据
- 无法访问对方的设备内存

对比 **CUDA IPC (Inter-Process Communication)**：
- 要求两个进程在 **同一节点**
- 两个进程必须能访问 **同一 GPU** 或支持 GPUDirect 的 GPU
- 需要 `cudaIpcGetMemHandle()` / `cudaIpcOpenMemHandle()` 等 API
- MiMiC 的 MCL 库没有实现这些 CUDA 特定功能

#### 5. 性能影响

如果 GROMACS 和 QM 程序都使用 GPU：

```
实际数据流：
GPU_GROMACS → Host → MPI → Host → GPU_QM
    ↓          ↓      ↓      ↓       ↓
  计算结束    D2H   网络   H2D    计算开始

延迟来源：
1. GPU → CPU 拷贝        (~1-10 µs for small data, ms for large)
2. MPI 通信开销          (~1-100 µs for shared memory, ms for network)
3. CPU → GPU 拷贝        (~1-10 µs for small data, ms for large)
4. 单位转换 (CPU)        (minimal)

理想情况 (CUDA IPC)：
GPU_GROMACS → GPU_QM
    ↓             ↓
  计算结束      计算开始

延迟来源：
1. GPU-GPU 拷贝 (NVLink)  (~1-5 µs, bandwidth 300+ GB/s)
```

---

### 替代方案

如果你需要 GPU-GPU 直接通信，有以下选择：

#### 方案 A: 使用 CP2K ForceProvider 方式 + 修改

```cpp
// 自定义 ForceProvider 实现 CUDA IPC
class CudaIpcForceProvider : public IForceProvider
{
public:
    void calculateForces(const ForceProviderInput& fInput, 
                         ForceProviderOutput* fOutput) override
    {
        // 1. 获取 GPU 上的坐标指针 (不拷贝到 Host)
        DeviceBuffer<RVec> d_x = fInput.x_.gpu();
        
        // 2. 通过 CUDA IPC 共享给外部 QM 计算进程
        cudaIpcMemHandle_t coordHandle;
        cudaIpcGetMemHandle(&coordHandle, d_x.data());
        
        // 3. 通过某种方式 (如共享内存) 传递 handle 给 QM 进程
        sendHandleToQMProcess(coordHandle);
        
        // 4. QM 进程在自己的 GPU 上打开句柄
        //    (在 QM 进程中):
        //    float *d_coords;
        //    cudaIpcOpenMemHandle(&d_coords, coordHandle, ...);
        
        // 5. QM 进程计算后将力写入 IPC 共享内存
        
        // 6. GROMACS 读取共享的力数据 (无需拷贝)
    }
};
```

**要求**：
- GROMACS 和 QM 程序在同一节点
- 共享同一 GPU 或 GPU 之间有 NVLink
- 需要自己实现句柄传递机制 (例如 POSIX 共享内存)

#### 方案 B: 使用 GPUDirect RDMA (多节点场景)

如果 GROMACS 和 QM 程序在不同节点，但有 GPU Direct RDMA 支持的 InfiniBand 网络：

```cpp
// 使用 CUDA-aware MPI
MPI_Send(d_forces,  // GPU 指针，不是 Host 指针
         natoms * 3, 
         MPI_FLOAT, 
         qm_rank, 
         tag, 
         MPI_COMM_WORLD);

// 数据直接从 GPU → NIC → 网络 → NIC → GPU
// 无需经过 Host Memory
```

**要求**：
- CUDA-aware MPI 实现 (如 OpenMPI 4.x+ with UCX)
- GPU Direct RDMA 支持的硬件 (NVIDIA + Mellanox InfiniBand)
- 需要修改 MiMiC 底层 MCL 库使用 CUDA-aware MPI

#### 方案 C: 统一进程内 GPU 计算

完全放弃 MiMiC，将 QM 计算集成到 GROMACS 进程内：

```cpp
// 类似 CP2K 方式，但使用 GPU
class UnifiedGpuForceProvider : public IForceProvider
{
public:
    void calculateForces(const ForceProviderInput& fInput, 
                         ForceProviderOutput* fOutput) override
    {
        // 1. 坐标已经在 GPU 上
        DeviceBuffer<RVec> d_x = fInput.x_.gpu();
        
        // 2. 直接在 GPU 上调用 QM 内核
        launchQMKernel<<<...>>>(d_x.data(), d_forces.data(), ...);
        
        // 3. 力直接在 GPU 上累加
        addForcesToOutput<<<...>>>(d_forces, fOutput->gpu());
        
        // 全程无 Host ↔ GPU 拷贝
    }
};
```

**要求**：
- QM 程序有 GPU 加速实现
- 可以编译为库链接到 GROMACS
- 类似 CP2K 的紧密集成方式

---

### 总结

| 方案 | CUDA IPC 支持 | GPU-GPU 通信 | 实现难度 | 性能 |
|------|--------------|-------------|---------|------|
| **MiMiC (原生)** | ❌ | ❌ | 低 (已实现) | 低 (多次拷贝) |
| **CP2K ForceProvider** | ❌ | ❌ | 低 (已实现) | 中 (单次拷贝) |
| **自定义 CUDA IPC** | ✅ | ✅ | 高 (需自己实现) | 高 |
| **GPUDirect RDMA** | 部分 | ✅ | 高 (需修改 MPI) | 高 |
| **统一进程 GPU** | N/A | ✅ | 中 (需集成 QM 库) | 最高 |

**推荐**：
- 如果性能关键 → 使用统一进程 GPU 方案 (类似 CP2K ForceProvider 但全 GPU)
- 如果需要灵活性 → 保持 MiMiC 架构，接受性能损失
- 如果同节点运行 → 可以尝试自定义 CUDA IPC 方案
