/*
 * External Force Communicator using CUDA IPC for GPU-to-GPU communication
 * 
 * This module provides direct GPU memory access without Host copies
 * 
 * hclu 251107
 */
#ifndef GMX_MDLIB_EXTERNAL_FORCE_COMM_GPU_H
#define GMX_MDLIB_EXTERNAL_FORCE_COMM_GPU_H

#include <memory>

#include "gromacs/gpu_utils/devicebuffer.h"  // ⭐ 完整的 DeviceBuffer 定义
#include "gromacs/math/vectypes.h"
#include "gromacs/utility/arrayref.h"

class DeviceStream;

template<typename T>
using DeviceBuffer = T*;

namespace gmx
{

/*! \brief Configuration for external force GPU communicator */
struct ExternalForceCommConfig
{
    bool enabled = false;      //!< Whether external forces are enabled
    int  port = 5102;          //!< Socket port for communication
    int  deviceId = 0;         //!< CUDA device ID
};

/*! \brief External force communicator using CUDA IPC (pure GPU path)
 *
 * This class directly accesses GPU memory, avoiding Host-Device copies.
 * Communication flow:
 * 1. Copy GROMACS GPU coordinates to shared memory (GPU kernel)
 * 2. Signal Python via socket
 * 3. Python reads GPU memory via CUDA IPC and calculates forces
 * 4. Python writes forces back to GPU memory
 * 5. Signal back via socket
 * 6. Add external forces to GROMACS GPU forces (GPU kernel)
 *
 * No Host memory involved in the data path!
 */
class ExternalForceCommGpu
{
public:
    /*! \brief Constructor
     * 
     * \param[in] config Configuration
     */
    ExternalForceCommGpu(const ExternalForceCommConfig& config);
    
    ~ExternalForceCommGpu();

    /*! \brief Initialize with system information
     * 
     * Sets up CUDA IPC shared memory, creates socket server, and waits for
     * Python client connection. Sends system information to Python.
     * 
     * \param[in] numAtoms       Total number of atoms
     * \param[in] atomTypes      Atom types for each atom
     * \param[in] totalCharge    Total system charge
     * \param[in] multiplicity   System spin multiplicity
     * \param[in] deviceStream   CUDA stream for GPU operations
     */
    void initialize(int                         numAtoms,
                   gmx::ArrayRef<const int>    atomTypes,
                   int                         totalCharge,
                   int                         multiplicity,
                   const DeviceStream&         deviceStream);

    /*! \brief Communicate coordinates and forces (pure GPU path)
     * 
     * This function:
     * 1. Copies GPU coordinates to shared memory (GPU kernel)
     * 2. Signals Python that coordinates are ready
     * 3. Waits for Python to calculate and write forces
     * 4. Adds external forces to GROMACS forces (GPU kernel)
     * 
     * All data transfers are GPU-to-GPU via CUDA IPC.
     * 
     * \param[in]     d_x          GPU coordinates from GROMACS
     * \param[in,out] d_f          GPU forces from GROMACS (will be modified)
     * \param[in]     numAtoms     Number of atoms
     * \param[in]     deviceStream CUDA stream for GPU operations
     */
    void communicateGpu(const RVec*  d_x,
                       RVec*       d_f,
                       int                       numAtoms,
                       const DeviceStream&       deviceStream,
                       real*                     h_externalenergy);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gmx

#endif // GMX_MDLIB_EXTERNAL_FORCE_COMM_GPU_H