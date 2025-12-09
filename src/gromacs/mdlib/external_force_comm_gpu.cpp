/*
 * External Force Communicator using CUDA IPC - Implementation
 * Pure GPU path with zero Host memory copies
 * 
 * author: haocheng lu 251107
 * 
 * The ExternalForceCommGpu class act as a communication interface between
 * GROMACS MD engine and external force calculation code (e.g., Python script)
 * through CUDA IPC to share data between processes without involving the host.
 * 
 * Socket communication ensure the synchronization and proceed in right sequence 
 * between GROMACS and external code. 
 * 
 * 
 * Communication flow: [gpt]
 * ┌────────────────────────────────────────────────────────────┐
│                     GROMACS GPU Process                │
│                                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ GPU Memory (float3*, float*)               │             │
│  │--------------------------------------------│             │
│  │ [0, 3N): positions                         │             │
│  │ [3N, 6N): external forces                  │             │
│  │ [6N, 7N): atom types                       │             │
│  └──────────────┬─────────────────────────────┘             │
│                 │ GPU Kernel (copyPositions / addForces)    │
│                 ▼                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ 1. copy positions → shared GPU memory     │             │
│  └────────────────────────────────────────────┘             │
│                 │                                            │
│                 ▼                                            │
│        ┌─────────────────────────────┐                       │
│        │  send("POS_READY")          │───────┐               │
│        │  (socket send)              │       │               │
│        └─────────────────────────────┘       │               │
│                                              │  Socket Link │
│        ┌─────────────────────────────┐       │  (TCP sync)  │
│        │  recv("FORCE_READY")        │◄──────┘               │
│        │  (socket recv)              │                       │
│        └─────────────────────────────┘                       │
│                 │                                            │
│                 ▼                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ 2️. add forces from shared GPU memory      │             │
│  └────────────────────────────────────────────┘             │
└────────────────────────────────────────────────────────────┘
                               ▲
                               │
                               │ CUDA IPC (shared GPU memory)
                               │
┌────────────────────────────────────────────────────────────┐
│                    Python Process                       │
│                                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ Attach to same GPU memory via CUDA IPC     │             │
│  │--------------------------------------------│             │
│  │ read  [0, 3N): positions                   │             │
│  │ write [3N, 6N): forces                     │             │
│  └────────────────────────────────────────────┘             │
│                 │                                            │
│                 ▼                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ recv("POS_READY")                          │◄────────────┐
│  │ (socket recv)                              │             │
│  └────────────────────────────────────────────┘             │
│                 │                                            │
│                 ▼                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ ML Model / Force Field (GPU compute)       │             │
│  │  - read positions                          │             │
│  │  - compute forces                          │             │
│  │  - write to shared memory [3N,6N)          │             │
│  └────────────────────────────────────────────┘             │
│                 │                                            │
│                 ▼                                            │
│  ┌────────────────────────────────────────────┐             │
│  │ send("FORCE_READY")                        │─────────────┘
│  │ (socket send)                              │
│  └────────────────────────────────────────────┘
└────────────────────────────────────────────────────────────┘

 * 
 */

#include "gmxpre.h"

#include "external_force_comm_gpu.h"

#include <cstring>
#include <iostream>
#include <vector>

#include "gromacs/gpu_utils/device_stream.h"
#include "gromacs/gpu_utils/devicebuffer.h"
#include "gromacs/utility/fatalerror.h"

#if GMX_GPU_CUDA
#include <cuda_runtime.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

// Structure for sending system information to Python
struct __attribute__((packed)) BaseData
{
    cudaIpcMemHandle_t handle;          //!< CUDA IPC memory handle (64 bytes)
    uint64_t           numAtoms;        //!< Number of atoms
    int32_t            totalCharge;     //!< Total system charge
    int32_t            multiplicity;    //!< System spin multiplicity
};

/*! \brief CUDA kernel to copy positions from GROMACS to shared memory
 * 
 * Converts from float3 (GROMACS GPU format) to flat float array.
 * 
 * \param[out] sharedMem      Shared memory positions [0, 3N)
 * \param[in]  gmxPositions   GROMACS GPU positions (float3*)
 * \param[in]  numAtoms       Number of atoms
 */
__global__ void copyPositionsToSharedKernel(float*        sharedMem,
                                           const float3* gmxPositions,
                                           int           numAtoms)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAtoms)
    {
        sharedMem[3 * idx + 0] = gmxPositions[idx].x;
        sharedMem[3 * idx + 1] = gmxPositions[idx].y;
        sharedMem[3 * idx + 2] = gmxPositions[idx].z;
    }
}

/*! \brief CUDA kernel to add external forces from shared memory to GROMACS
 * 
 * Reads forces from shared memory and accumulates to GROMACS force buffer.
 * 
 * \param[in,out] gmxForces   GROMACS GPU forces (float3*, modified)
 * \param[in]     sharedMem   Shared memory forces [3N, 6N)
 * \param[in]     numAtoms    Number of atoms
 */
__global__ void addForcesFromSharedKernel(float3*      gmxForces,
                                         const float* sharedMem,
                                         int          numAtoms)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAtoms)
    {
        // Read external forces from shared memory
        float fx = sharedMem[3 * idx + 0];
        float fy = sharedMem[3 * idx + 1];
        float fz = sharedMem[3 * idx + 2];
        
        // Accumulate to GROMACS forces
        gmxForces[idx].x += fx;
        gmxForces[idx].y += fy;
        gmxForces[idx].z += fz;
    }
}

#endif // GMX_GPU_CUDA

namespace gmx
{

/*! \brief Private implementation of ExternalForceCommGpu */
class ExternalForceCommGpu::Impl
{
public:
    Impl(const ExternalForceCommConfig& config) :
        config_(config),
        numAtoms_(0),
        serverFd_(-1),
        clientSock_(-1),
        d_sharedData_(nullptr),
        initialized_(false)
    {
    }

    ~Impl()
    {
        cleanup();
    }

    void initialize(int                         numAtoms,
                   gmx::ArrayRef<const int>    atomTypes,
                   int                         totalCharge,
                   int                         multiplicity,
                   const DeviceStream&         deviceStream)
    {
        if (initialized_)
        {
            return;
        }

#if GMX_GPU_CUDA
        numAtoms_ = numAtoms;

        // Set CUDA device
        cudaError_t err = cudaSetDevice(config_.deviceId);
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to set CUDA device %d: %s",
                     config_.deviceId, cudaGetErrorString(err));
        }

        std::cout << "o [ExternalForce] Using CUDA device " << config_.deviceId << std::endl;

        // Allocate shared GPU memory
        // Layout: [0, 3N): positions, [3N, 6N): forces, [6N, 7N): atom types
        // layer for energy [7N+1]
        size_t totalSize = 7 * numAtoms_ * sizeof(float) + sizeof(float);
        err = cudaMalloc(&d_sharedData_, totalSize);
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to allocate CUDA shared memory (%zu bytes): %s",
                     totalSize, cudaGetErrorString(err));
        }

        // gmx_
        // std::cout << "o [ExternalForce] Allocated " << totalSize << " bytes of GPU memory" << std::endl;

        // Copy atom types to GPU [6N, 7N)
        if (atomTypes.size() != static_cast<size_t>(numAtoms_))
        {
            gmx_fatal(FARGS, "Atom types array size mismatch: expected %d, got %zu",
                     numAtoms_, atomTypes.size());
        }

        std::vector<int32_t> h_atomTypes(numAtoms_);
        for (int i = 0; i < numAtoms_; ++i)
        {
            h_atomTypes[i] = static_cast<int32_t>(atomTypes[i]);
        }

        err = cudaMemcpy(d_sharedData_ + 6 * numAtoms_, h_atomTypes.data(),
                        numAtoms_ * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to copy atom types to GPU: %s",
                     cudaGetErrorString(err));
        }

        std::cout << "o [ExternalForce] Initialized atom types on GPU" << std::endl;

        // Zero out force buffer [3N, 6N)
        err = cudaMemset(d_sharedData_ + 3 * numAtoms_, 0, 3 * numAtoms_ * sizeof(float));
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to initialize force buffer: %s",
                     cudaGetErrorString(err));
        }

        // initialize energy layer to zero [7N+1]
        err = cudaMemset(d_sharedData_ + 7 * numAtoms_, 0, sizeof(float));
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to initialize energy layer in shared memory: %s",
                     cudaGetErrorString(err));
        }

        // Get CUDA IPC handle
        cudaIpcMemHandle_t ipcHandle;
        err = cudaIpcGetMemHandle(&ipcHandle, d_sharedData_);
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Failed to get CUDA IPC handle: %s",
                     cudaGetErrorString(err));
        }

        std::cout << "o [ExternalForce] Got CUDA IPC handle: ";
        unsigned char* bytes = reinterpret_cast<unsigned char*>(&ipcHandle);
        for (int i = 0; i < 8; ++i)
        {
            printf("%02X ", bytes[i]);
        }
        std::cout << std::endl;

        // Setup socket server
        serverFd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (serverFd_ < 0)
        {
            gmx_fatal(FARGS, "Failed to create socket");
        }

        // Set socket options to reuse address
        int opt = 1;
        if (setsockopt(serverFd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0)
        {
            gmx_fatal(FARGS, "Failed to set socket options");
        }

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = INADDR_ANY;
        address.sin_port = htons(static_cast<uint16_t>(config_.port));

        if (bind(serverFd_, reinterpret_cast<struct sockaddr*>(&address), sizeof(address)) < 0)
        {
            gmx_fatal(FARGS, "Failed to bind socket to port %d", config_.port);
        }

        if (listen(serverFd_, 1) < 0)
        {
            gmx_fatal(FARGS, "Failed to listen on socket");
        }

        std::cout << "o [ExternalForce] Socket server listening on port " << config_.port << std::endl;
        std::cout << "... [ExternalForce] Waiting for Python client connection..." << std::endl;

        clientSock_ = accept(serverFd_, nullptr, nullptr);
        if (clientSock_ < 0)
        {
            gmx_fatal(FARGS, "Failed to accept Python client connection");
        }

        std::cout << " [ExternalForce] Python client connected!" << std::endl;

        // Send system information to Python
        BaseData baseData{};
        baseData.handle = ipcHandle;
        baseData.numAtoms = static_cast<uint64_t>(numAtoms_);
        baseData.totalCharge = totalCharge;
        baseData.multiplicity = multiplicity;

        ssize_t sent = send(clientSock_, &baseData, sizeof(baseData), 0);
        if (sent != sizeof(baseData))
        {
            gmx_fatal(FARGS, "Failed to send base data to Python (sent %zd bytes)", sent);
        }

        std::cout << " [ExternalForce] Sent system info to Python:" << std::endl;
        std::cout << "   - Number of atoms: " << numAtoms_ << std::endl;
        std::cout << "   - Total charge: " << totalCharge << std::endl;
        std::cout << "   - Multiplicity: " << multiplicity << std::endl;

        initialized_ = true;

#else
        GMX_UNUSED_VALUE(numAtoms);
        GMX_UNUSED_VALUE(atomTypes);
        GMX_UNUSED_VALUE(totalCharge);
        GMX_UNUSED_VALUE(multiplicity);
        GMX_UNUSED_VALUE(deviceStream);
        gmx_fatal(FARGS, "External force GPU communicator requires CUDA support");
#endif
    }

    void communicateGpu(const RVec*   d_x,
                       RVec*   d_f,
                       int                 numAtoms,
                       const DeviceStream& deviceStream,
                       real*            h_externalenergy)
    {
        if (!initialized_)
        {
            return;
        }

#if GMX_GPU_CUDA
        // ========================================
        // PURE GPU PATH - NO HOST MEMORY INVOLVED
        // ========================================

        const int threadsPerBlock = 256;
        const int blocksPerGrid = (numAtoms + threadsPerBlock - 1) / threadsPerBlock;

        // check which gpu and which stream
        // int deviceId;
        // cudaGetDevice(&deviceId);
        // std::cout << "Running on GPU " << deviceId << ", stream " << deviceStream.stream() << std::endl;

        // print pos 
        // std::cout << "Positions sent to Python:" << std::endl;
        // std::vector<RVec> h_positions_vec(numAtoms);
        // cudaMemcpy(h_positions_vec.data(), d_x, numAtoms * sizeof(RVec), cudaMemcpyDeviceToHost);

        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": ("
        //             << h_positions_vec[i][XX] << ", "
        //             << h_positions_vec[i][YY] << ", "
        //             << h_positions_vec[i][ZZ] << ")" << std::endl;
        // }

        // 1. Copy positions from GROMACS GPU to shared memory [0, 3N)
        //    GPU-to-GPU copy via kernel
        copyPositionsToSharedKernel<<<blocksPerGrid, threadsPerBlock, 0, deviceStream.stream()>>>(
            d_sharedData_,                                      // Shared memory output
            reinterpret_cast<const float3*>(d_x),      // GROMACS positions
            numAtoms);

        // print positions
        // float h_positions[3 * numAtoms];
        // cudaMemcpy(h_positions, d_sharedData_, 
        //                             3 * numAtoms * sizeof(float), 
        //                             cudaMemcpyDeviceToHost);

        // std::cout << "Positions sent to Python:" << std::endl;
        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": (" 
        //               << h_positions[3*i + 0] << ", "
        //               << h_positions[3*i + 1] << ", "
        //               << h_positions[3*i + 2] << ")" << std::endl;
        // }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Copy positions kernel launch failed: %s",
                     cudaGetErrorString(err));
        }

        // Synchronize to ensure positions are ready for Python
        std::cout << "running in stream: " << deviceStream.stream() << std::endl;
        cudaStreamSynchronize(deviceStream.stream());
        cudaDeviceSynchronize();

        // std::cout << " [ExternalForce] Copied positions to shared GPU memory" << std::endl;
        // logger->info(" [ExternalForce] Copied positions to shared GPU memory");
        fprintf(stdout, " [ExternalForce] Copied positions to shared GPU memory\n");

        // 2. Signal Python that positions are ready
        const char* signal = "done";
        ssize_t sent = send(clientSock_, signal, strlen(signal) + 1, 0);
        if (sent <= 0)
        {
            gmx_fatal(FARGS, "Failed to send signal to Python");
        }
        
        std::cout << "->  [ExternalForce] Sent 'done' signal to Python" << std::endl;

        // 3. Wait for Python to calculate forces and signal back
        char buf[16] = {0};
        ssize_t received = recv(clientSock_, buf, sizeof(buf), 0);
        if (received <= 0)
        {
            gmx_fatal(FARGS, "Failed to receive signal from Python");
        }

        std::cout << "<-  [ExternalForce] Received signal from Python: " << buf << std::endl;

        // print force 
        // float h_forces[3 * numAtoms];
        // err = cudaMemcpy(h_forces, d_sharedData_ + 3 * numAtoms, 
        //                 3 * numAtoms * sizeof(float), 
        //                 cudaMemcpyDeviceToHost);
        // std::cout << "Forces received from Python:" << std::endl;
        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": ("
        //               << h_forces[3*i + 0] << ", "
        //               << h_forces[3*i + 1] << ", "
        //               << h_forces[3*i + 2] << ")" << std::endl;
        // }
        // std::cout << " total forces for first 10 atoms: ";
        // err = cudaMemcpy(h_forces, d_f, 
        //                 3 * numAtoms * sizeof(float), 
        //                 cudaMemcpyDeviceToHost);
        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": ("
        //               << h_forces[3*i + 0] << ", "
        //               << h_forces[3*i + 1] << ", "
        //               << h_forces[3*i + 2] << ")" << std::endl;
        // }

        // 4. Add forces from shared memory [3N, 6N) to GROMACS GPU forces
        //    GPU-to-GPU operation, no Host involved
        //    after that, copy energy value from shared memory [7N+1] to host
        addForcesFromSharedKernel<<<blocksPerGrid, threadsPerBlock, 0, deviceStream.stream()>>>(
            reinterpret_cast<float3*>(d_f),     // GROMACS forces (in/out)
            d_sharedData_ + 3 * numAtoms_,              // External forces from Python
            numAtoms);
        
        // copy energy value from shared memory [7N+1] to host
        cudaMemcpyAsync(h_externalenergy, d_sharedData_ + 7 * numAtoms_, sizeof(float), cudaMemcpyDeviceToHost);

        cudaStreamSynchronize(deviceStream.stream());
        cudaDeviceSynchronize();

        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            gmx_fatal(FARGS, "Add forces kernel launch failed: %s",
                     cudaGetErrorString(err));
        }

        // print force
        // float h_forces[3 * numAtoms];
        // err = cudaMemcpy(h_forces, d_sharedData_ + 3 * numAtoms, 
        //                 3 * numAtoms * sizeof(float), 
        //                 cudaMemcpyDeviceToHost);
        // std::cout << "Forces received from Python:" << std::endl;
        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": ("
        //               << h_forces[3*i + 0] << ", "
        //               << h_forces[3*i + 1] << ", "
        //               << h_forces[3*i + 2] << ")" << std::endl;
        // }
        // std::cout << " total forces for first 10 atoms: ";
        // err = cudaMemcpy(h_forces, d_f, 
        //                 3 * numAtoms * sizeof(float), 
        //                 cudaMemcpyDeviceToHost);
        // for (int i = 0; i < std::min(10, numAtoms); ++i)
        // {
        //     std::cout << "Atom " << i << ": ("
        //               << h_forces[3*i + 0] << ", "
        //               << h_forces[3*i + 1] << ", "
        //               << h_forces[3*i + 2] << ")" << std::endl;
        // }

        std::cout << "[ExternalForce] Added external forces on GPU (pure GPU path)" << std::endl;

#else
        GMX_UNUSED_VALUE(d_x);
        GMX_UNUSED_VALUE(d_f);
        GMX_UNUSED_VALUE(numAtoms);
        GMX_UNUSED_VALUE(deviceStream);
#endif
    }

private:
    void cleanup()
    {
#if GMX_GPU_CUDA
        if (d_sharedData_ != nullptr)
        {
            cudaFree(d_sharedData_);
            d_sharedData_ = nullptr;
        }
#endif

        if (clientSock_ >= 0)
        {
            close(clientSock_);
            clientSock_ = -1;
        }

        if (serverFd_ >= 0)
        {
            close(serverFd_);
            serverFd_ = -1;
        }

        initialized_ = false;
    }

    ExternalForceCommConfig config_;
    int                     numAtoms_;
    int                     serverFd_;        //!< Socket server file descriptor
    int                     clientSock_;      //!< Client socket file descriptor
    float*                  d_sharedData_;    //!< GPU memory: [pos, force, atom_types]
    bool                    initialized_;
};

// ExternalForceCommGpu public interface implementation

ExternalForceCommGpu::ExternalForceCommGpu(const ExternalForceCommConfig& config) :
    impl_(std::make_unique<Impl>(config))
{
}

ExternalForceCommGpu::~ExternalForceCommGpu() = default;

void ExternalForceCommGpu::initialize(int                         numAtoms,
                                     gmx::ArrayRef<const int>    atomTypes,
                                     int                         totalCharge,
                                     int                         multiplicity,
                                     const DeviceStream&         deviceStream)
{
    impl_->initialize(numAtoms, atomTypes, totalCharge, multiplicity, deviceStream);
}

void ExternalForceCommGpu::communicateGpu(const RVec*        d_x,
                                         RVec*              d_f,
                                         int                numAtoms,
                                         const DeviceStream& deviceStream,
                                         real*            h_externalenergy)
{
    impl_->communicateGpu(d_x, d_f, numAtoms, deviceStream, h_externalenergy);
}

} // namespace gmx
