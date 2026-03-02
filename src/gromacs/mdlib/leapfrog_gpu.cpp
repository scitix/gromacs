/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2019- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 *
 * \brief Implements Leap-Frog using CUDA
 *
 * This file contains backend-agnostic code for Leap-Frog integrator class on GPU,
 * including class initialization, and data-structures management.
 *
 * \author Artem Zhmurov <zhmurov@gmail.com>
 *
 * \ingroup module_mdlib
 */
#include "gmxpre.h"

#include "leapfrog_gpu.h"

#include <cassert>
#include <cmath>
#include <cstdio>

#include <algorithm>

#include "gromacs/gpu_utils/devicebuffer.h"
#include "gromacs/math/vec.h"
#include "gromacs/mdlib/leapfrog_gpu_internal.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/arrayref.h"

#include <iostream> 
#include <cuda_runtime.h>

namespace gmx
{

void LeapFrogGpu::integrate(DeviceBuffer<Float3>              d_x,
                            DeviceBuffer<Float3>              d_x0,
                            DeviceBuffer<Float3>              d_v,
                            const DeviceBuffer<Float3>        d_f,
                            const float                       dt,
                            const bool                        doTemperatureScaling,
                            gmx::ArrayRef<const t_grp_tcstat> tcstat,
                            const bool                        doParrinelloRahman,
                            const float                       dtPressureCouple,
                            const gmx::Matrix3x3&             prVelocityScalingMatrix)
{
    GMX_ASSERT(numAtoms_ > 0, "The number of atoms needs to be >0.");

    if (doTemperatureScaling)
    {
        GMX_ASSERT(checkDeviceBuffer(d_lambdas_, numTempScaleValues_),
                   "Number of temperature scaling factors changed since it was set for the "
                   "last time.");
        GMX_ASSERT(numTempScaleValues_ == ssize(h_lambdas_),
                   "Number of temperature scaling factors changed since it was set for the "
                   "last time.");

        for (int i = 0; i < numTempScaleValues_; i++)
        {
            h_lambdas_[i] = tcstat[i].lambda;
        }
        copyToDeviceBuffer(&d_lambdas_,
                           h_lambdas_.data(),
                           0,
                           numTempScaleValues_,
                           deviceStream_,
                           GpuApiCallBehavior::Async,
                           nullptr);
    }
    auto parrinelloRahmanVelocityScaling = ParrinelloRahmanVelocityScaling::No;
    if (doParrinelloRahman)
    {
        parrinelloRahmanVelocityScaling = ParrinelloRahmanVelocityScaling::Diagonal;
        GMX_ASSERT(prVelocityScalingMatrix(YY, XX) == 0 && prVelocityScalingMatrix(ZZ, XX) == 0
                           && prVelocityScalingMatrix(ZZ, YY) == 0 && prVelocityScalingMatrix(XX, YY) == 0
                           && prVelocityScalingMatrix(XX, ZZ) == 0 && prVelocityScalingMatrix(YY, ZZ) == 0,
                   "Fully anisotropic Parrinello-Rahman pressure coupling is not yet supported "
                   "in GPU version of Leap-Frog integrator.");
        prVelocityScalingMatrixDiagonal_ = Float3{ dtPressureCouple * prVelocityScalingMatrix(XX, XX),
                                                   dtPressureCouple * prVelocityScalingMatrix(YY, YY),
                                                   dtPressureCouple * prVelocityScalingMatrix(ZZ, ZZ) };
    }
// // //hclu 251107
// //  打印 GPU 上的力（在积分之前）
// Float3 h_f[numAtoms_];
// // 手动拷贝
// cudaMemcpy(h_f,
//             d_x,
//             numAtoms_ * sizeof(Float3),
//             cudaMemcpyDeviceToHost);

// std::cout << "====================\n";
// std::cout << "[LeapFrog GPU] position before integration:\n";
// const int numToPrint = std::min(5, numAtoms_);  // 只打印前5个原子
// for (int i = 0; i < numToPrint; ++i)
// {
//     std::cout << "  Atom " << i << ": x = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// }

// // print velocity:
// std::cout << "[LeapFrog GPU] velocity before integration:\n";
// cudaMemcpy(h_f,
//             d_v,
//             numAtoms_ * sizeof(Float3),
//             cudaMemcpyDeviceToHost);
// for (int i = 0; i < 10; ++i)
// {
//     std::cout << "  Atom " << i << ": v = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// }

// std::cout << "\n [LeapFrog GPU] Forces before integration:\n";
// // ⭐ 打印 GPU 上的力（在积分之前）
// // Float3 h_f[numAtoms_];
// // 手动拷贝
// cudaMemcpy(h_f,
//             d_f,
//             numAtoms_ * sizeof(Float3),
//             cudaMemcpyDeviceToHost);
// // const int numToPrint = std::min(5, numAtoms_);  // 只打印前5个原子
// for (int i = 0; i < 10; ++i)
// {
//     std::cout << "  Atom " << i << ": F = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// } // hclu

//         std::cout << "[LeapFrog GPU] Updating temperature scaling factors on GPU? "
//                   << (doTemperatureScaling ? "Yes" : "No") << std::endl;
//         std::cout << "lambda values:\n" ;
//         for (int i = 0; i < numTempScaleValues_; i++)
//         {
//             std::cout << "  Lambda  host " << i << ": " << tcstat[i].lambda << std::endl;
//         }

//         //print device lambda
//         float flambda;
//         cudaMemcpy(&flambda, d_lambdas_, 1 * sizeof(float), cudaMemcpyDeviceToHost);
//         std::cout << " lambda device: " <<  flambda << std::endl;

// std::cout << "====================\n";
// std::cout << "doTemperatureScaling: " << doTemperatureScaling << std::endl;


    launchLeapFrogKernel(numAtoms_,
                         d_x,
                         d_x0,
                         d_v,
                         d_f,
                         d_inverseMasses_,
                         dt,
                         doTemperatureScaling,
                         numTempScaleValues_,
                         d_tempScaleGroups_,
                         d_lambdas_,
                         parrinelloRahmanVelocityScaling,
                         prVelocityScalingMatrixDiagonal_,
                         deviceStream_);

// std::cout << "====================\n";
// std::cout << "[LeapFrog GPU] position after integration:\n";
// for (int i = 0; i < numToPrint; ++i)
// {
//     std::cout << "  Atom " << i << ": x = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// }

// print vocelity:
// std::cout << "[LeapFrog GPU] velocity after integration:\n";
// cudaMemcpy(h_f,
//             d_v,
//             numAtoms_ * sizeof(Float3),
//             cudaMemcpyDeviceToHost);
// for (int i = 0; i < 10; ++i)
// {
//     std::cout << "  Atom " << i << ": v = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// }

// std::cout << "\n [LeapFrog GPU] Forces after integration:\n";
// // 打印 GPU 上的力（在积分之前）
// // Float3 h_f[numAtoms_];
// // 手动拷贝
// cudaMemcpy(h_f,
//             d_f,
//             numAtoms_ * sizeof(Float3),
//             cudaMemcpyDeviceToHost);
// // const int numToPrint = std::min(5, numAtoms_);  // 只打印前5个原子
// for (int i = 0; i < 10; ++i)
// {
//     std::cout << "  Atom " << i << ": F = [" 
//               << h_f[i][0] << ", "
//               << h_f[i][1] << ", "
//               << h_f[i][2] << "]" << std::endl;
// } // hclu

}

LeapFrogGpu::LeapFrogGpu(const DeviceContext& deviceContext,
                         const DeviceStream&  deviceStream,
                         const int            numTempScaleValues) :
    deviceContext_(deviceContext),
    deviceStream_(deviceStream),
    numTempScaleValues_(numTempScaleValues),
    d_lambdas_(nullptr)
{
    numAtoms_ = 0;

    changePinningPolicy(&h_lambdas_, gmx::PinningPolicy::PinnedIfSupported);

    // If the temperature coupling is enabled, we need to make space for scaling factors
    if (numTempScaleValues_ > 0)
    {
        h_lambdas_.resize(numTempScaleValues_);
        reallocateDeviceBuffer(
                &d_lambdas_, numTempScaleValues_, &numLambdas_, &numLambdasAlloc_, deviceContext_);
    }
}

LeapFrogGpu::~LeapFrogGpu()
{
    // Wait for all the tasks to complete before freeing the memory. See #4519.
    deviceStream_.synchronize();
    freeDeviceBuffer(&d_inverseMasses_);
    freeDeviceBuffer(&d_lambdas_);
}

void LeapFrogGpu::set(const int                            numAtoms,
                      const ArrayRef<const real>           inverseMasses,
                      const ArrayRef<const unsigned short> tempScaleGroups)
{
    numAtoms_ = numAtoms;

    reallocateDeviceBuffer(
            &d_inverseMasses_, numAtoms_, &numInverseMasses_, &numInverseMassesAlloc_, deviceContext_);
    copyToDeviceBuffer(
            &d_inverseMasses_, inverseMasses.data(), 0, numAtoms_, deviceStream_, GpuApiCallBehavior::Sync, nullptr);

    // Temperature scale group map only used if there are more than one group
    if (numTempScaleValues_ > 1)
    {
        reallocateDeviceBuffer(
                &d_tempScaleGroups_, numAtoms_, &numTempScaleGroups_, &numTempScaleGroupsAlloc_, deviceContext_);
        copyToDeviceBuffer(&d_tempScaleGroups_,
                           tempScaleGroups.data(),
                           0,
                           numAtoms_,
                           deviceStream_,
                           GpuApiCallBehavior::Sync,
                           nullptr);
    }
}

} // namespace gmx
