/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 *
 * @file modal_damping_cuda_dispatch_test.cpp
 * @brief Check modal torque on the generic and warp-specialized CUDA paths.
 */

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

#include "tensor/joint_blocks_cuda.hpp"

namespace {

namespace ctl = nvidia::srl::controllers;
namespace tensor = ctl::detail::tensor;
using tensor::internal::JointImpedanceCudaLaunchPlan;
using tensor::internal::JointImpedanceCudaRoute;
constexpr auto kCuda = ctl::Device::kCuda;

template <typename T>
class ManagedBuffer {
 public:
  explicit ManagedBuffer(const std::size_t count)
      : status_(cudaMallocManaged(reinterpret_cast<void**>(&data_), count * sizeof(T))) {}
  ManagedBuffer(const ManagedBuffer&) = delete;
  ManagedBuffer& operator=(const ManagedBuffer&) = delete;
  ~ManagedBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  T* data() const { return data_; }
  cudaError_t status() const { return status_; }

 private:
  T* data_{nullptr};
  cudaError_t status_;
};

class Stream {
 public:
  Stream() : status_(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)) {}
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() {
    if (stream_ != nullptr) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
  }

  cudaStream_t get() const { return stream_; }
  cudaError_t status() const { return status_; }

 private:
  cudaStream_t stream_{nullptr};
  cudaError_t status_;
};

std::size_t optimized_capacity(const std::size_t dim) {
  if (dim == 1 || dim == 2 || dim == 4 || (dim > 8 && dim < 12) || dim == 13 || dim == 15) {
    return 0;
  }
  return dim <= 16 ? dim : (dim + 3) / 4 * 4;
}

template <typename Scalar>
int maximum_warps(const std::size_t capacity) {
  if (capacity <= 8) {
    return 8;
  }
  if constexpr (std::is_same_v<Scalar, float>) {
    return capacity <= 16 ? 8 : (capacity <= 24 ? 4 : 2);
  }
  return capacity <= 16 ? 4 : (capacity <= 24 ? 2 : 1);
}

template <typename Scalar>
void check_dispatches(const std::size_t dim,
                      const std::size_t batch,
                      const bool per_batch,
                      const bool extreme) {
  constexpr bool kFloat = std::is_same_v<Scalar, float>;
  constexpr double kTolerance = kFloat ? 5e-4 : 1e-10;
  const auto dtype = ctl::dtype_for<Scalar>();
  const std::size_t gain_rows = per_batch ? batch : 1;
  ManagedBuffer<Scalar> stiffness(gain_rows * dim * dim), ratios(gain_rows * dim);
  ManagedBuffer<Scalar> mass(batch * dim * dim), zero(batch * dim), velocity(batch * dim);
  ManagedBuffer<Scalar> answer(batch * dim);
  ManagedBuffer<std::uint64_t> parameter_status(batch), status(batch);
  ASSERT_EQ(stiffness.status(), cudaSuccess);
  ASSERT_EQ(ratios.status(), cudaSuccess);
  ASSERT_EQ(mass.status(), cudaSuccess);
  ASSERT_EQ(zero.status(), cudaSuccess);
  ASSERT_EQ(velocity.status(), cudaSuccess);
  ASSERT_EQ(answer.status(), cudaSuccess);
  ASSERT_EQ(parameter_status.status(), cudaSuccess);
  ASSERT_EQ(status.status(), cudaSuccess);
  Stream stream;
  ASSERT_EQ(stream.status(), cudaSuccess);
  const tensor::ScopedTensorExecutionContext context{{stream.get()}};

  const Scalar near_max = std::scalbn(Scalar{1}, std::numeric_limits<Scalar>::max_exponent - 1);
  std::fill_n(stiffness.data(), gain_rows * dim * dim, Scalar{0});
  std::fill_n(mass.data(), batch * dim * dim, Scalar{0});
  std::fill_n(velocity.data(), batch * dim, Scalar{0});
  std::fill_n(zero.data(), batch * dim, Scalar{0});
  for (std::size_t env = 0; env < gain_rows; ++env) {
    Scalar* matrix = stiffness.data() + env * dim * dim;
    for (std::size_t axis = 0; axis < dim; ++axis) {
      const double frequency = static_cast<double>(dim - axis + 2);
      matrix[axis * dim + axis] = extreme ? Scalar{1} : static_cast<Scalar>(frequency * frequency);
      ratios.data()[env * dim + axis] =
          extreme && axis == 0 ? near_max : static_cast<Scalar>(0.25 * (axis + 1) * (1 + env % 3));
    }
    if (!extreme && dim > 1) {
      matrix[0] = static_cast<Scalar>(10.6);
      matrix[1] = matrix[dim] = static_cast<Scalar>(1.7);
      matrix[dim + 1] = static_cast<Scalar>(0.65);
    }
  }
  for (std::size_t env = 0; env < batch; ++env) {
    Scalar* matrix = mass.data() + env * dim * dim;
    for (std::size_t axis = 0; axis < dim; ++axis) {
      matrix[axis * dim + axis] = 1;
      velocity.data()[env * dim + axis] =
          extreme ? Scalar{0} : static_cast<Scalar>(0.125 * (1 + (axis + env) % 3));
    }
    if (extreme) {
      velocity.data()[env * dim] = env % 2 == 0 ? Scalar{0.25} : Scalar{1};
    } else if (dim > 1) {
      matrix[0] = 4;
      matrix[1] = matrix[dim] = 2;
      matrix[dim + 1] = 2;
    }
  }

  const tensor::ParameterView entries[] = {
      {"stiffness_matrix",
       per_batch ? ctl::read_view(stiffness.data(), kCuda, batch, dim, dim)
                 : ctl::read_view(stiffness.data(), kCuda, dim, dim),
       !per_batch},
      {"damping_factors",
       per_batch ? ctl::read_view(ratios.data(), kCuda, batch, dim)
                 : ctl::read_view(ratios.data(), kCuda, dim),
       !per_batch},
  };
  const tensor::ParameterSetView parameters{entries, 2};
  ASSERT_TRUE(tensor::apply_joint_impedance_parameters_cuda(
                  parameters, batch, dim, {parameter_status.data(), batch, kCuda})
                  .ok());
  const auto zeros = ctl::read_view(zero.data(), kCuda, batch, dim);
  const auto velocities = ctl::read_view(velocity.data(), kCuda, batch, dim);
  const auto masses = ctl::read_view(mass.data(), kCuda, batch, dim, dim);
  const auto output = ctl::write_view(answer.data(), kCuda, batch, dim);
  const ctl::StatusView parameter_flags{parameter_status.data(), batch, kCuda};
  const ctl::MutableStatusView flags{status.data(), batch, kCuda};

  const std::size_t capacity = optimized_capacity(dim);
  const auto automatic = tensor::internal::joint_impedance_cuda_launch_plan(dtype, dim);
  const bool use_profile =
      capacity != 0 && tensor::internal::joint_impedance_cuda_build_sm() == 110;
  EXPECT_EQ(automatic.route,
            use_profile ? JointImpedanceCudaRoute::kOptimized : JointImpedanceCudaRoute::kGeneric);
  if (use_profile) {
    EXPECT_EQ(automatic.capacity, capacity);
    EXPECT_GE(automatic.warps_per_block, 1);
    EXPECT_LE(automatic.warps_per_block, maximum_warps<Scalar>(capacity));
  }
  std::vector<JointImpedanceCudaLaunchPlan> plans = {{JointImpedanceCudaRoute::kGeneric},
                                                     {JointImpedanceCudaRoute::kAuto}};
  if (capacity != 0) {
    for (int warps = 1; warps <= maximum_warps<Scalar>(capacity); warps *= 2) {
      plans.push_back({JointImpedanceCudaRoute::kOptimized, capacity, warps});
    }
  }
  for (const auto plan : plans) {
    const auto actual = plan.route == JointImpedanceCudaRoute::kAuto ? automatic : plan;
    const auto result =
        plan.route == JointImpedanceCudaRoute::kOptimized
            ? tensor::internal::step_joint_impedance_controller_cuda_with_launch_plan(
                  zeros,
                  velocities,
                  zeros,
                  masses,
                  parameters,
                  parameter_flags,
                  output,
                  flags,
                  plan)
            : tensor::internal::step_joint_impedance_controller_cuda_with_route(zeros,
                                                                                velocities,
                                                                                zeros,
                                                                                masses,
                                                                                parameters,
                                                                                parameter_flags,
                                                                                output,
                                                                                flags,
                                                                                plan.route);
    ASSERT_TRUE(result.ok()) << result.message;
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    std::cout << (kFloat ? "float32" : "float64") << " dim=" << dim << " batch=" << batch
              << " gains=" << (per_batch ? "per_batch" : "shared")
              << " policy=" << static_cast<int>(plan.route)
              << " route=" << static_cast<int>(actual.route) << " capacity=" << actual.capacity
              << " warps=" << actual.warps_per_block << " extreme=" << extreme << '\n';

    for (std::size_t env = 0; env < batch; ++env) {
      SCOPED_TRACE(env);
      EXPECT_EQ(parameter_status.data()[env], 0U);
      const Scalar* v = velocity.data() + env * dim;
      const Scalar* zeta = ratios.data() + (per_batch ? env * dim : 0);
      const Scalar* torque = answer.data() + env * dim;
      if (extreme) {
        if (env % 2 == 0) {
          EXPECT_EQ(status.data()[env], 0U);
          EXPECT_EQ(torque[0], near_max / 2);
        } else {
          EXPECT_TRUE(ctl::has_status_flag(status.data()[env], ctl::StatusFlag::kSafeMode));
          EXPECT_TRUE(ctl::has_status_flag(status.data()[env], ctl::StatusFlag::kInvalidInput));
          EXPECT_TRUE(ctl::has_status_flag(status.data()[env], ctl::StatusFlag::kInvalidParameter));
          EXPECT_EQ(torque[0], 0);
        }
        for (std::size_t axis = 1; axis < dim; ++axis) {
          EXPECT_EQ(torque[axis], 0);
        }
        continue;
      }
      EXPECT_EQ(status.data()[env], 0U);
      if (dim > 1) {
        // Leading columns of L U are (1.2, 1.4) and (-1.6, -0.2).
        const double first = zeta[0] * (1.2 * v[0] + 1.4 * v[1]);
        const double second = 4 * zeta[1] * (-1.6 * v[0] - 0.2 * v[1]);
        EXPECT_NEAR(torque[0], 1.2 * first - 1.6 * second, kTolerance * 16);
        EXPECT_NEAR(torque[1], 1.4 * first - 0.2 * second, kTolerance * 16);
      }
      for (std::size_t axis = dim > 1 ? 2 : 0; axis < dim; ++axis) {
        const std::size_t rank = dim > 1 ? dim + 1 - axis : 0;
        const double expected = 2.0 * (dim - axis + 2) * zeta[rank] * v[axis];
        EXPECT_NEAR(torque[axis], expected, kTolerance * std::max(1.0, std::fabs(expected)));
      }
    }
  }
}

template <typename Scalar>
class ModalDampingCudaDispatchTest : public testing::Test {};
using FloatingTypes = testing::Types<float, double>;
TYPED_TEST_SUITE(ModalDampingCudaDispatchTest, FloatingTypes);

TYPED_TEST(ModalDampingCudaDispatchTest, SupportedRoutes) {
  int device = -1;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(device, 0);
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
  std::cout << properties.name << " sm=" << properties.major << properties.minor
            << " build_sm=" << tensor::internal::joint_impedance_cuda_build_sm() << '\n';
  for (std::size_t dim = 1; dim <= 32; ++dim) {
    if (dim <= 4 || optimized_capacity(dim) != 0) {
      check_dispatches<TypeParam>(dim, 17, false, false);
      check_dispatches<TypeParam>(dim, 17, true, false);
    }
  }
}

TYPED_TEST(ModalDampingCudaDispatchTest, FinalTorqueDefinesRepresentability) {
  check_dispatches<TypeParam>(6, 17, false, true);
  check_dispatches<TypeParam>(6, 17, true, true);
}

}  // namespace
