/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 *
 * @file cartesian_damping_factorization_test.cpp
 * @brief Public factorization admission, dissipativity and row-local fallback regressions.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "nvidia/srl/controllers/controllers.hpp"

#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace {
namespace ctl = nvidia::srl::controllers;
using Block = ctl::CartesianDampingFactorizationDesign;
constexpr std::size_t kDim = 6;
constexpr std::size_t kBatch = 2;
const std::uint64_t kRejected =
    ctl::status_bit(ctl::StatusFlag::kInvalidInput) | ctl::status_bit(ctl::StatusFlag::kSafeMode);

void require_ok(const ctl::Result result) {
  if (!result.ok()) throw std::runtime_error(result.message);
}

// Test-owned allocations and stream; no device availability skips in a CUDA build.
class Runtime {
 public:
  explicit Runtime(const ctl::Device device) : device_(device) {
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    if (device_ == ctl::Device::kCuda) {
      check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
#endif
  }
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() {
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    if (capturing_) cudaStreamEndCapture(stream_, &graph_);
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    release_graph();
    for (void* allocation : allocations_) cudaFree(allocation);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
#endif
  }

  ctl::ExecutionContext context() const {
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    return {stream_};
#else
    return {};
#endif
  }

  template <typename T, std::size_t Size>
  T* allocate(std::array<T, Size>& host) {
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    if (device_ == ctl::Device::kCuda) {
      T* pointer = nullptr;
      check(cudaMalloc(reinterpret_cast<void**>(&pointer), sizeof(host)));
      allocations_.push_back(pointer);
      return pointer;
    }
#endif
    return host.data();
  }

  template <typename T, std::size_t Size>
  void upload(const std::array<T, Size>& host, T* pointer) {
    if (device_ == ctl::Device::kCpu) {
      if (pointer != host.data()) std::copy(host.begin(), host.end(), pointer);
      return;
    }
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    check(cudaMemcpyAsync(pointer, host.data(), sizeof(host), cudaMemcpyHostToDevice, stream_));
#endif
  }

  template <typename T, std::size_t Size>
  void download(T* pointer, std::array<T, Size>* host) {
    if (device_ == ctl::Device::kCpu) {
      if (pointer != host->data()) std::copy_n(pointer, Size, host->begin());
      return;
    }
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    check(cudaMemcpyAsync(host->data(), pointer, sizeof(*host), cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
#endif
  }

  template <typename Function>
  ctl::Result captured_step(Function step) {
    if (device_ == ctl::Device::kCpu) return step();
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
    // Uploads, parameter changes and prior observations precede capture on the owned stream.
    check(cudaStreamSynchronize(stream_));
    release_graph();
    check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    capturing_ = true;
    const ctl::Result result = step();
    check(cudaStreamEndCapture(stream_, &graph_));
    capturing_ = false;
    check(cudaGraphInstantiate(&executable_, graph_, nullptr, nullptr, 0));
    check(cudaGraphLaunch(executable_, stream_));
    return result;
#else
    return {ctl::ResultCode::kBackendUnavailable, "CUDA test requires a CUDA build"};
#endif
  }

 private:
  ctl::Device device_;
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
  static void check(const cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
  void release_graph() {
    if (executable_ != nullptr) cudaGraphExecDestroy(executable_);
    if (graph_ != nullptr) cudaGraphDestroy(graph_);
    executable_ = nullptr;
    graph_ = nullptr;
  }
  cudaStream_t stream_{nullptr};
  cudaGraph_t graph_{nullptr};
  cudaGraphExec_t executable_{nullptr};
  bool capturing_{false};
  std::vector<void*> allocations_;
#endif
};

template <typename T, std::size_t Size>
struct Buffer {
  std::array<T, Size> host{};
  T* pointer;
  explicit Buffer(Runtime& runtime) : pointer(runtime.allocate(host)) {}
};

template <typename T>
struct Fixture {
  Runtime runtime;
  ctl::Device device;
  bool per_batch;
  Buffer<T, kBatch * kDim * kDim> mass{runtime}, stiffness{runtime};
  Buffer<T, kBatch * kDim> factors{runtime}, error{runtime}, command{runtime}, history{runtime};
  Buffer<std::uint64_t, kBatch> status{runtime}, parameter_status{runtime}, hold_count{runtime};
  Buffer<std::uint8_t, kBatch> valid{runtime}, mask{runtime};
  Block controller;

  Fixture(const ctl::Device backend, const bool batched, const ctl::SafeOutputPolicy policy)
      : runtime(backend), device(backend), per_batch(batched) {
    for (std::size_t env = 0; env < kBatch; ++env) {
      for (std::size_t axis = 0; axis < kDim; ++axis) {
        mass.host[env * 36 + axis * 7] = axis == 1 ? T{100} : T{1};
        stiffness.host[env * 36 + axis * 7] = T{1};
      }
    }
    factors.host.fill(T{1});
    error.host.fill(T{1});
    runtime.upload(factors.host, factors.pointer);
    const ctl::ControllerConfig config{
        device, ctl::dtype_for<T>(), kBatch, 7, {policy, 2}, ctl::CartesianFrame::kRobotBase};
    ctl::Requirements requirements{};
    require_ok(Block::requirements(config, &requirements));
    const Block::Storage storage{{ctl::write_view(command.pointer, device, kBatch, kDim),
                                  {parameter_status.pointer, kBatch, device},
                                  {status.pointer, kBatch, device},
                                  {ctl::write_view(history.pointer, device, kBatch, kDim),
                                   ctl::write_view(valid.pointer, device, kBatch),
                                   ctl::write_view(hold_count.pointer, device, kBatch)}},
                                 {},
                                 {}};
    require_ok(controller.prepare(config, parameters(), storage, runtime.context()));
    require_ok(controller.reset({}, runtime.context()));
  }

  Block::Parameters parameters() const {
    return {{per_batch ? ctl::read_view(factors.pointer, device, kBatch, kDim)
                       : ctl::read_view(factors.pointer, device, kDim),
             per_batch ? ctl::ParameterBatching::kPerBatch : ctl::ParameterBatching::kShared}};
  }
  void apply_parameters() {
    runtime.upload(factors.host, factors.pointer);
    require_ok(controller.apply_parameters(parameters(), runtime.context()));
  }
  void leading_stiffness(const T a, const T b, const T c, const std::size_t env = 0) {
    stiffness.host[env * 36] = a;
    stiffness.host[env * 36 + 1] = stiffness.host[env * 36 + 6] = b;
    stiffness.host[env * 36 + 7] = c;
  }
  ctl::Result step() {
    runtime.upload(mass.host, mass.pointer);
    runtime.upload(stiffness.host, stiffness.pointer);
    runtime.upload(error.host, error.pointer);
    const ctl::Result result = runtime.captured_step([this] {
      return controller.step({ctl::read_view(error.pointer, device, kBatch, kDim),
                              ctl::read_view(mass.pointer, device, kBatch, kDim, kDim),
                              ctl::read_view(stiffness.pointer, device, kBatch, kDim, kDim)},
                             runtime.context());
    });
    runtime.download(command.pointer, &command.host);
    runtime.download(status.pointer, &status.host);
    runtime.download(history.pointer, &history.host);
    runtime.download(valid.pointer, &valid.host);
    runtime.download(hold_count.pointer, &hold_count.host);
    return result;
  }
};

std::vector<ctl::Device> backends() {
  std::vector<ctl::Device> devices{ctl::Device::kCpu};
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
  devices.push_back(ctl::Device::kCuda);
#endif
  return devices;
}

template <typename T>
class CartesianDampingFactorizationTest : public ::testing::Test {};
using ScalarTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(CartesianDampingFactorizationTest, ScalarTypes);

TYPED_TEST(CartesianDampingFactorizationTest, IndefiniteMatrixRejectsIndependentlyOfVelocity) {
  using T = TypeParam;
  // Independent quadratic-form witness: v=(1,-0.2), v^T [[2,22],[22,100]] v=-2.8.
  EXPECT_NEAR(2.0 - 2.0 * 22.0 * 0.2 + 100.0 * 0.04, -2.8, 1e-14);
  for (const ctl::Device device : backends()) {
    for (const bool batched : {false, true}) {
      for (const T velocity : {T{0}, T{1}}) {
        Fixture<T> fixture(device, batched, ctl::SafeOutputPolicy::kZero);
        fixture.leading_stiffness(T{5}, T{12}, T{29});
        fixture.error.host.fill(velocity);
        ASSERT_TRUE(fixture.step().ok());
        EXPECT_EQ(fixture.status.host[0],
                  kRejected | ctl::status_bit(ctl::StatusFlag::kNoValidOutput));
        EXPECT_EQ(fixture.status.host[1], 0U);
        for (std::size_t axis = 0; axis < kDim; ++axis) {
          EXPECT_EQ(fixture.command.host[axis], T{0});
          EXPECT_NEAR(fixture.command.host[kDim + axis],
                      (axis == 1 ? T{20} : T{2}) * velocity,
                      128 * std::numeric_limits<T>::epsilon());
        }
      }
    }
  }
}

TYPED_TEST(CartesianDampingFactorizationTest, StructuralFailureReturnsAnError) {
  using T = TypeParam;
  for (const ctl::Device device : backends()) {
    Fixture<T> fixture(device, false, ctl::SafeOutputPolicy::kZero);
    const ctl::Result result = fixture.controller.step(
        {ctl::read_view(fixture.error.pointer, device, kBatch, kDim - 1),
         ctl::read_view(fixture.mass.pointer, device, kBatch, kDim, kDim),
         ctl::read_view(fixture.stiffness.pointer, device, kBatch, kDim, kDim)},
        fixture.runtime.context());
    EXPECT_FALSE(result.ok());
  }
}

TYPED_TEST(CartesianDampingFactorizationTest, AcceptedNoncommutingMatrixAndStationaryPower) {
  using T = TypeParam;
  for (const ctl::Device device : backends()) {
    for (const bool batched : {false, true}) {
      Fixture<T> fixture(device, batched, ctl::SafeOutputPolicy::kZero);
      fixture.leading_stiffness(T{2}, T{6}, T{26});
      std::array<double, 36> reconstructed{};
      for (std::size_t col = 0; col < kDim; ++col) {
        fixture.error.host.fill(T{0});
        fixture.error.host[col] = T{1};
        ASSERT_TRUE(fixture.step().ok());
        ASSERT_EQ(fixture.status.host[0], 0U);
        for (std::size_t row = 0; row < kDim; ++row) {
          const double expected = row == col       ? (row == 1 ? 100.0 : 2.0)
                                  : row + col == 1 ? 11.0
                                                   : 0.0;
          reconstructed[row * kDim + col] = fixture.command.host[row];
          EXPECT_NEAR(
              fixture.command.host[row], expected, 128 * std::numeric_limits<T>::epsilon() * 100);
        }
      }
      // The leading principal minor is 200-121=79 > 0; all other axes have D_ii=2.
      EXPECT_GT(reconstructed[0] * reconstructed[7] - reconstructed[1] * reconstructed[6], 0);
      fixture.error.host.fill(T{0});
      fixture.error.host[0] = T{-1};
      fixture.error.host[1] = static_cast<T>(0.2);
      ASSERT_TRUE(fixture.step().ok());
      EXPECT_LT(fixture.command.host[0] - 0.2 * fixture.command.host[1], 0);
    }
  }
}

TYPED_TEST(CartesianDampingFactorizationTest, CommutingAndSemidefiniteCasesRetainTheHeuristic) {
  using T = TypeParam;
  for (const ctl::Device device : backends()) {
    for (const bool batched : {false, true}) {
      for (int scenario = 0; scenario < 5; ++scenario) {
        SCOPED_TRACE(scenario);
        Fixture<T> fixture(device, batched, ctl::SafeOutputPolicy::kZero);
        std::array<T, 36> expected{};
        for (std::size_t axis = 0; axis < kDim; ++axis) {
          expected[axis * 7] = axis == 1 ? T{20} : T{2};
        }
        if (scenario == 0) {
          // Commuting diagonal inputs, unequal nonnegative coordinate factors.
          for (std::size_t axis = 0; axis < kDim; ++axis) {
            const T root_m = static_cast<T>(axis + 1);
            const T root_k = static_cast<T>(kDim - axis);
            fixture.mass.host[axis * 7] = root_m * root_m;
            fixture.stiffness.host[axis * 7] = root_k * root_k;
            fixture.factors.host[axis] = root_m / T{4};
            expected[axis * 7] = T{2} * root_m * root_k * fixture.factors.host[axis];
          }
        } else if (scenario == 1) {
          // Dense commuting roots [[2,1],[1,2]] and [[3,1],[1,3]].
          fixture.mass.host[0] = fixture.mass.host[7] = T{5};
          fixture.mass.host[1] = fixture.mass.host[6] = T{4};
          fixture.leading_stiffness(T{10}, T{6}, T{10});
          expected[0] = expected[7] = T{14};
          expected[1] = expected[6] = T{10};
        } else if (scenario == 2) {
          fixture.factors.host.fill(T{0});
          expected.fill(T{0});
        } else if (scenario == 3) {
          fixture.stiffness.host.fill(T{0});
          expected.fill(T{0});
        } else {
          fixture.stiffness.host[0] = T{0};
          expected[0] = T{0};
        }
        fixture.apply_parameters();
        for (std::size_t col = 0; col < kDim; ++col) {
          fixture.error.host.fill(T{0});
          fixture.error.host[col] = T{1};
          ASSERT_TRUE(fixture.step().ok());
          EXPECT_EQ(fixture.status.host[0], 0U);
          EXPECT_EQ(fixture.status.host[1], 0U);
          for (std::size_t row = 0; row < kDim; ++row) {
            EXPECT_NEAR(fixture.command.host[row],
                        expected[row * kDim + col],
                        128 * std::numeric_limits<T>::epsilon() * 100);
          }
        }
      }
    }
  }
}

TYPED_TEST(CartesianDampingFactorizationTest, HistoryBudgetRecoveryReapplicationAndSelectiveReset) {
  using T = TypeParam;
  for (const ctl::Device device : backends()) {
    for (const bool batched : {false, true}) {
      for (const ctl::SafeOutputPolicy policy :
           {ctl::SafeOutputPolicy::kZero, ctl::SafeOutputPolicy::kHoldLastValid}) {
        Fixture<T> fixture(device, batched, policy);
        fixture.leading_stiffness(T{5}, T{12}, T{29});
        ASSERT_TRUE(fixture.step().ok());
        EXPECT_EQ(fixture.status.host[0],
                  kRejected | ctl::status_bit(ctl::StatusFlag::kNoValidOutput));
        fixture.leading_stiffness(T{2}, T{6}, T{26});
        ASSERT_TRUE(fixture.step().ok());
        const auto baseline = fixture.command.host;
        fixture.leading_stiffness(T{5}, T{12}, T{29});
        for (std::uint64_t failure = 1; failure <= 3; ++failure) {
          ASSERT_TRUE(fixture.step().ok());
          const bool held = policy == ctl::SafeOutputPolicy::kHoldLastValid && failure <= 2;
          const std::uint64_t extra = policy == ctl::SafeOutputPolicy::kZero
                                          ? 0U
                                          : ctl::status_bit(held ? ctl::StatusFlag::kOutputHeld
                                                                 : ctl::StatusFlag::kHoldExpired);
          EXPECT_EQ(fixture.status.host[0], kRejected | extra);
          EXPECT_EQ(fixture.status.host[1], 0U);
          EXPECT_EQ(fixture.hold_count.host[0], failure);
          EXPECT_EQ(fixture.hold_count.host[1], 0U);
          EXPECT_EQ(fixture.valid.host[0], 1U);
          EXPECT_EQ(fixture.history.host, baseline);
          for (std::size_t axis = 0; axis < kDim; ++axis) {
            EXPECT_EQ(fixture.command.host[axis], held ? baseline[axis] : T{0});
            EXPECT_EQ(fixture.command.host[kDim + axis], baseline[kDim + axis]);
          }
          // Reapplying factors does not erase history or replenish the hold budget.
          fixture.apply_parameters();
        }
        fixture.leading_stiffness(T{2}, T{6}, T{26});
        fixture.error.host.fill(T{2});
        ASSERT_TRUE(fixture.step().ok());
        EXPECT_EQ(fixture.status.host[0], 0U);
        EXPECT_EQ(fixture.hold_count.host[0], 0U);
        for (std::size_t axis = 0; axis < kDim; ++axis) {
          EXPECT_EQ(fixture.command.host[axis], T{2} * baseline[axis]);
        }
        fixture.mask.host = {1U, 0U};
        fixture.runtime.upload(fixture.mask.host, fixture.mask.pointer);
        ASSERT_TRUE(fixture.controller
                        .reset({ctl::read_view(fixture.mask.pointer, device, kBatch)},
                               fixture.runtime.context())
                        .ok());
        fixture.leading_stiffness(T{5}, T{12}, T{29});
        ASSERT_TRUE(fixture.step().ok());
        EXPECT_EQ(fixture.status.host[0],
                  kRejected | ctl::status_bit(ctl::StatusFlag::kNoValidOutput));
        EXPECT_EQ(fixture.valid.host[0], 0U);
        EXPECT_EQ(fixture.valid.host[1], 1U);
        EXPECT_EQ(fixture.status.host[1], 0U);
      }
    }
  }
}

TYPED_TEST(CartesianDampingFactorizationTest, RoundedRelativePsdBoundaryScalesWithFactors) {
  using T = TypeParam;
  const long double epsilon = std::numeric_limits<T>::epsilon();
  const long double eta = 54 * epsilon / (1 - 6 * epsilon);
  for (const ctl::Device device : backends()) {
    for (const bool batched : {false, true}) {
      for (const long double multiple : {0.25L, 2.0L}) {
        for (const int exponent : {-8, 0, 8}) {
          Fixture<T> fixture(device, batched, ctl::SafeOutputPolicy::kZero);
          const long double delta = 102 * multiple * eta / (1 - multiple * eta);
          const long double b = std::sqrt((2 + delta) * (100 + delta)) / 11;
          const T a = static_cast<T>(1 + b * b);
          const T off = static_cast<T>(6 * b);
          const T c = static_cast<T>(25 + b * b);
          fixture.leading_stiffness(a, off, c);
          const T factor = std::ldexp(T{1}, exponent);
          fixture.factors.host.fill(factor);
          fixture.apply_parameters();
          // Independent closed-form 2x2 square root of the rounded input, in long double.
          const long double root_det =
              std::sqrt(static_cast<long double>(a) * c - static_cast<long double>(off) * off);
          const long double divisor = std::sqrt(a + static_cast<long double>(c) + 2 * root_det);
          const long double d00 = 2 * (a + root_det) / divisor * factor;
          const long double d01 = 11 * off / divisor * factor;
          const long double d11 = 20 * (c + root_det) / divisor * factor;
          const long double largest = (d00 + d11 + std::hypot(d00 - d11, 2 * d01)) / 2;
          const long double smallest = (d00 * d11 - d01 * d01) / largest;
          const long double margin = smallest + eta * largest;
          const long double oracle_error =
              16 * std::numeric_limits<long double>::epsilon() * largest;
          ASSERT_GT(std::abs(margin), oracle_error);
          ASSERT_EQ(margin > 0, multiple < 1);
          ASSERT_TRUE(fixture.step().ok());
          if (margin > 0) {
            EXPECT_EQ(fixture.status.host[0], 0U);
            EXPECT_NEAR(fixture.command.host[0],
                        static_cast<double>(d00 + d01),
                        static_cast<double>(128 * epsilon * largest));
          } else {
            EXPECT_EQ(fixture.status.host[0],
                      kRejected | ctl::status_bit(ctl::StatusFlag::kNoValidOutput));
            for (std::size_t axis = 0; axis < kDim; ++axis)
              EXPECT_EQ(fixture.command.host[axis], T{0});
          }
        }
      }
    }
  }
}
#ifdef NVIDIASRLCONTROLLERS_ENABLE_CUDA
TYPED_TEST(CartesianDampingFactorizationTest, CudaGraphReplayMatchesCpuStatusOutputAndHistory) {
  using T = TypeParam;
  for (const bool batched : {false, true}) {
    for (const ctl::SafeOutputPolicy policy :
         {ctl::SafeOutputPolicy::kZero, ctl::SafeOutputPolicy::kHoldLastValid}) {
      Fixture<T> cpu(ctl::Device::kCpu, batched, policy);
      Fixture<T> cuda(ctl::Device::kCuda, batched, policy);
      for (const bool reject : {true, false, true, true, true, false}) {
        cpu.leading_stiffness(reject ? T{5} : T{2}, reject ? T{12} : T{6}, reject ? T{29} : T{26});
        cuda.stiffness.host = cpu.stiffness.host;
        ASSERT_TRUE(cpu.step().ok());
        ASSERT_TRUE(cuda.step().ok());
        EXPECT_EQ(cpu.status.host, cuda.status.host);
        EXPECT_EQ(cpu.valid.host, cuda.valid.host);
        EXPECT_EQ(cpu.hold_count.host, cuda.hold_count.host);
        for (std::size_t index = 0; index < kBatch * kDim; ++index) {
          EXPECT_NEAR(cpu.command.host[index],
                      cuda.command.host[index],
                      128 * std::numeric_limits<T>::epsilon() * 128);
          EXPECT_NEAR(cpu.history.host[index],
                      cuda.history.host[index],
                      128 * std::numeric_limits<T>::epsilon() * 128);
        }
      }
    }
  }
}
#endif

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
