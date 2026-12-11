/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 *
 * @file modal_damping_test.cpp
 * @brief Verify modal ordering, dissipativity and floating-point range.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "nvidia/srl/controllers/controllers.hpp"
#include "tensor/modal_damping.hpp"

namespace {

namespace ctl = nvidia::srl::controllers;
namespace modal = ctl::detail::tensor::internal;
constexpr auto kCpu = ctl::Device::kCpu;
constexpr std::size_t kDim = 6;

template <typename Scalar>
class ModalDampingTest : public testing::Test {};

using FloatingTypes = testing::Types<float, double>;
TYPED_TEST_SUITE(ModalDampingTest, FloatingTypes);

TEST(ModalDampingOrderingTest, StableIndicesAndRanks) {
  constexpr double eigenvalues[] = {4, 1, 4, 0, 1};
  std::size_t order[5];
  modal::sort_modal_columns(eigenvalues, 5, order);
  const std::array<std::size_t, 5> expected{3, 1, 4, 0, 2};
  for (std::size_t rank = 0; rank < expected.size(); ++rank) {
    EXPECT_EQ(order[rank], expected[rank]);
    EXPECT_EQ(modal::modal_rank(eigenvalues, 5, expected[rank]), rank);
  }

  // A non-self-inverse permutation distinguishes column order from rank.
  constexpr double spectrum[] = {3, 1, 2};
  constexpr std::size_t kStride = 5;
  const double basis[] = {1, 0, 0, 99, 99, 0, 1, 0, 99, 99, 0, 0, 1, 99, 99};
  const double ratios[] = {1, 2, 3};
  std::array<double, 3 * kStride> output{};
  modal::assemble_modal_damping<3>(basis, spectrum, 1.0, ratios, output.data(), kStride, 3);
  EXPECT_NEAR(output[0], 6 * std::sqrt(3.0), 1e-14);
  EXPECT_DOUBLE_EQ(output[kStride + 1], 2);
  EXPECT_NEAR(output[2 * kStride + 2], 4 * std::sqrt(2.0), 1e-14);
  for (std::size_t row = 0; row < 3; ++row) {
    EXPECT_DOUBLE_EQ(output[row * kStride + 3], 0);
    EXPECT_DOUBLE_EQ(output[row * kStride + 4], 0);
  }
}

template <typename Scalar, typename Block>
void check_coupled_public_damping() {
  const double tolerance = std::is_same_v<Scalar, float> ? 5e-4 : 1e-10;
  // L = [[2, 0], [1, 1]] and U = [[0.6, -0.8], [0.8, 0.6]] on the leading block.
  // The corresponding frequencies are 0.5 and 2 rad/s. The remaining axes have
  // unit mass and increasing frequencies starting at 3 rad/s.
  std::array<Scalar, kDim * kDim> mass{}, stiffness{};
  mass[0] = 4;
  mass[1] = mass[kDim] = 2;
  mass[kDim + 1] = 2;
  stiffness[0] = static_cast<Scalar>(10.6);
  stiffness[1] = stiffness[kDim] = static_cast<Scalar>(1.7);
  stiffness[kDim + 1] = static_cast<Scalar>(0.65);
  for (std::size_t axis = 2; axis < kDim; ++axis) {
    mass[axis * kDim + axis] = 1;
    stiffness[axis * kDim + axis] = static_cast<Scalar>((axis + 1) * (axis + 1));
  }
  const auto mass_before = mass;
  const auto stiffness_before = stiffness;
  const std::array<Scalar, kDim> ratios{1, 3, 0, 2, 1, 1};
  std::array<Scalar, kDim> velocity{}, previous{};
  std::array<Scalar, kDim + 2> guarded{};
  guarded.front() = guarded.back() = 123;
  std::array<std::uint64_t, 1> parameter_status{}, status{}, hold_count{};
  std::array<std::uint8_t, 1> valid{};
  const ctl::ControllerConfig config{
      kCpu, ctl::dtype_for<Scalar>(), 1, kDim, {}, ctl::CartesianFrame::kRobotBase, kDim};
  const std::array<std::int64_t, 2> shape{1, kDim};
  const typename Block::Storage storage{{ctl::write_view(guarded.data() + 1, kCpu, shape),
                                         ctl::write_status(parameter_status, kCpu),
                                         ctl::write_status(status, kCpu),
                                         {ctl::write_view(previous, kCpu, 1, kDim),
                                          ctl::write_view(valid, kCpu, 1),
                                          ctl::write_view(hold_count, kCpu, 1)}},
                                        {},
                                        {}};
  ctl::Requirements requirements;
  ASSERT_TRUE(Block::requirements(config, &requirements).ok());
  EXPECT_EQ(requirements.scratch_count, 0U);
  Block block;
  ASSERT_TRUE(
      block.prepare(config, {ctl::shared(ctl::read_view(ratios, kCpu, kDim))}, storage).ok());
  ASSERT_TRUE(block.reset().ok());
  std::array<double, kDim * kDim> damping{};
  for (std::size_t col = 0; col < kDim; ++col) {
    velocity.fill(0);
    velocity[col] = 1;
    ASSERT_TRUE(block
                    .step({ctl::read_view(velocity, kCpu, 1, kDim),
                           ctl::read_view(mass, kCpu, 1, kDim, kDim),
                           ctl::read_view(stiffness, kCpu, 1, kDim, kDim)})
                    .ok());
    ASSERT_EQ(status[0], 0U);
    for (std::size_t row = 0; row < kDim; ++row) {
      damping[row * kDim + col] = guarded[row + 1];
    }
  }
  EXPECT_EQ(guarded.front(), 123);
  EXPECT_EQ(guarded.back(), 123);
  EXPECT_EQ(mass, mass_before);
  EXPECT_EQ(stiffness, stiffness_before);
  const std::array<std::array<double, kDim>, kDim> modal_vectors{{
      {-0.1, 0.8},
      {-0.7, 0.6},
      {0, 0, 1},
      {0, 0, 0, 1},
      {0, 0, 0, 0, 1},
      {0, 0, 0, 0, 0, 1},
  }};
  const std::array<double, kDim> frequencies{0.5, 2, 3, 4, 5, 6};
  for (std::size_t i = 0; i < kDim; ++i) {
    for (std::size_t j = 0; j < kDim; ++j) {
      EXPECT_NEAR(damping[i * kDim + j], damping[j * kDim + i], tolerance);
      double projection = 0;
      for (std::size_t row = 0; row < kDim; ++row) {
        for (std::size_t col = 0; col < kDim; ++col) {
          projection += modal_vectors[i][row] * damping[row * kDim + col] * modal_vectors[j][col];
        }
      }
      const double expected = i == j ? 2 * ratios[i] * frequencies[i] : 0;
      EXPECT_NEAR(projection, expected, tolerance);
      if (i == j) {
        EXPECT_GE(projection, -tolerance);
      }
    }
  }
  double mixed_quadratic = 0;
  for (std::size_t row = 0; row < kDim; ++row) {
    for (std::size_t col = 0; col < kDim; ++col) {
      mixed_quadratic += (static_cast<double>(row) - 3) * damping[row * kDim + col] *
                         (static_cast<double>(col) - 3);
    }
  }
  EXPECT_GE(mixed_quadratic, 0);
}

TYPED_TEST(ModalDampingTest, CoupledPublicJointAndCartesianDamping) {
  check_coupled_public_damping<TypeParam, ctl::JointDampingDoubleDiagonalization>();
  check_coupled_public_damping<TypeParam, ctl::CartesianDampingDoubleDiagonalization>();
}

TYPED_TEST(ModalDampingTest, FiniteResultAcrossIntermediateExponentLimits) {
  using Scalar = TypeParam;
  constexpr bool kFloat = std::is_same_v<Scalar, float>;
  constexpr Scalar eigenvalues[] = {1, 0};
  const Scalar near_max = std::scalbn(Scalar{1}, std::numeric_limits<Scalar>::max_exponent - 1);
  const Scalar ratios[] = {std::numeric_limits<Scalar>::max(), near_max};
  const Scalar basis[] = {Scalar{0.25}, 0, 0, Scalar{0.25}};
  Scalar damping[4]{};
  modal::assemble_modal_damping<2>(basis, eigenvalues, Scalar{2}, ratios, damping, 2, 2);
  EXPECT_EQ(damping[0], near_max / 4);
  EXPECT_EQ(damping[1], 0);
  EXPECT_EQ(damping[2], 0);
  EXPECT_EQ(damping[3], 0);

  // The weight underflows in Scalar even though the final damping is normal.
  const Scalar mass_root = std::scalbn(Scalar{1}, kFloat ? 40 : 400);
  const Scalar large_basis[] = {mass_root};
  const Scalar tiny_ratio[] = {std::numeric_limits<Scalar>::min()};
  const Scalar frequency = std::scalbn(Scalar{1}, kFloat ? -25 : -64);
  modal::assemble_modal_damping<1>(large_basis, eigenvalues, frequency, tiny_ratio, damping, 1, 1);
  EXPECT_EQ(damping[0], std::scalbn(Scalar{1}, kFloat ? -70 : -285));
}

}  // namespace
