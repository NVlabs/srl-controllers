/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 *
 * @brief Hardware-free trace oracle using the physical admittance helper.
 */
#include <iomanip>
#include <iostream>

#include "examples/cartesian_math.hpp"
#include "examples/franka/franka_admittance.hpp"

namespace {
namespace cartesian = nvidia::srl::controllers::examples;

bool check_fixed_reference_rotation() {
  franka_example::AdmittanceWorkspace workspace;
  if (!workspace.prepare().ok()) return false;
  Eigen::Matrix4d reference = Eigen::Matrix4d::Identity();
  reference.topRightCorner<3, 1>() = Eigen::Vector3d(0.4, -0.2, 0.6);
  reference.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(0.9, Eigen::Vector3d::UnitX()).toRotationMatrix();
  Eigen::Vector<double, 6> wrench = Eigen::Vector<double, 6>::Zero();
  wrench[5] = 4.0;
  const double dt = 0.01;
  Eigen::Matrix4d start = reference;
  for (int tick = 0; tick < 8; ++tick) {
    if (!workspace.step_admittance(wrench, dt)) return false;
    const Eigen::Map<const Eigen::Vector<double, 6>> twist(workspace.twist().data());
    const Eigen::Map<const Eigen::Vector<double, 6>> offset(workspace.pose_offset().data());
    const Eigen::Matrix4d end = cartesian::apply_cartesian_pose_offset(reference, offset);
    const Eigen::Matrix3d expected =
        Eigen::AngleAxisd(offset[5], Eigen::Vector3d::UnitZ()).toRotationMatrix() *
        reference.topLeftCorner<3, 3>();
    if (!twist.head<3>().isZero(0.0) ||
        !end.topRightCorner<3, 1>().isApprox(reference.topRightCorner<3, 1>(), 1e-12) ||
        !end.topLeftCorner<3, 3>().isApprox(expected, 1e-12) ||
        !cartesian::integrated_twist(twist, start, dt).isApprox(end, 1e-12))
      return false;
    start = end;
  }
  return workspace.twist()[5] != 0.0;
}
}  // namespace

int main() {
  if (!check_fixed_reference_rotation()) {
    std::cerr << "Fixed-reference admittance rotation check failed\n";
    return 1;
  }
  franka_example::AdmittanceWorkspace workspace;
  if (!workspace.prepare().ok()) return 1;
  std::cout << std::setprecision(17);
  for (int tick = 0; tick < 8; ++tick) {
    Eigen::Vector<double, 6> wrench;
    for (int axis = 0; axis < 6; ++axis) wrench[axis] = (axis + 1) * (tick + 1) * 0.125;
    const double dt = 0.001 + tick * 0.00001;
    if (!workspace.step_admittance(wrench, dt)) return 2;
    const auto trace = workspace.last_step_trace();
    for (const auto* vector : {&trace.external_wrench,
                               &trace.acceleration,
                               &trace.twist,
                               &trace.command_twist,
                               &trace.pose_offset,
                               &trace.pose_previous_signal,
                               &trace.twist_previous_signal,
                               &trace.last_valid_acceleration}) {
      for (const double scalar : *vector) std::cout << scalar << ' ';
    }
    std::cout << trace.status << ' ' << trace.parameter_status << ' '
              << static_cast<int>(trace.pose_initialized) << ' '
              << static_cast<int>(trace.twist_initialized) << ' '
              << static_cast<int>(trace.safety_valid) << ' ' << trace.hold_count << '\n';
  }
  return 0;
}
