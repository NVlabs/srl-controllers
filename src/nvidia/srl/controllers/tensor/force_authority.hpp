/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include "nvidia/srl/controllers/composition.hpp"
#include "nvidia/srl/controllers/controllers.hpp"
#include "nvidia/srl/controllers/equations.hpp"
#include "nvidia/srl/controllers/tensor/types.hpp"

namespace nvidia {
namespace srl {
namespace controllers {
namespace detail {
namespace tensor {

struct ForceAuthorityStep {
  ForceAuthorityInputs inputs;
  SafetyStateView safety;
  StepOptions options;
};

inline bool force_gain_is_dense(const ParameterView* gain) noexcept {
  return gain != nullptr && gain->values.rank == (gain->shared ? 2 : 3);
}

/** @brief Strided PID gain, with a diagonal fast path and a zero default. */
template <typename Scalar>
struct ForceGainView {
  const Scalar* data{nullptr};
  std::size_t batch_stride{0};
  std::size_t row_stride{0};
  std::size_t column_stride{0};

  NVIDIA_SRL_CONTROLLERS_HOST_DEVICE Scalar coefficient(std::size_t batch,
                                                        std::size_t row,
                                                        std::size_t column) const noexcept {
    if (data == nullptr || (column_stride == 0 && row != column)) {
      return Scalar{0};
    }
    return data[batch * batch_stride + row * row_stride + column * column_stride];
  }

  NVIDIA_SRL_CONTROLLERS_HOST_DEVICE Scalar product(std::size_t batch,
                                                    std::size_t row,
                                                    const Scalar (&signal)[6]) const noexcept {
    if (column_stride == 0) {
      return equations::proportional_value(coefficient(batch, row, row), signal[row]);
    }
    Scalar sum{0};
    for (std::size_t column = 0; column < 6; ++column) {
      sum += coefficient(batch, row, column) * signal[column];
    }
    return sum;
  }

  NVIDIA_SRL_CONTROLLERS_HOST_DEVICE bool finite(std::size_t batch) const noexcept {
    for (std::size_t row = 0; row < 6; ++row) {
      if (column_stride == 0) {
        if (!equations::finite_value(coefficient(batch, row, row))) return false;
      } else {
        for (std::size_t column = 0; column < 6; ++column) {
          if (!equations::finite_value(coefficient(batch, row, column))) return false;
        }
      }
    }
    return true;
  }
};

template <typename Scalar>
ForceGainView<Scalar> force_gain_view(const ParameterView* gain) noexcept {
  if (gain == nullptr) return {};
  const TensorView& view = gain->values;
  const int row_axis = gain->shared ? 0 : 1;
  return {static_cast<const Scalar*>(view.data),
          gain->shared ? 0U : static_cast<std::size_t>(view.strides[0]),
          static_cast<std::size_t>(view.strides[row_axis]),
          force_gain_is_dense(gain) ? static_cast<std::size_t>(view.strides[row_axis + 1]) : 0U};
}

template <typename Scalar>
struct ForceAuthorityRowInputs {
  Scalar error[6];
  Scalar desired[6];
  Scalar feedforward[6];
  Scalar seed[6];
  Scalar scale[6];
  bool shaping_valid{true};
};

/** @brief Authority and safety buffers have already been validated as packed. */
template <typename Scalar>
struct ForceAuthorityBuffers {
  const std::uint8_t* directions;
  const std::uint8_t* contact;
  const std::uint8_t* integration;
  const Scalar* override_values;
  const std::uint8_t* override_mask;
  Scalar* cached;
  std::uint8_t* cached_valid;
  std::uint64_t* hold_count;
  StepOptions options;
};

template <typename Scalar>
ForceAuthorityBuffers<Scalar> force_authority_buffers(const ForceAuthorityStep& step) noexcept {
  return {static_cast<const std::uint8_t*>(step.inputs.direction_mask.data),
          static_cast<const std::uint8_t*>(step.inputs.contact_active.data),
          static_cast<const std::uint8_t*>(step.inputs.integration_allowed.data),
          static_cast<const Scalar*>(step.inputs.integral_override.data),
          static_cast<const std::uint8_t*>(step.inputs.integral_override_mask.data),
          static_cast<Scalar*>(step.safety.last_valid_output.data),
          static_cast<std::uint8_t*>(step.safety.valid_mask.data),
          static_cast<std::uint64_t*>(step.safety.hold_count.data),
          step.options};
}

template <typename Scalar>
struct ForceAuthorityStateRow {
  Scalar* derivative_sample;
  std::uint8_t& derivative_initialized;
  Scalar* integration_sample;
  Scalar* integral;
  std::uint8_t& integral_initialized;
  Scalar* command;
};

template <typename Scalar>
NVIDIA_SRL_CONTROLLERS_HOST_DEVICE Scalar
force_authority_scale(Scalar pose, Scalar maximum, Scalar shaping, bool& valid) noexcept {
  if (!equations::finite_value(pose) || !equations::finite_value(maximum) ||
      !equations::finite_value(shaping) || maximum <= shaping) {
    valid = false;
    return Scalar{0};
  }
  const Scalar scale = equations::shaping_factor_value(pose, maximum, shaping);
  valid = valid && equations::finite_value(scale);
  return scale;
}

template <typename Scalar>
NVIDIA_SRL_CONTROLLERS_HOST_DEVICE std::uint64_t force_authority_fault_output(
    std::size_t batch,
    const bool (&can_hold)[6],
    const ForceAuthorityBuffers<Scalar>& authority,
    Scalar* command,
    std::uint64_t flags) noexcept {
  const bool valid = authority.cached_valid[batch] != 0U;
  auto& count = authority.hold_count[batch];
  const bool hold = authority.options.safe_output_policy == SafeOutputPolicy::kHoldLastValid;
  const bool within_budget = hold && valid && count < authority.options.max_hold_steps;
  bool emitted = false;
  for (std::size_t axis = 0; axis < 6; ++axis) {
    Scalar& cached = authority.cached[batch * 6 + axis];
    if (!can_hold[axis]) cached = Scalar{0};
    command[axis] = within_budget ? cached : Scalar{0};
    emitted = emitted || command[axis] != Scalar{0};
  }
  if (valid && count < UINT64_MAX) ++count;
  if (emitted) return flags | static_cast<std::uint64_t>(StatusFlag::kOutputHeld);
  if (!valid) return flags | static_cast<std::uint64_t>(StatusFlag::kNoValidOutput);
  if (hold && !within_budget) return flags | static_cast<std::uint64_t>(StatusFlag::kHoldExpired);
  return flags;
}

template <typename Scalar>
NVIDIA_SRL_CONTROLLERS_HOST_DEVICE std::uint64_t step_force_authority_row(
    std::size_t batch,
    Scalar dt,
    const ForceAuthorityRowInputs<Scalar>& inputs,
    const ForceGainView<Scalar>& kp,
    const ForceGainView<Scalar>& kd,
    const ForceGainView<Scalar>& ki,
    const ForceAuthorityBuffers<Scalar>& authority,
    const ForceAuthorityStateRow<Scalar>& state,
    std::uint64_t flags) noexcept {
  const std::size_t offset = batch * 6;
  const bool contact = authority.contact == nullptr || authority.contact[batch] != 0U;
  const bool replace = authority.override_mask != nullptr && authority.override_mask[batch] != 0U;
  bool selected[6];
  bool can_hold[6];
  bool full_authority[6];
  for (std::size_t axis = 0; axis < 6; ++axis) {
    selected[axis] =
        contact && (authority.directions == nullptr || authority.directions[offset + axis] != 0U);
    can_hold[axis] = selected[axis] && inputs.shaping_valid && inputs.scale[axis] == Scalar{1};
    full_authority[axis] = can_hold[axis] && (authority.integration == nullptr ||
                                              authority.integration[offset + axis]);
  }

  constexpr auto numerical_fault = static_cast<std::uint64_t>(StatusFlag::kNonFiniteInput);
  constexpr auto safe_mode = static_cast<std::uint64_t>(StatusFlag::kSafeMode);
  if (!inputs.shaping_valid &&
      (flags & static_cast<std::uint64_t>(StatusFlag::kInvalidParameter)) == 0U) {
    flags |= numerical_fault;
  }
  flags = normalize_status(flags);
  if ((flags & safe_mode) != 0U) {
    return force_authority_fault_output(batch, can_hold, authority, state.command, flags);
  }

  Scalar derivative[6]{};
  Scalar integrated[6];
  Scalar integration_sample[6]{};
  bool finite = true;
  for (std::size_t axis = 0; axis < 6; ++axis) {
    const Scalar error = inputs.error[axis];
    if (state.derivative_initialized != 0U) {
      derivative[axis] = equations::differentiator_value(error, state.derivative_sample[axis], dt);
    }
    if (replace) {
      integrated[axis] = authority.override_values[offset + axis];
    } else {
      bool eligible = full_authority[axis];
      if (ki.column_stride != 0) {
        for (std::size_t output = 0; output < 6; ++output) {
          eligible = eligible &&
                     (full_authority[output] || ki.coefficient(batch, output, axis) == Scalar{0});
        }
      }
      if (eligible) integration_sample[axis] = error;
      integrated[axis] =
          state.integral_initialized != 0U ? state.integral[axis] : inputs.seed[axis];
      if (eligible && state.integral_initialized != 0U) {
        integrated[axis] = equations::force_detail::integrator_trapezoid_candidate(
            integrated[axis], error, state.integration_sample[axis], dt);
      }
    }
    finite = finite && equations::finite_value(error) &&
             equations::finite_value(derivative[axis]) && equations::finite_value(integrated[axis]);
  }
  Scalar command[6];
  for (std::size_t axis = 0; axis < 6; ++axis) {
    const Scalar raw =
        equations::cartesian_force_command_value(kp.product(batch, axis, inputs.error),
                                                 kd.product(batch, axis, derivative),
                                                 ki.product(batch, axis, integrated),
                                                 inputs.desired[axis],
                                                 inputs.feedforward[axis],
                                                 Scalar{1});
    const Scalar shaped = raw * inputs.scale[axis];
    finite = finite && equations::finite_value(raw) && equations::finite_value(shaped);
    command[axis] = selected[axis] ? shaped : Scalar{0};
  }
  if (!finite) {
    return force_authority_fault_output(
        batch, can_hold, authority, state.command, flags | numerical_fault | safe_mode);
  }

  for (std::size_t axis = 0; axis < 6; ++axis) {
    state.derivative_sample[axis] = inputs.error[axis];
    state.integration_sample[axis] = integration_sample[axis];
    state.integral[axis] = integrated[axis];
    state.command[axis] = command[axis];
    authority.cached[offset + axis] = command[axis];
  }
  state.derivative_initialized = 1U;
  state.integral_initialized = 1U;
  authority.cached_valid[batch] = 1U;
  authority.hold_count[batch] = 0U;
  return flags;
}

}  // namespace tensor
}  // namespace detail
}  // namespace controllers
}  // namespace srl
}  // namespace nvidia
