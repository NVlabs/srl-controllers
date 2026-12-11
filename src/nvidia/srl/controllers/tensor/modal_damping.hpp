/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
 *
 * @file modal_damping.hpp
 * @brief Bounded damping assembly from the mass-normalized stiffness eigensystem.
 */

#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "nvidia/srl/controllers/equations.hpp"
#include "tensor/symmetric_matrix_policy.hpp"

#ifdef __CUDACC__
#define NVIDIA_SRL_HOST_DEVICE __host__ __device__
#else
#define NVIDIA_SRL_HOST_DEVICE
#endif

namespace nvidia::srl::controllers::detail::tensor::internal {

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE bool valid_modal_spectrum(const Scalar* eigenvalues,
                                                 const std::size_t dim,
                                                 const bool strict_positive) {
  Scalar maximum = 0;
  for (std::size_t col = 0; col < dim; ++col) {
    const Scalar magnitude = eigenvalues[col] < 0 ? -eigenvalues[col] : eigenvalues[col];
    if (!(magnitude <= (std::is_same_v<Scalar, float> ? FLT_MAX : DBL_MAX))) {
      return false;
    }
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  const Scalar threshold =
      SymmetricMatrixPolicy<Scalar>::spectral_relative_tolerance(dim) * maximum;
  for (std::size_t col = 0; col < dim; ++col) {
    if (strict_positive ? eigenvalues[col] <= threshold : eigenvalues[col] < -threshold) {
      return false;
    }
  }
  return true;
}

template <typename Scalar, std::size_t Capacity>
NVIDIA_SRL_HOST_DEVICE void sort_modal_columns(const Scalar* eigenvalues,
                                               const std::size_t dim,
                                               std::size_t (&order)[Capacity]) {
  for (std::size_t col = 0; col < dim; ++col) {
    std::size_t rank = col;
    while (rank > 0 && eigenvalues[col] < eigenvalues[order[rank - 1]]) {
      order[rank] = order[rank - 1];
      --rank;
    }
    order[rank] = col;
  }
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE std::size_t modal_rank(const Scalar* eigenvalues,
                                              const std::size_t dim,
                                              const std::size_t col) {
  std::size_t rank = 0;
  for (std::size_t other = 0; other < dim; ++other) {
    rank += eigenvalues[other] < eigenvalues[col] ||
            (eigenvalues[other] == eigenvalues[col] && other < col);
  }
  return rank;
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE Scalar modal_frequency(const Scalar scale_root, const Scalar eigenvalue) {
  if (eigenvalue <= 0) {
    return 0;
  }
  if constexpr (std::is_same_v<Scalar, float>) {
    return scale_root * ::sqrtf(eigenvalue);
  } else {
    return scale_root * ::sqrt(eigenvalue);
  }
}

// Preserve the exponent of each nonzero intermediate when a weight, projection, or
// term is outside Scalar's range. Only the final entry or torque is rounded to Scalar.
template <typename Scalar>
struct ModalScaled {
  Scalar fraction{};
  int exponent{};

  NVIDIA_SRL_HOST_DEVICE static ModalScaled from(const Scalar value, const int exponent = 0) {
    int adjustment = 0;
    Scalar fraction;
    if constexpr (std::is_same_v<Scalar, float>) {
      fraction = ::frexpf(value, &adjustment);
    } else {
      fraction = ::frexp(value, &adjustment);
    }
    return {fraction, value == 0 ? 0 : exponent + adjustment};
  }

  NVIDIA_SRL_HOST_DEVICE static Scalar scale(const Scalar value, const int exponent) {
    if constexpr (std::is_same_v<Scalar, float>) {
      return ::scalbnf(value, exponent);
    } else {
      return ::scalbn(value, exponent);
    }
  }

  NVIDIA_SRL_HOST_DEVICE ModalScaled operator*(const ModalScaled other) const {
    return from(fraction * other.fraction, exponent + other.exponent);
  }

  NVIDIA_SRL_HOST_DEVICE void add(const ModalScaled other) {
    if (other.fraction == 0) {
      return;
    }
    if (fraction == 0) {
      *this = other;
      return;
    }
    const int common = exponent > other.exponent ? exponent : other.exponent;
    *this =
        from(scale(fraction, exponent - common) + scale(other.fraction, other.exponent - common),
             common);
  }

  NVIDIA_SRL_HOST_DEVICE Scalar doubled() const { return scale(fraction, exponent + 1); }
};

template <typename Scalar>
struct ModalMagnitude {
  Scalar minimum{std::is_same_v<Scalar, float> ? static_cast<Scalar>(FLT_MAX)
                                               : static_cast<Scalar>(DBL_MAX)};
  Scalar maximum{};

  NVIDIA_SRL_HOST_DEVICE void include(const Scalar value) {
    const Scalar magnitude = value < 0 ? -value : value;
    if (magnitude > maximum) {
      maximum = magnitude;
    }
    if (magnitude != 0 && magnitude < minimum) {
      minimum = magnitude;
    }
  }
};

// Bounds use frexp exponents. Rounding a product can increase its mantissa to the
// next bin, while a sum of dim terms needs ceil(log2(dim)) bits of headroom.
struct ModalExponentRange {
  int lower{};
  int upper{};

  NVIDIA_SRL_HOST_DEVICE ModalExponentRange times(const ModalExponentRange other) const {
    return {lower + other.lower - 1, upper + other.upper};
  }
};

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE ModalExponentRange modal_exponents(const ModalMagnitude<Scalar>& range) {
  return {ModalScaled<Scalar>::from(range.minimum).exponent,
          ModalScaled<Scalar>::from(range.maximum).exponent};
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE bool ordinary_modal_arithmetic(const ModalMagnitude<Scalar>& basis,
                                                      const ModalMagnitude<Scalar>& frequencies,
                                                      const ModalMagnitude<Scalar>& ratios,
                                                      const ModalMagnitude<Scalar>* velocity,
                                                      const std::size_t dim) {
  if (frequencies.maximum == 0 || ratios.maximum == 0 ||
      (velocity != nullptr && velocity->maximum == 0)) {
    return true;
  }
  if (basis.maximum == 0) {
    return false;
  }
  int headroom = 0;
  for (std::size_t terms = dim - 1; terms > 0; terms >>= 1) {
    ++headroom;
  }
  constexpr int lowest = std::numeric_limits<Scalar>::min_exponent;
  constexpr int highest = std::numeric_limits<Scalar>::max_exponent;
  const auto basis_range = modal_exponents(basis);
  const auto weight = modal_exponents(frequencies).times(modal_exponents(ratios));
  if (weight.lower < lowest || weight.upper >= highest) {
    return false;
  }
  if (velocity == nullptr) {
    const auto weighted_basis = weight.times(basis_range);
    const auto term = weighted_basis.times(basis_range);
    return weighted_basis.lower >= lowest && weighted_basis.upper < highest &&
           term.lower >= lowest && term.upper + headroom + 1 < highest;
  }
  auto projection = basis_range.times(modal_exponents(*velocity));
  if (projection.lower < lowest || projection.upper + headroom >= highest) {
    return false;
  }
  // A nonzero cancellation can keep only the lowest mantissa bit of a term.
  projection.lower -= std::numeric_limits<Scalar>::digits - 1;
  projection.upper += headroom;
  const auto weighted_projection = projection.times(weight);
  const auto term = weighted_projection.times(basis_range);
  return projection.lower >= lowest && weighted_projection.lower >= lowest &&
         weighted_projection.upper < highest && term.lower >= lowest &&
         term.upper + headroom + 1 < highest;
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE Scalar modal_projection(const Scalar* basis,
                                               const Scalar* velocity,
                                               const std::size_t stride,
                                               const std::size_t dim,
                                               const std::size_t col) {
  Scalar projection = 0;
  for (std::size_t row = 0; row < dim; ++row) {
    projection += basis[row * stride + col] * velocity[row];
  }
  return projection;
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE ModalScaled<Scalar> scaled_modal_projection(const Scalar* basis,
                                                                   const Scalar* velocity,
                                                                   const std::size_t stride,
                                                                   const std::size_t dim,
                                                                   const std::size_t col) {
  ModalScaled<Scalar> projection{};
  for (std::size_t row = 0; row < dim; ++row) {
    projection.add(ModalScaled<Scalar>::from(basis[row * stride + col]) *
                   ModalScaled<Scalar>::from(velocity[row]));
  }
  return projection;
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE void weight_modal_projection(const Scalar* basis,
                                                    const Scalar* velocity,
                                                    const std::size_t stride,
                                                    const std::size_t dim,
                                                    const std::size_t col,
                                                    const Scalar frequency,
                                                    const Scalar ratio,
                                                    const bool ordinary,
                                                    Scalar* fraction,
                                                    Scalar* exponent) {
  *fraction = 0;
  *exponent = 0;
  if (frequency == 0 || ratio == 0) {
    return;
  }
  if (ordinary) {
    const Scalar projection = modal_projection(basis, velocity, stride, dim, col);
    if (projection != 0) {
      *fraction = (frequency * ratio) * projection;
    }
  } else {
    const auto projection = scaled_modal_projection(basis, velocity, stride, dim, col);
    const auto weighted =
        (ModalScaled<Scalar>::from(frequency) * ModalScaled<Scalar>::from(ratio)) * projection;
    *fraction = weighted.fraction;
    *exponent = static_cast<Scalar>(weighted.exponent);
  }
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE Scalar modal_torque(const Scalar* basis_row,
                                           const Scalar* projections,
                                           const std::size_t dim) {
  Scalar result = 0;
  for (std::size_t col = 0; col < dim; ++col) {
    result += basis_row[col] * projections[col];
  }
  return equations::damping_double_diagonalization_value(result);
}

template <typename Scalar>
NVIDIA_SRL_HOST_DEVICE Scalar scaled_modal_torque(const Scalar* basis_row,
                                                  const Scalar* fractions,
                                                  const Scalar* exponents,
                                                  const std::size_t dim) {
  ModalScaled<Scalar> result{};
  for (std::size_t col = 0; col < dim; ++col) {
    const ModalScaled<Scalar> projection{fractions[col], static_cast<int>(exponents[col])};
    result.add(ModalScaled<Scalar>::from(basis_row[col]) * projection);
  }
  return result.doubled();
}

template <typename Row>
NVIDIA_SRL_HOST_DEVICE auto* modal_matrix_row(Row* matrix,
                                              const std::size_t row,
                                              const std::size_t stride) {
  if constexpr (std::is_array_v<Row>) {
    return matrix[row];
  } else {
    return matrix + row * stride;
  }
}

// Basis holds L U in solver order. Flat storage uses the supplied row stride.
template <std::size_t Capacity, typename Scalar, typename BasisRow, typename DampingRow>
NVIDIA_SRL_HOST_DEVICE void assemble_modal_damping(const BasisRow* basis,
                                                   const Scalar* eigenvalues,
                                                   const Scalar scale_root,
                                                   const Scalar* ratios,
                                                   DampingRow* damping,
                                                   const std::size_t stride,
                                                   const std::size_t dim) {
  std::size_t order[Capacity];
  sort_modal_columns(eigenvalues, dim, order);
  ModalMagnitude<Scalar> basis_range;
  ModalMagnitude<Scalar> frequency_range;
  ModalMagnitude<Scalar> ratio_range;
  Scalar frequencies[Capacity];
  for (std::size_t rank = 0; rank < dim; ++rank) {
    frequencies[rank] = modal_frequency(scale_root, eigenvalues[order[rank]]);
    if (frequencies[rank] == 0 || ratios[rank] == 0) {
      continue;
    }
    frequency_range.include(frequencies[rank]);
    ratio_range.include(ratios[rank]);
  }
  for (std::size_t row = 0; row < dim; ++row) {
    const auto* basis_row = modal_matrix_row(basis, row, stride);
    for (std::size_t col = 0; col < dim; ++col) {
      basis_range.include(basis_row[col]);
    }
  }
  const bool ordinary =
      ordinary_modal_arithmetic(basis_range,
                                frequency_range,
                                ratio_range,
                                static_cast<const ModalMagnitude<Scalar>*>(nullptr),
                                dim);
  Scalar weights[Capacity];
  ModalScaled<Scalar> scaled_weights[Capacity];
  std::size_t active_count = 0;
  for (std::size_t rank = 0; rank < dim; ++rank) {
    if (frequencies[rank] == 0 || ratios[rank] == 0) {
      continue;
    }
    order[active_count] = order[rank];
    if (ordinary) {
      weights[active_count] = frequencies[rank] * ratios[rank];
    } else {
      scaled_weights[active_count] =
          ModalScaled<Scalar>::from(frequencies[rank]) * ModalScaled<Scalar>::from(ratios[rank]);
    }
    ++active_count;
  }
  for (std::size_t row = 0; row < dim; ++row) {
    const auto* basis_row = modal_matrix_row(basis, row, stride);
    auto* damping_row = modal_matrix_row(damping, row, stride);
    for (std::size_t col = row; col < dim; ++col) {
      const auto* other_basis_row = modal_matrix_row(basis, col, stride);
      Scalar entry = 0;
      if (ordinary) {
        for (std::size_t rank = 0; rank < active_count; ++rank) {
          const std::size_t mode = order[rank];
          entry += (weights[rank] * basis_row[mode]) * other_basis_row[mode];
        }
        entry = equations::damping_double_diagonalization_value(entry);
      } else {
        ModalScaled<Scalar> sum{};
        for (std::size_t rank = 0; rank < active_count; ++rank) {
          const std::size_t mode = order[rank];
          sum.add(scaled_weights[rank] * ModalScaled<Scalar>::from(basis_row[mode]) *
                  ModalScaled<Scalar>::from(other_basis_row[mode]));
        }
        entry = sum.doubled();
      }
      damping_row[col] = entry;
      modal_matrix_row(damping, col, stride)[row] = entry;
    }
  }
}

}  // namespace nvidia::srl::controllers::detail::tensor::internal

#undef NVIDIA_SRL_HOST_DEVICE
