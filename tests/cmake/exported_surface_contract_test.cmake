# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22

cmake_minimum_required(VERSION 3.22.1)

foreach(REQUIRED_VARIABLE LIBRARY_FILE NM_TOOL TARGET_IS_APPLE)
  if(NOT DEFINED ${REQUIRED_VARIABLE} OR "${${REQUIRED_VARIABLE}}" STREQUAL "")
    message(FATAL_ERROR "${REQUIRED_VARIABLE} is required")
  endif()
endforeach()
if(NOT EXISTS "${LIBRARY_FILE}")
  message(FATAL_ERROR "Controllers library does not exist: ${LIBRARY_FILE}")
endif()

find_program(CXXFILT_TOOL c++filt REQUIRED)

if(TARGET_IS_APPLE)
  set(NM_FLAGS -gU)
  # Strip the Mach-O symbol prefix before demangling.
  set(CXXFILT_FLAGS -_)
else()
  set(NM_FLAGS -D --defined-only)
  set(CXXFILT_FLAGS "")
endif()

string(RANDOM LENGTH 32 ALPHABET 0123456789abcdef SYMBOL_LISTING_SUFFIX)
set(SYMBOL_LISTING "${CMAKE_CURRENT_BINARY_DIR}/exported-surface-${SYMBOL_LISTING_SUFFIX}.nm")
execute_process(
  COMMAND "${NM_TOOL}" ${NM_FLAGS} "${LIBRARY_FILE}"
  RESULT_VARIABLE NM_RESULT
  OUTPUT_FILE "${SYMBOL_LISTING}"
  ERROR_VARIABLE NM_ERROR
)
if(NOT "${NM_RESULT}" STREQUAL "0")
  file(REMOVE "${SYMBOL_LISTING}")
  message(FATAL_ERROR "nm failed (${NM_TOOL}, result ${NM_RESULT})\n${NM_ERROR}")
endif()

execute_process(
  COMMAND "${CXXFILT_TOOL}" ${CXXFILT_FLAGS}
  INPUT_FILE "${SYMBOL_LISTING}"
  RESULT_VARIABLE CXXFILT_RESULT
  OUTPUT_VARIABLE SYMBOLS
  ERROR_VARIABLE CXXFILT_ERROR
)
file(REMOVE "${SYMBOL_LISTING}")
if(NOT "${CXXFILT_RESULT}" STREQUAL "0")
  message(FATAL_ERROR "c++filt failed (${CXXFILT_TOOL}, result ${CXXFILT_RESULT})\n${CXXFILT_ERROR}")
endif()

set(PUBLIC_TYPES
  ProportionalBlock
  IntegratorBlock
  DifferentiatorBlock
  JointStiffness
  JointDamping
  JointDampingDoubleDiagonalization
  CartesianStiffness
  VariableCartesianStiffness
  CartesianDamping
  CartesianDampingDoubleDiagonalization
  CartesianDampingFactorizationDesign
  CartesianVirtualMass
  ShapingFunction
  CommandObserver
  FlowFunnel
  InverseAPF
  InertialCoupling
  EnergyTank
  VariableCartesianUnifiedForceImpedanceController
  TorqueFilter
  JointImpedanceController
  NullspaceController
  OperationalSpaceMass
  CartesianImpedanceController
  BimanualCartesianImpedanceController
  BimanualTaskKinematics
  CartesianAdmittancePoseController
  OperationalSpaceController
  OperationalSpaceInverseDynamicsController
  CartesianForceController
  CartesianUnifiedForceImpedanceController
  StaticJointImpedanceController
  StaticCartesianImpedanceController
  CartesianUnifiedForceAdmittanceController
  VariableCartesianImpedanceController
  TaskWrenchToJointTorqueController
  CartesianImpedanceTorqueController
  VariableCartesianImpedanceTorqueController
  CartesianUnifiedForceImpedanceTorqueController
  BimanualCartesianImpedanceTorqueController
)
foreach(PUBLIC_TYPE IN LISTS PUBLIC_TYPES)
  string(FIND "${SYMBOLS}" "nvidia::srl::controllers::${PUBLIC_TYPE}::" TYPE_INDEX)
  if(TYPE_INDEX EQUAL -1)
    message(FATAL_ERROR "The public ${PUBLIC_TYPE} lifecycle is not exported")
  endif()
endforeach()
string(FIND "${SYMBOLS}" "nvidia::srl::controllers::get_full_version" VERSION_INDEX)
if(VERSION_INDEX EQUAL -1)
  message(FATAL_ERROR "get_full_version is not exported")
endif()

string(JOIN "|" PUBLIC_TYPES_REGEX ${PUBLIC_TYPES})
string(REPLACE "\n" ";" SYMBOL_LINES "${SYMBOLS}")
foreach(SYMBOL_LINE IN LISTS SYMBOL_LINES)
  if(SYMBOL_LINE MATCHES "nvidia::srl::controllers::")
    if(NOT SYMBOL_LINE MATCHES "nvidia::srl::controllers::(${PUBLIC_TYPES_REGEX})::" AND
       NOT SYMBOL_LINE MATCHES "nvidia::srl::controllers::(get_full_version|all_controller_example_specs|controller_example_specs|find_controller_example_spec|merge_status|reset_safety_state|apply_safe_output_policy)")
      message(FATAL_ERROR "Non-public controller symbol is exported: ${SYMBOL_LINE}")
    endif()
  endif()
endforeach()
