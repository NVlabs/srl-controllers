# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Tests for the platform-neutral Python controller API."""

from __future__ import annotations

# Standard Library
import dataclasses
import importlib
import importlib.util
import pathlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

# Third Party
import numpy as np
import pytest

# NVIDIA
from nvidia.srl.controllers import (
    STATUS_INVALID_DT,
    STATUS_INVALID_PARAMETER,
    STATUS_NON_FINITE_INPUT,
    STATUS_OUTPUT_HELD,
    STATUS_SAFE_MODE,
    STATUS_SATURATION,
    AdmittanceState,
    BimanualCartesianImpedanceController,
    BimanualCartesianImpedanceTorqueController,
    BimanualCartesianImpedanceTorqueStorage,
    BimanualFrameConfig,
    BimanualTaskConfig,
    BimanualTaskKinematics,
    BimanualTaskStorage,
    CartesianAdmittanceParameters,
    CartesianAdmittancePoseController,
    CartesianAdmittanceStorage,
    CartesianForceController,
    CartesianForceStorage,
    CartesianFrame,
    CartesianImpedanceController,
    CartesianImpedanceParameters,
    CartesianImpedanceStorage,
    CartesianImpedanceTorqueController,
    CartesianTorqueParameters,
    CartesianTorqueStorage,
    CartesianUnifiedForceAdmittanceController,
    CartesianUnifiedForceAdmittanceParameters,
    CartesianUnifiedForceAdmittanceStorage,
    CartesianUnifiedForceImpedanceController,
    CartesianUnifiedForceImpedanceParameters,
    ComponentMode,
    ControllerConfig,
    Device,
    DType,
    ForceAuthorityInputs,
    ForceControllerParameters,
    ForceControllerState,
    ForceErrorPidParameters,
    InertialState,
    JointBlockConfig,
    JointImpedanceController,
    JointImpedanceParameters,
    NullspaceController,
    NullspaceParameters,
    OperationalSpaceController,
    OperationalSpaceInverseDynamicsController,
    OperationalSpaceMass,
    OperationalSpaceMassParameters,
    OperationalSpaceMassScratch,
    OperationalSpaceMassStorage,
    OperationalSpaceParameters,
    OutputStorage,
    SafeOutputPolicy,
    SafetyState,
    StaticCartesianImpedanceController,
    StaticCartesianImpedanceParameters,
    StaticJointImpedanceController,
    StaticJointImpedanceParameters,
    TaskWrenchToJointTorqueStorage,
    TorqueFilter,
    TorqueFilterParameters,
    TorqueFilterState,
    TorqueFilterStorage,
    UnifiedControllerScratch,
    UnifiedControllerState,
    UnifiedControllerStorage,
    UnifiedForceAdmittanceState,
    VariableCartesianImpedanceController,
    VariableCartesianImpedanceParameters,
    VariableImpedanceScratch,
    VariableImpedanceState,
    VariableImpedanceStorage,
    controller_example_specs,
    find_controller_example_spec,
    per_batch,
    shared,
)


def test_controller_catalog_has_no_prepared_public_tier() -> None:
    # NVIDIA
    import nvidia.srl.controllers as controllers

    assert not any(name.startswith("Prepared") for name in controllers.__all__)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nvidia.srl.controllers.prepared")


def test_registry_has_exactly_one_launcher_for_every_hardware_example() -> None:
    specs = controller_example_specs()
    assert len(specs) == 22
    assert len({spec.hardware_target for spec in specs}) == len(specs)
    assert len({spec.isaac_launcher for spec in specs}) == len(specs)
    example_root = pathlib.Path(__file__).resolve().parents[3] / "examples" / "isaaclab"
    for spec in specs:
        assert find_controller_example_spec(spec.hardware_target) == spec
        assert (example_root / spec.isaac_launcher).is_file()
        assert spec.nominal_period_seconds in {0.001, 0.002}


@pytest.mark.parametrize("robot_family", ["franka", "rizon", "flexiv_dual"])
@pytest.mark.parametrize(
    "controller_kind", ["static_joint_impedance", "static_cartesian_impedance_torque"]
)
def test_single_arm_example_rejects_static_impedance_for_non_ur_robots(
    robot_family: str, controller_kind: str
) -> None:
    example_path = (
        pathlib.Path(__file__).resolve().parents[3]
        / "examples"
        / "isaaclab"
        / "_single_arm_parallel.py"
    )
    module_spec = importlib.util.spec_from_file_location("single_arm_example", example_path)
    assert module_spec is not None and module_spec.loader is not None
    example = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(example)
    spec = SimpleNamespace(robot_family=robot_family, controller_kind=controller_kind)
    with pytest.raises(ValueError, match="restricted to Universal Robots"):
        example.run(None, spec=spec)


def _output_storage(batch_size: int, output_dim: int) -> OutputStorage:
    return OutputStorage(
        command=np.zeros((batch_size, output_dim), dtype=np.float64),
        parameter_status=np.zeros(batch_size, dtype=np.uint64),
        status=np.zeros(batch_size, dtype=np.uint64),
        safety=SafetyState(
            last_valid_output=np.zeros((batch_size, output_dim), dtype=np.float64),
            valid_mask=np.zeros(batch_size, dtype=np.bool_),
            hold_count=np.zeros(batch_size, dtype=np.uint64),
        ),
    )


def _inertial_state(batch_size: int, joint_dim: int, task_dim: int = 6) -> InertialState:
    return InertialState(
        previous_mass_matrix=np.zeros((batch_size, task_dim, task_dim), dtype=np.float64),
        previous_jacobian=np.zeros((batch_size, task_dim, joint_dim), dtype=np.float64),
        initialized=np.zeros(batch_size, dtype=np.bool_),
    )


def _force_state(batch_size: int) -> ForceControllerState:
    return ForceControllerState(
        differentiator_previous_error=np.zeros((batch_size, 6), dtype=np.float64),
        differentiator_initialized=np.zeros(batch_size, dtype=np.bool_),
        integrator_previous_error=np.zeros((batch_size, 6), dtype=np.float64),
        integrated_error=np.zeros((batch_size, 6), dtype=np.float64),
        integrator_initialized=np.zeros(batch_size, dtype=np.bool_),
    )


def _force_parameters() -> ForceControllerParameters:
    return ForceControllerParameters(
        proportional_gain=shared(np.ones(6, dtype=np.float64)),
        differentiator_gain=shared(np.zeros(6, dtype=np.float64)),
        integral_gain=shared(np.zeros(6, dtype=np.float64)),
        initial_output=shared(np.zeros(6, dtype=np.float64)),
        maximum_distance=shared(np.full(6, 2.0, dtype=np.float64)),
        shaping_distance=shared(np.ones(6, dtype=np.float64)),
    )


def _admittance_controller(
    batch_size: int,
) -> tuple[CartesianAdmittancePoseController, OutputStorage]:
    zeros = lambda shape: np.zeros(shape, dtype=np.float64)
    bool_zeros = lambda shape: np.zeros(shape, dtype=np.bool_)
    status_zeros = lambda shape: np.zeros(shape, dtype=np.uint64)
    diagonal = np.eye(6, dtype=np.float64)
    parameters = CartesianAdmittanceParameters(
        stiffness_matrix=shared(diagonal.copy()),
        damping_matrix=shared(diagonal.copy()),
        virtual_mass_matrix=shared(diagonal.copy()),
        force_filter_threshold=shared(np.zeros(6, dtype=np.float64)),
        acceleration_limit=shared(np.ones(6, dtype=np.float64)),
        twist_limit=shared(np.ones(6, dtype=np.float64)),
        pose_limit=shared(np.ones(6, dtype=np.float64)),
    )
    output = OutputStorage(
        command=zeros((batch_size, 6)),
        parameter_status=status_zeros(batch_size),
        status=status_zeros(batch_size),
        safety=SafetyState(
            last_valid_output=zeros((batch_size, 6)),
            valid_mask=bool_zeros(batch_size),
            hold_count=status_zeros(batch_size),
        ),
    )
    state = AdmittanceState(
        pose_offset=zeros((batch_size, 6)),
        twist=zeros((batch_size, 6)),
        pose_previous_signal=zeros((batch_size, 6)),
        twist_previous_signal=zeros((batch_size, 6)),
        pose_integrator_initialized=bool_zeros(batch_size),
        twist_integrator_initialized=bool_zeros(batch_size),
    )
    controller = CartesianAdmittancePoseController(
        ControllerConfig(
            device=Device.CPU,
            dtype=DType.FLOAT64,
            batch_size=batch_size,
            cartesian_frame=CartesianFrame.ROBOT_BASE,
        ),
        parameters,
        CartesianAdmittanceStorage(
            output=output, state=state, command_twist=zeros((batch_size, 6))
        ),
    )
    return controller, output


def test_reset_accepts_absent_and_explicit_masks() -> None:
    controller, output = _admittance_controller(batch_size=2)

    controller.reset()
    np.testing.assert_array_equal(output.safety.valid_mask, (False, False))

    output.safety.valid_mask[:] = True
    output.safety.hold_count[:] = 3
    controller.reset(np.array((True, False), dtype=np.bool_))
    np.testing.assert_array_equal(output.safety.valid_mask, (False, True))
    np.testing.assert_array_equal(output.safety.hold_count, (0, 3))


def test_cpu_step_uses_the_same_controller_lifecycle() -> None:
    controller, output = _admittance_controller(batch_size=2)
    controller.reset()

    controller.step(
        external_wrench=np.zeros((2, 6), dtype=np.float64),
        feedforward_wrench=np.zeros((2, 6), dtype=np.float64),
        dt=np.full(2, 0.01, dtype=np.float64),
    )

    np.testing.assert_array_equal(output.command, np.zeros((2, 6)))
    np.testing.assert_array_equal(output.status, np.zeros(2, dtype=np.uint64))


def test_joint_controller_uses_explicit_per_batch_parameters() -> None:
    batch_size = 2
    joint_dim = 2
    output = OutputStorage(
        command=np.zeros((batch_size, joint_dim), dtype=np.float64),
        parameter_status=np.zeros(batch_size, dtype=np.uint64),
        status=np.zeros(batch_size, dtype=np.uint64),
        safety=SafetyState(
            last_valid_output=np.zeros((batch_size, joint_dim), dtype=np.float64),
            valid_mask=np.zeros(batch_size, dtype=np.bool_),
            hold_count=np.zeros(batch_size, dtype=np.uint64),
        ),
    )
    controller = JointImpedanceController(
        ControllerConfig(
            device=Device.CPU,
            dtype=DType.FLOAT64,
            batch_size=batch_size,
            joint_dim=joint_dim,
        ),
        JointImpedanceParameters(
            stiffness_matrix=per_batch(
                np.array(
                    (
                        ((100.0, 0.0), (0.0, 200.0)),
                        ((300.0, 0.0), (0.0, 400.0)),
                    )
                )
            ),
            damping_factors=per_batch(np.ones((batch_size, joint_dim))),
        ),
        output,
    )
    controller.reset()
    controller.step(
        joint_position_error=np.array(((0.1, -0.1), (0.1, -0.1))),
        joint_velocity_error=np.zeros((batch_size, joint_dim)),
        desired_acceleration=np.zeros((batch_size, joint_dim)),
        joint_mass_matrix=np.repeat(
            np.eye(joint_dim, dtype=np.float64)[None, :, :], batch_size, axis=0
        ),
    )

    np.testing.assert_allclose(output.command, ((10.0, -20.0), (30.0, -40.0)))
    np.testing.assert_array_equal(output.status, np.zeros(batch_size, dtype=np.uint64))


def test_joint_controller_rejects_aliased_safety_history() -> None:
    """Preparation rejects safety history that aliases the protected command."""
    command = np.zeros((1, 2), dtype=np.float64)
    storage = OutputStorage(
        command=command,
        parameter_status=np.zeros(1, dtype=np.uint64),
        status=np.zeros(1, dtype=np.uint64),
        safety=SafetyState(
            last_valid_output=command,
            valid_mask=np.zeros(1, dtype=np.bool_),
            hold_count=np.zeros(1, dtype=np.uint64),
        ),
    )

    with pytest.raises(ValueError, match="must not alias command"):
        JointImpedanceController(
            ControllerConfig(Device.CPU, DType.FLOAT64, batch_size=1, joint_dim=2),
            JointImpedanceParameters(
                stiffness_matrix=shared(np.eye(2, dtype=np.float64)),
                damping_factors=shared(np.ones(2, dtype=np.float64)),
            ),
            storage,
        )


@pytest.mark.parametrize("reverse", (False, True))
def test_joint_controller_rejects_partial_safety_overlap(reverse: bool) -> None:
    backing = np.array((3.0, 4.0, 5.0))
    output = _output_storage(1, 2)
    output = OutputStorage(
        command=backing[int(reverse) : int(reverse) + 2].reshape(1, 2),
        parameter_status=output.parameter_status,
        status=output.status,
        safety=SafetyState(
            last_valid_output=backing[int(not reverse) : int(not reverse) + 2].reshape(1, 2),
            valid_mask=output.safety.valid_mask,
            hold_count=output.safety.hold_count,
        ),
    )
    output.parameter_status[:] = 123
    with pytest.raises(ValueError, match="alias|overlap"):
        JointImpedanceController(
            ControllerConfig(Device.CPU, DType.FLOAT64, 1, 2),
            JointImpedanceParameters(shared(np.eye(2)), shared(np.ones(2))),
            output,
        )
    np.testing.assert_array_equal(backing, (3.0, 4.0, 5.0))
    np.testing.assert_array_equal(output.parameter_status, (123,))


@pytest.mark.parametrize("scalar_dtype", (np.float32, np.float64))
@pytest.mark.parametrize("role", ("input", "parameter", "output", "status"))
def test_non_native_byte_order_is_rejected(scalar_dtype: Any, role: str) -> None:
    native_dtype = np.dtype(scalar_dtype)
    swapped_dtype = native_dtype.newbyteorder("S")
    output = OutputStorage(
        command=np.zeros((1, 2), dtype=swapped_dtype if role == "output" else native_dtype),
        parameter_status=np.zeros(
            1, dtype=np.dtype(np.uint64).newbyteorder("S") if role == "status" else np.uint64
        ),
        status=np.zeros(1, dtype=np.uint64),
        safety=SafetyState(
            last_valid_output=np.zeros((1, 2), dtype=native_dtype),
            valid_mask=np.zeros(1, dtype=np.bool_),
            hold_count=np.zeros(1, dtype=np.uint64),
        ),
    )
    parameters = JointImpedanceParameters(
        shared(np.eye(2, dtype=swapped_dtype if role == "parameter" else native_dtype)),
        shared(np.ones(2, dtype=native_dtype)),
    )
    config = ControllerConfig(
        Device.CPU, DType.FLOAT32 if scalar_dtype is np.float32 else DType.FLOAT64, 1, 2
    )
    with pytest.raises(ValueError, match="byte order|endian"):
        controller = JointImpedanceController(config, parameters, output)
        controller.reset()
        controller.step(
            np.array(((0.1, -0.1),), dtype=swapped_dtype),
            np.zeros((1, 2), dtype=native_dtype),
            np.zeros((1, 2), dtype=native_dtype),
            np.eye(2, dtype=native_dtype)[None],
        )


class _MetadataArray:
    def __init__(self, interface: dict[str, Any], *, cuda: bool = False) -> None:
        setattr(self, "__cuda_array_interface__" if cuda else "__array_interface__", interface)


@pytest.fixture
def array_backend() -> Any:
    # NVIDIA
    from nvidia.srl._controllers import nvidia_srl_controllers_cpp as extension

    return extension._controller_api


@pytest.mark.parametrize("cuda", (False, True), ids=("cpu", "cuda-parser-only"))
@pytest.mark.parametrize(
    "typestr", ("", "f8", "|f8", "<f16", "<i8", "<u4", "<f8junk", "float64", None, 8)
)
def test_array_parser_rejects_malformed_dtype(array_backend: Any, cuda: bool, typestr: Any) -> None:
    owner = np.zeros((1, 2), dtype=np.float64)
    interface = dict(owner.__array_interface__, typestr=typestr)
    with pytest.raises((ValueError, TypeError)):
        array_backend.describe_array(_MetadataArray(interface, cuda=cuda))


@pytest.mark.parametrize("cuda", (False, True), ids=("cpu", "cuda-parser-only"))
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("shape", (-1, 2)),
        ("shape", (1, 1, 1, 1, 1)),
        ("shape", (2**62, 8)),
        ("shape", (1.5, 2)),
        ("shape", (True, 2)),
        ("shape", [1, 2]),
        ("shape", None),
        ("data", (0, False)),
        ("data", (-1, False)),
        ("data", (True, False)),
        ("data", (None, False)),
        ("data", (8, "false")),
        ("data", (8,)),
        ("data", (8, False, 0)),
        ("strides", (16,)),
        ("strides", (16, 7)),
        ("strides", (16, -8)),
        ("strides", (16, 8.5)),
        ("strides", (16, True)),
        ("strides", (2**64, 8)),
        ("strides", [16, 8]),
    ),
)
def test_array_parser_rejects_malformed_metadata(
    array_backend: Any, cuda: bool, field: str, value: Any
) -> None:
    owner = np.zeros((1, 2), dtype=np.float64)
    interface = dict(owner.__array_interface__)
    interface[field] = value
    with pytest.raises((ValueError, TypeError, OverflowError)):
        array_backend.describe_array(_MetadataArray(interface, cuda=cuda))


@pytest.mark.parametrize("cuda", (False, True), ids=("cpu", "cuda-parser-only"))
@pytest.mark.parametrize("field", ("data", "typestr", "shape"))
def test_array_parser_rejects_missing_metadata(array_backend: Any, cuda: bool, field: str) -> None:
    owner = np.zeros((1, 2), dtype=np.float64)
    interface = dict(owner.__array_interface__)
    del interface[field]
    with pytest.raises(ValueError, match="missing|interface"):
        array_backend.describe_array(_MetadataArray(interface, cuda=cuda))


@pytest.mark.parametrize("scalar_dtype", (np.float32, np.float64, np.uint64, np.bool_))
def test_array_parser_preserves_native_metadata(array_backend: Any, scalar_dtype: Any) -> None:
    owner = np.zeros((2, 3), dtype=scalar_dtype)
    owner.flags.writeable = False
    metadata = array_backend.describe_array(owner)
    assert metadata["address"] == owner.__array_interface__["data"][0]
    expected_dtype = "bool" if scalar_dtype is np.bool_ else np.dtype(scalar_dtype).name
    assert metadata["dtype"] == expected_dtype
    assert metadata["device"] == "cpu"
    assert metadata["layout"] == "row_major"
    assert metadata["rank"] == 2
    assert tuple(metadata["shape"][:2]) == (2, 3)
    assert tuple(metadata["strides"][:2]) == (3, 1)
    assert metadata["read_only"] is True


@pytest.mark.parametrize("scalar_dtype", (np.float32, np.float64))
@pytest.mark.parametrize("kind", ("padded", "broadcast"))
def test_array_parser_preserves_native_strided_metadata(
    array_backend: Any, scalar_dtype: Any, kind: str
) -> None:
    owner = np.ones((2, 4), dtype=scalar_dtype)
    view = owner[:, :2] if kind == "padded" else np.broadcast_to(owner[:1, :2], (2, 2))
    metadata = array_backend.describe_array(view)
    assert metadata["address"] == view.__array_interface__["data"][0]
    assert metadata["layout"] == "strided"
    assert tuple(metadata["shape"][:2]) == (2, 2)
    assert tuple(metadata["strides"][:2]) == tuple(
        stride // view.itemsize for stride in view.strides
    )


@pytest.mark.parametrize("scalar_dtype", (np.float32, np.float64))
@pytest.mark.parametrize("cuda", (False, True), ids=("cpu", "cuda-parser-only"))
def test_array_parser_rejects_unaligned_storage(
    array_backend: Any, scalar_dtype: Any, cuda: bool
) -> None:
    itemsize = np.dtype(scalar_dtype).itemsize
    backing = bytearray(2 * itemsize + 1)
    unaligned = np.ndarray((1, 2), dtype=scalar_dtype, buffer=backing, offset=1)
    assert not unaligned.flags.aligned
    with pytest.raises(ValueError, match="align"):
        array_backend.describe_array(_MetadataArray(dict(unaligned.__array_interface__), cuda=cuda))


@pytest.mark.parametrize("scalar_dtype", (np.float32, np.float64))
def test_joint_controller_accepts_read_only_native_inputs_and_parameters(scalar_dtype: Any) -> None:
    def readonly(values: Any) -> Any:
        array = np.asarray(values, dtype=scalar_dtype)
        array.flags.writeable = False
        return array

    command = np.zeros((1, 2), dtype=scalar_dtype)
    output = OutputStorage(
        command,
        np.zeros(1, dtype=np.uint64),
        np.zeros(1, dtype=np.uint64),
        SafetyState(command.copy(), np.zeros(1, dtype=np.bool_), np.zeros(1, dtype=np.uint64)),
    )
    controller = JointImpedanceController(
        ControllerConfig(
            Device.CPU, DType.FLOAT32 if scalar_dtype is np.float32 else DType.FLOAT64, 1, 2
        ),
        JointImpedanceParameters(shared(readonly(((4, 0), (0, 9)))), shared(readonly((1, 1)))),
        output,
    )
    controller.reset()
    controller.step(
        readonly(((1, -1),)),
        readonly(((0.5, -0.5),)),
        readonly(((1, 2),)),
        readonly((((1, 0), (0, 1)),)),
    )
    np.testing.assert_allclose(
        command, ((7, -10),), rtol=1e-6 if scalar_dtype is np.float32 else 1e-12
    )
    np.testing.assert_array_equal(output.status, (0,))
    np.testing.assert_array_equal(output.safety.valid_mask, (True,))
    np.testing.assert_array_equal(output.safety.hold_count, (0,))


@pytest.mark.parametrize(
    "role",
    ("command", "parameter_status", "status", "last_valid_output", "valid_mask", "hold_count"),
)
def test_joint_controller_rejects_read_only_writable_roles(role: str) -> None:
    output = _output_storage(1, 2)
    owner = output if hasattr(output, role) else output.safety
    array = getattr(owner, role)
    array.flags.writeable = False
    with pytest.raises(ValueError, match="read.only|writ"):
        JointImpedanceController(
            ControllerConfig(Device.CPU, DType.FLOAT64, 1, 2),
            JointImpedanceParameters(shared(np.eye(2)), shared(np.ones(2))),
            output,
        )
    np.testing.assert_array_equal(output.command, ((0, 0),))
    np.testing.assert_array_equal(output.parameter_status, (0,))


@pytest.mark.parametrize("kind", ("negative", "broadcast", "padded", "transposed", "unaligned"))
def test_joint_controller_rejects_noncontiguous_or_unaligned_input(kind: str) -> None:
    output = _output_storage(2, 2)
    controller = JointImpedanceController(
        ControllerConfig(Device.CPU, DType.FLOAT64, 2, 2),
        JointImpedanceParameters(shared(np.eye(2)), shared(np.ones(2))),
        output,
    )
    controller.reset()
    if kind == "negative":
        position = np.ones((2, 2))[:, ::-1]
    elif kind == "broadcast":
        position = np.broadcast_to(np.ones((1, 2)), (2, 2))
    elif kind == "padded":
        position = np.ones((2, 4))[:, :2]
    elif kind == "transposed":
        position = np.ones((2, 2)).T
    else:
        position = np.ndarray((2, 2), dtype=np.float64, buffer=bytearray(33), offset=1)
    before_status = output.status.copy()
    with pytest.raises(ValueError, match="stride|contiguous|align|row.major"):
        controller.step(
            position, np.zeros((2, 2)), np.zeros((2, 2)), np.repeat(np.eye(2)[None], 2, axis=0)
        )
    np.testing.assert_array_equal(output.command, np.zeros((2, 2)))
    np.testing.assert_array_equal(output.status, before_status)
    np.testing.assert_array_equal(output.safety.valid_mask, (False, False))


def _cartesian_torque_fixture() -> (
    tuple[ControllerConfig, CartesianTorqueParameters, CartesianTorqueStorage]
):
    config = ControllerConfig(Device.CPU, DType.FLOAT64, 1, 7, CartesianFrame.ROBOT_BASE)
    parameters = CartesianTorqueParameters(
        OperationalSpaceMassParameters(shared(np.array(1e-6))),
        CartesianImpedanceParameters(shared(np.eye(6) * 4), shared(np.ones(6))),
        NullspaceParameters(shared(np.eye(7)), shared(np.eye(7))),
        TorqueFilterParameters(
            shared(np.full(7, -100.0)), shared(np.full(7, 100.0)), shared(np.full(7, 1000.0))
        ),
    )
    storage = CartesianTorqueStorage(
        OperationalSpaceMassStorage(
            np.zeros((1, 6, 6)),
            np.zeros(1, dtype=np.uint64),
            np.zeros(1, dtype=np.uint64),
            OperationalSpaceMassScratch(
                np.zeros((1, 7, 7)), np.zeros((1, 7, 6)), np.zeros((1, 6, 6))
            ),
        ),
        CartesianImpedanceStorage(_output_storage(1, 6), _inertial_state(1, 7)),
        _output_storage(1, 7),
        TaskWrenchToJointTorqueStorage(
            np.zeros((1, 7)),
            TorqueFilterStorage(
                _output_storage(1, 7),
                TorqueFilterState(np.zeros((1, 7)), np.zeros(1, dtype=np.bool_)),
            ),
        ),
    )
    return config, parameters, storage


def test_composite_rejects_cross_stage_overlap_before_parameter_writes() -> None:
    config, parameters, storage = _cartesian_torque_fixture()
    storage.mass.parameter_status[:] = 123
    task = replace(
        storage.task,
        output=replace(storage.task.output, parameter_status=storage.mass.parameter_status),
    )
    with pytest.raises(ValueError, match="overlap"):
        CartesianImpedanceTorqueController(config, parameters, replace(storage, task=task))
    np.testing.assert_array_equal(storage.mass.parameter_status, (123,))


@pytest.mark.parametrize("inplace", (False, True))
def test_composite_preserves_safe_storage_reuse(inplace: bool) -> None:
    config, parameters, storage = _cartesian_torque_fixture()
    intermediate = (
        storage.output.filter.output.command
        if inplace
        else storage.mass.scratch.joint_factor.reshape(-1)[:7].reshape(1, 7)
    )
    storage = replace(storage, output=replace(storage.output, unfiltered_joint_torque=intermediate))
    controller = CartesianImpedanceTorqueController(config, parameters, storage)
    controller.reset()
    for _ in range(3):
        controller.step(
            np.full((1, 6), 0.1),
            np.zeros((1, 6)),
            np.zeros((1, 6)),
            np.zeros((1, 7)),
            np.zeros((1, 7)),
            np.eye(7)[None],
            np.eye(6, 7)[None],
            np.full((1, 7), 0.2),
            np.array(0.001),
        )
        np.testing.assert_allclose(controller.output, ((0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.2),))
        np.testing.assert_array_equal(controller.status, (0,))


def test_controller_rejects_parameters_for_a_different_controller() -> None:
    """Typed parameter schemas reject accidental cross-controller configuration."""
    output = OutputStorage(
        command=np.zeros((1, 2), dtype=np.float64),
        parameter_status=np.zeros(1, dtype=np.uint64),
        status=np.zeros(1, dtype=np.uint64),
        safety=SafetyState(
            last_valid_output=np.zeros((1, 2), dtype=np.float64),
            valid_mask=np.zeros(1, dtype=np.bool_),
            hold_count=np.zeros(1, dtype=np.uint64),
        ),
    )
    wrong_parameters = CartesianAdmittanceParameters(
        stiffness_matrix=shared(np.eye(6, dtype=np.float64)),
        damping_matrix=shared(np.eye(6, dtype=np.float64)),
        virtual_mass_matrix=shared(np.eye(6, dtype=np.float64)),
        force_filter_threshold=shared(np.zeros(6, dtype=np.float64)),
        acceleration_limit=shared(np.ones(6, dtype=np.float64)),
        twist_limit=shared(np.ones(6, dtype=np.float64)),
        pose_limit=shared(np.ones(6, dtype=np.float64)),
    )

    with pytest.raises(TypeError, match="parameters must be JointImpedanceParameters"):
        JointImpedanceController(
            ControllerConfig(Device.CPU, DType.FLOAT64, batch_size=1, joint_dim=2),
            wrong_parameters,  # type: ignore[arg-type]
            output,
        )


def test_extension_exports_only_the_private_controller_backend() -> None:
    # NVIDIA
    from nvidia.srl._controllers import nvidia_srl_controllers_cpp as extension

    assert [name for name in dir(extension) if not name.startswith("__")] == ["_controller_api"]
    assert not hasattr(extension, "tensor")


def test_controller_config_validates_task_dimension() -> None:
    config = ControllerConfig(Device.CPU, DType.FLOAT64, batch_size=1)
    assert config.task_dim == 6
    for task_dim in (0, 13):
        with pytest.raises(ValueError, match=r"task_dim must be in \[1, 12\]"):
            ControllerConfig(Device.CPU, DType.FLOAT64, batch_size=1, task_dim=task_dim)


def test_nullspace_controller_accepts_twelve_task_rows() -> None:
    batch_size = 1
    joint_dim = 14
    config = ControllerConfig(
        Device.CPU,
        DType.FLOAT64,
        batch_size=batch_size,
        joint_dim=joint_dim,
        task_dim=12,
    )
    output = _output_storage(batch_size, joint_dim)
    controller = NullspaceController(
        config,
        NullspaceParameters(
            stiffness_matrix=shared(np.eye(joint_dim, dtype=np.float64)),
            damping_matrix=shared(np.eye(joint_dim, dtype=np.float64)),
        ),
        output,
    )
    controller.reset()
    jacobian = np.zeros((batch_size, 12, joint_dim), dtype=np.float64)
    jacobian[0, :, :12] = np.eye(12, dtype=np.float64)
    controller.step(
        np.zeros((batch_size, joint_dim), dtype=np.float64),
        np.zeros((batch_size, joint_dim), dtype=np.float64),
        np.eye(joint_dim, dtype=np.float64)[None, :, :],
        jacobian,
    )
    np.testing.assert_array_equal(output.command, np.zeros((batch_size, joint_dim)))
    np.testing.assert_array_equal(output.status, np.zeros(batch_size, dtype=np.uint64))


def test_bimanual_impedance_executes_coupled_twelve_dimensional_task() -> None:
    batch_size = 1
    joint_dim = 14
    task_dim = 12
    config = ControllerConfig(
        Device.CPU,
        DType.FLOAT64,
        batch_size=batch_size,
        joint_dim=joint_dim,
        cartesian_frame=CartesianFrame.MAIN_FRAME_ORIENTATION,
        task_dim=task_dim,
    )
    jacobian = np.zeros((batch_size, task_dim, joint_dim), dtype=np.float64)
    jacobian[0, :, :task_dim] = np.eye(task_dim, dtype=np.float64)
    mass_storage = OperationalSpaceMassStorage(
        cartesian_mass_matrix=np.zeros((batch_size, task_dim, task_dim), dtype=np.float64),
        parameter_status=np.zeros(batch_size, dtype=np.uint64),
        status=np.zeros(batch_size, dtype=np.uint64),
        scratch=OperationalSpaceMassScratch(
            joint_factor=np.zeros((batch_size, joint_dim, joint_dim), dtype=np.float64),
            solve_rhs=np.zeros((batch_size, joint_dim, task_dim), dtype=np.float64),
            cartesian_inverse=np.zeros((batch_size, task_dim, task_dim), dtype=np.float64),
        ),
    )
    mass = OperationalSpaceMass(
        config,
        OperationalSpaceMassParameters(regularization=shared(np.array(1.0e-6))),
        mass_storage,
    )
    mass.reset()
    mass.step(np.eye(joint_dim, dtype=np.float64)[None, :, :], jacobian)

    output = _output_storage(batch_size, task_dim)
    controller = BimanualCartesianImpedanceController(
        config,
        CartesianImpedanceParameters(
            stiffness_matrix=shared(np.eye(task_dim, dtype=np.float64)),
            damping_factors=shared(np.ones(task_dim, dtype=np.float64)),
        ),
        CartesianImpedanceStorage(
            output=output,
            state=_inertial_state(batch_size, joint_dim, task_dim),
        ),
    )
    controller.reset()
    controller.step(
        np.zeros((batch_size, task_dim), dtype=np.float64),
        np.zeros((batch_size, task_dim), dtype=np.float64),
        np.zeros((batch_size, task_dim), dtype=np.float64),
        np.zeros((batch_size, joint_dim), dtype=np.float64),
        mass_storage.cartesian_mass_matrix,
        jacobian,
        np.full(batch_size, 0.01, dtype=np.float64),
    )

    np.testing.assert_array_equal(output.command, np.zeros((batch_size, task_dim)))
    np.testing.assert_array_equal(output.status, np.zeros(batch_size, dtype=np.uint64))


def test_bimanual_impedance_rejects_non_bimanual_config() -> None:
    with pytest.raises(ValueError, match="joint_dim == 14"):
        BimanualCartesianImpedanceController(
            ControllerConfig(
                Device.CPU,
                DType.FLOAT64,
                batch_size=1,
                joint_dim=13,
                cartesian_frame=CartesianFrame.MAIN_FRAME_ORIENTATION,
                task_dim=12,
            ),
            CartesianImpedanceParameters(
                stiffness_matrix=shared(np.eye(12, dtype=np.float64)),
                damping_factors=shared(np.ones(12, dtype=np.float64)),
            ),
            CartesianImpedanceStorage(
                output=_output_storage(1, 12),
                state=_inertial_state(1, 13, 12),
            ),
        )


def test_bimanual_task_kinematics_constructs_decoupled_midpoint_coordinates() -> None:
    config = BimanualTaskConfig(
        Device.CPU,
        DType.FLOAT64,
        batch_size=1,
        joint_dim=14,
        cartesian_frame=CartesianFrame.MAIN_FRAME_ORIENTATION,
        task_dim=12,
        frames=BimanualFrameConfig(),
    )
    task_pose_error = np.zeros((1, 12), dtype=np.float64)
    task_jacobian = np.zeros((1, 12, 14), dtype=np.float64)
    status = np.zeros(1, dtype=np.uint64)
    kinematics = BimanualTaskKinematics(
        config,
        BimanualTaskStorage(task_pose_error, task_jacobian, status),
    )
    current_absolute = np.eye(4, dtype=np.float64)[None, :, :].copy()
    desired_absolute = current_absolute.copy()
    desired_absolute[0, 1, 3] = 0.0
    desired_absolute[0, :3, :3] = (
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    arm1_pose = current_absolute.copy()
    arm2_pose = current_absolute.copy()
    arm2_pose[0, 1, 3] = -0.4
    desired_relative = arm2_pose.copy()
    arm1_jacobian = np.zeros((1, 6, 7), dtype=np.float64)
    arm2_jacobian = np.zeros((1, 6, 7), dtype=np.float64)

    kinematics.reset()
    kinematics.step(
        desired_absolute,
        arm1_pose,
        arm2_pose,
        desired_relative,
        arm1_jacobian,
        arm2_jacobian,
    )

    np.testing.assert_allclose(task_pose_error[0, :3], (0.0, 0.2, 0.0), atol=1.0e-12)
    np.testing.assert_allclose(task_pose_error[0, 3:6], (0.0, 0.0, np.pi / 2.0))
    np.testing.assert_allclose(task_pose_error[0, 6:], np.zeros(6), atol=1.0e-12)
    np.testing.assert_array_equal(task_jacobian, np.zeros_like(task_jacobian))
    np.testing.assert_array_equal(status, np.zeros(1, dtype=np.uint64))


def test_complete_bimanual_controller_uses_independent_arm_nullspaces() -> None:
    batch_size = 1
    joint_dim = 14
    task_dim = 12
    config = BimanualTaskConfig(
        Device.CPU,
        DType.FLOAT64,
        batch_size=batch_size,
        joint_dim=joint_dim,
        cartesian_frame=CartesianFrame.MAIN_FRAME_ORIENTATION,
        task_dim=task_dim,
        frames=BimanualFrameConfig(),
    )
    kinematics_storage = BimanualTaskStorage(
        np.zeros((batch_size, task_dim), dtype=np.float64),
        np.zeros((batch_size, task_dim, joint_dim), dtype=np.float64),
        np.zeros(batch_size, dtype=np.uint64),
    )
    mass_storage = OperationalSpaceMassStorage(
        cartesian_mass_matrix=np.zeros((batch_size, task_dim, task_dim), dtype=np.float64),
        parameter_status=np.zeros(batch_size, dtype=np.uint64),
        status=np.zeros(batch_size, dtype=np.uint64),
        scratch=OperationalSpaceMassScratch(
            joint_factor=np.zeros((batch_size, joint_dim, joint_dim), dtype=np.float64),
            solve_rhs=np.zeros((batch_size, joint_dim, task_dim), dtype=np.float64),
            cartesian_inverse=np.zeros((batch_size, task_dim, task_dim), dtype=np.float64),
        ),
    )
    task_storage = CartesianImpedanceStorage(
        output=_output_storage(batch_size, task_dim),
        state=_inertial_state(batch_size, joint_dim, task_dim),
    )
    nullspace_storage = _output_storage(batch_size, joint_dim)
    filter_output = _output_storage(batch_size, joint_dim)
    output_storage = TaskWrenchToJointTorqueStorage(
        unfiltered_joint_torque=np.zeros((batch_size, joint_dim), dtype=np.float64),
        filter=TorqueFilterStorage(
            output=filter_output,
            state=TorqueFilterState(
                previous_command=np.zeros((batch_size, joint_dim), dtype=np.float64),
                initialized=np.zeros(batch_size, dtype=np.bool_),
            ),
        ),
    )
    stiffness = np.eye(joint_dim, dtype=np.float64) * 5.0
    damping = np.eye(joint_dim, dtype=np.float64)
    parameters = CartesianTorqueParameters(
        mass=OperationalSpaceMassParameters(
            regularization=shared(np.array(1.0e-6, dtype=np.float64)),
            minimum_pivot=shared(np.array(1.0e-12, dtype=np.float64)),
        ),
        task=CartesianImpedanceParameters(
            stiffness_matrix=shared(np.eye(task_dim, dtype=np.float64)),
            damping_factors=shared(np.ones(task_dim, dtype=np.float64)),
        ),
        nullspace=NullspaceParameters(
            stiffness_matrix=shared(stiffness),
            damping_matrix=shared(damping),
        ),
        output=TorqueFilterParameters(
            lower_limit=shared(np.full(joint_dim, -1000.0, dtype=np.float64)),
            upper_limit=shared(np.full(joint_dim, 1000.0, dtype=np.float64)),
            maximum_rate=shared(np.full(joint_dim, 1.0e9, dtype=np.float64)),
        ),
    )
    storage = BimanualCartesianImpedanceTorqueStorage(
        kinematics=kinematics_storage,
        mass=mass_storage,
        task=task_storage,
        nullspace=nullspace_storage,
        output=output_storage,
        task_velocity_error=np.zeros((batch_size, task_dim), dtype=np.float64),
    )
    controller = BimanualCartesianImpedanceTorqueController(config, parameters, storage)
    controller.reset()
    pose = np.eye(4, dtype=np.float64)[None, :, :]
    arm1_jacobian = np.zeros((batch_size, 6, 7), dtype=np.float64)
    arm2_jacobian = np.zeros_like(arm1_jacobian)
    arm1_jacobian[0, :, :6] = np.eye(6, dtype=np.float64)
    arm2_jacobian[0, :, :6] = np.eye(6, dtype=np.float64)
    position_error = np.zeros((batch_size, joint_dim), dtype=np.float64)
    position_error[0, 6] = 0.2
    position_error[0, 13] = -0.4
    controller.step(
        pose,
        pose,
        pose,
        pose,
        arm1_jacobian,
        arm2_jacobian,
        np.zeros((batch_size, task_dim), dtype=np.float64),
        np.zeros((batch_size, task_dim), dtype=np.float64),
        position_error,
        np.zeros((batch_size, joint_dim), dtype=np.float64),
        np.eye(joint_dim, dtype=np.float64)[None, :, :],
        np.zeros((batch_size, joint_dim), dtype=np.float64),
        np.full(batch_size, 0.001, dtype=np.float64),
    )

    np.testing.assert_allclose(controller.output[0, (6, 13)], (1.0, -2.0), atol=1.0e-9)
    np.testing.assert_array_equal(controller.status, np.zeros(batch_size, dtype=np.uint64))


def test_every_controller_executes_through_the_public_lifecycle() -> None:
    batch_size = 1
    joint_dim = 6
    config = ControllerConfig(
        Device.CPU,
        DType.FLOAT64,
        batch_size=batch_size,
        joint_dim=joint_dim,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
    )
    zeros6 = np.zeros((batch_size, 6), dtype=np.float64)
    identity6 = np.eye(6, dtype=np.float64)
    batch_identity6 = identity6[None, :, :].copy()
    dt = np.full(batch_size, 0.01, dtype=np.float64)

    filter_output = _output_storage(batch_size, joint_dim)
    torque_filter = TorqueFilter(
        config,
        TorqueFilterParameters(
            lower_limit=shared(np.full(joint_dim, -1.0, dtype=np.float64)),
            upper_limit=shared(np.ones(joint_dim, dtype=np.float64)),
            maximum_rate=shared(np.full(joint_dim, 10.0, dtype=np.float64)),
        ),
        TorqueFilterStorage(
            output=filter_output,
            state=TorqueFilterState(
                previous_command=np.zeros((batch_size, joint_dim), dtype=np.float64),
                initialized=np.zeros(batch_size, dtype=np.bool_),
            ),
        ),
    )
    torque_filter.reset()
    torque_filter.step(np.full((batch_size, joint_dim), 2.0, dtype=np.float64), dt)
    assert np.all(np.isfinite(filter_output.command))
    assert np.all(np.abs(filter_output.command) <= 1.0)

    nullspace_output = _output_storage(batch_size, joint_dim)
    nullspace = NullspaceController(
        config,
        NullspaceParameters(
            stiffness_matrix=shared(identity6.copy()),
            damping_matrix=shared(identity6.copy()),
        ),
        nullspace_output,
    )
    nullspace.reset()
    nullspace.step(zeros6, zeros6, batch_identity6, batch_identity6)
    np.testing.assert_allclose(nullspace_output.command, zeros6)
    np.testing.assert_array_equal(nullspace_output.status, np.zeros(batch_size, dtype=np.uint64))

    mass_storage = OperationalSpaceMassStorage(
        cartesian_mass_matrix=np.zeros((batch_size, 6, 6), dtype=np.float64),
        parameter_status=np.zeros(batch_size, dtype=np.uint64),
        status=np.zeros(batch_size, dtype=np.uint64),
        scratch=OperationalSpaceMassScratch(
            joint_factor=np.zeros((batch_size, joint_dim, joint_dim), dtype=np.float64),
            solve_rhs=np.zeros((batch_size, joint_dim, 6), dtype=np.float64),
            cartesian_inverse=np.zeros((batch_size, 6, 6), dtype=np.float64),
        ),
    )
    mass = OperationalSpaceMass(
        config,
        OperationalSpaceMassParameters(
            regularization=shared(np.array(1.0e-6)),
        ),
        mass_storage,
    )
    mass.reset()
    mass.step(batch_identity6, batch_identity6)
    np.testing.assert_allclose(
        mass_storage.cartesian_mass_matrix,
        batch_identity6 / (1.0 + 1.0e-6),
        rtol=1.0e-12,
    )

    impedance_output = _output_storage(batch_size, 6)
    impedance = CartesianImpedanceController(
        config,
        CartesianImpedanceParameters(
            stiffness_matrix=shared(identity6.copy()),
            damping_factors=shared(np.ones(6, dtype=np.float64)),
        ),
        CartesianImpedanceStorage(
            output=impedance_output,
            state=_inertial_state(batch_size, joint_dim),
        ),
    )
    impedance.reset()
    impedance.step(zeros6, zeros6, zeros6, zeros6, batch_identity6, batch_identity6, dt)
    np.testing.assert_allclose(impedance_output.command, zeros6)

    operational_output = _output_storage(batch_size, joint_dim)
    assert OperationalSpaceController is OperationalSpaceInverseDynamicsController
    operational = OperationalSpaceInverseDynamicsController(
        config,
        OperationalSpaceParameters(
            position_gain=shared(np.ones(6, dtype=np.float64)),
            velocity_gain=shared(np.ones(6, dtype=np.float64)),
        ),
        operational_output,
    )
    operational.reset()
    operational.step(
        zeros6,
        zeros6,
        zeros6,
        zeros6,
        batch_identity6,
        batch_identity6,
        zeros6,
    )
    np.testing.assert_allclose(operational_output.command, zeros6)

    force_output = _output_storage(batch_size, 6)
    force = CartesianForceController(
        config,
        _force_parameters(),
        CartesianForceStorage(output=force_output, state=_force_state(batch_size)),
    )
    force.reset()
    force.step(zeros6, zeros6, zeros6, zeros6, dt)
    np.testing.assert_allclose(force_output.command, zeros6)

    unified_output = _output_storage(batch_size, 6)
    unified = CartesianUnifiedForceImpedanceController(
        config,
        CartesianUnifiedForceImpedanceParameters(
            stiffness_matrix=shared(identity6.copy()),
            damping_factors=shared(np.ones(6, dtype=np.float64)),
            force=_force_parameters(),
        ),
        UnifiedControllerStorage(
            output=unified_output,
            state=UnifiedControllerState(
                impedance=_inertial_state(batch_size, joint_dim),
                force=_force_state(batch_size),
            ),
            scratch=UnifiedControllerScratch(
                impedance_wrench=np.zeros((batch_size, 6), dtype=np.float64),
                force_wrench=np.zeros((batch_size, 6), dtype=np.float64),
                impedance_status=np.zeros(batch_size, dtype=np.uint64),
                force_status=np.zeros(batch_size, dtype=np.uint64),
            ),
        ),
    )
    unified.reset()
    unified.step(
        zeros6,
        zeros6,
        zeros6,
        zeros6,
        batch_identity6,
        batch_identity6,
        zeros6,
        zeros6,
        zeros6,
        dt,
    )
    np.testing.assert_allclose(unified_output.command, zeros6)

    variable_output = _output_storage(batch_size, 6)
    variable = VariableCartesianImpedanceController(
        config,
        VariableCartesianImpedanceParameters(
            initial_stiffness_matrix=shared(identity6.copy()),
            maximum_stiffness=shared(np.full(6, 2.0, dtype=np.float64)),
            minimum_stiffness=shared(np.zeros(6, dtype=np.float64)),
            maximum_stiffness_rate=shared(np.full(6, 10.0, dtype=np.float64)),
            damping_factors=shared(np.ones(6, dtype=np.float64)),
        ),
        VariableImpedanceStorage(
            output=variable_output,
            state=VariableImpedanceState(
                current_stiffness_matrix=np.zeros((batch_size, 6, 6), dtype=np.float64),
                previous_stiffness_matrix=np.zeros((batch_size, 6, 6), dtype=np.float64),
                stiffness_initialized=np.zeros(batch_size, dtype=np.bool_),
                inertial=_inertial_state(batch_size, joint_dim),
            ),
            scratch=VariableImpedanceScratch(
                stiffness_wrench=np.zeros((batch_size, 6), dtype=np.float64),
                damping_wrench=np.zeros((batch_size, 6), dtype=np.float64),
                inertial_wrench=np.zeros((batch_size, 6), dtype=np.float64),
                stiffness_status=np.zeros(batch_size, dtype=np.uint64),
                damping_status=np.zeros(batch_size, dtype=np.uint64),
                inertial_status=np.zeros(batch_size, dtype=np.uint64),
            ),
        ),
    )
    variable.reset()
    variable.step(
        zeros6,
        batch_identity6,
        zeros6,
        zeros6,
        zeros6,
        batch_identity6,
        batch_identity6,
        dt,
    )
    np.testing.assert_allclose(variable_output.command, zeros6)


@pytest.mark.parametrize(
    "measured_force_n, expected_command_n",
    [(1.0, 1.0), (1.25, 0.5), (-1.0, 5.0)],
    ids=["at-target", "above-target", "opposite-sign"],
)
def test_direct_force_preserves_robot_on_environment_feedback_sign(
    measured_force_n: float, expected_command_n: float
) -> None:
    config = ControllerConfig(
        device=Device.CPU,
        dtype=DType.FLOAT64,
        batch_size=1,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
        use_shaping_function=False,
    )
    proportional_gain = np.zeros(6)
    proportional_gain[2] = 2.0
    parameters = replace(_force_parameters(), proportional_gain=shared(proportional_gain))
    output = _output_storage(1, 6)
    controller = CartesianForceController(
        config, parameters, CartesianForceStorage(output=output, state=_force_state(1))
    )
    controller.reset()

    zero = np.zeros((1, 6))
    external_wrench = zero.copy()
    external_wrench[0, 2] = measured_force_n
    desired_wrench = zero.copy()
    desired_wrench[0, 2] = 1.0
    expected = zero.copy()
    expected[0, 2] = expected_command_n
    controller.step(external_wrench, desired_wrench, zero, zero, np.array([0.01]))

    assert int(output.status[0]) == 0
    np.testing.assert_allclose(output.command, expected, rtol=0.0, atol=1.0e-12)


def _force_authority_fixture(
    runtime: Any,
    dtype: Any,
    batch: int,
    *,
    seed: float = 0.4,
    parameters: ForceControllerParameters | None = None,
) -> tuple[CartesianForceController, CartesianForceStorage]:
    config = ControllerConfig(
        device=runtime.device,
        dtype=DType.FLOAT32 if dtype is np.float32 else DType.FLOAT64,
        batch_size=batch,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
        use_shaping_function=True,
        safe_output_policy=SafeOutputPolicy.HOLD_LAST_VALID,
        max_hold_steps=3,
    )
    zeros = lambda: runtime.zeros((batch, 6), dtype)
    storage = CartesianForceStorage(
        output=OutputStorage(
            command=zeros(),
            parameter_status=runtime.zeros(batch, np.uint64),
            status=runtime.zeros(batch, np.uint64),
            safety=SafetyState(
                last_valid_output=zeros(),
                valid_mask=runtime.zeros(batch, np.bool_),
                hold_count=runtime.zeros(batch, np.uint64),
            ),
        ),
        state=ForceControllerState(
            differentiator_previous_error=zeros(),
            differentiator_initialized=runtime.zeros(batch, np.bool_),
            integrator_previous_error=zeros(),
            integrated_error=zeros(),
            integrator_initialized=runtime.zeros(batch, np.bool_),
        ),
    )
    if parameters is None:
        parameters = ForceControllerParameters(
            shared(np.zeros(6, dtype=dtype)),
            shared(np.zeros(6, dtype=dtype)),
            shared(np.ones(6, dtype=dtype)),
            shared(np.full(6, seed, dtype=dtype)),
            shared(np.full(6, 2, dtype=dtype)),
            shared(np.ones(6, dtype=dtype)),
        )
    controller = CartesianForceController(
        config, runtime.tree(parameters), storage, runtime.context
    )
    controller.reset(context=runtime.context)
    return controller, storage


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_force_authority_zero_shaping_for_100_intervals(runtime: Any, dtype: Any) -> None:
    controller, storage = _force_authority_fixture(runtime, dtype, 2, seed=0)
    zero = runtime.zeros((2, 6), dtype)
    desired = runtime.array(np.ones((2, 6), dtype=dtype))
    pose = runtime.array(np.full((2, 6), 3, dtype=dtype))
    dt = runtime.array(np.full(2, 0.01, dtype=dtype))
    for _ in range(101):
        controller.step_with_authority(
            zero, desired, zero, pose, dt, ForceAuthorityInputs(), runtime.context
        )
        np.testing.assert_array_equal(runtime.numpy(storage.output.command), 0)
        np.testing.assert_array_equal(runtime.numpy(storage.state.integrated_error), 0)
        np.testing.assert_array_equal(runtime.numpy(storage.output.status), 0)
    np.testing.assert_array_equal(runtime.numpy(storage.state.integrator_previous_error), 0)
    np.testing.assert_array_equal(runtime.numpy(storage.state.differentiator_previous_error), 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "hold", ["partial-shaping", "zero-shaping", "contact", "limit", "override"]
)
def test_force_authority_transfer(runtime: Any, dtype: Any, hold: str) -> None:
    controller, storage = _force_authority_fixture(runtime, dtype, 2)
    zero = runtime.zeros((2, 6), dtype)
    desired = runtime.array(np.ones((2, 6), dtype=dtype))
    dt = runtime.array(np.full(2, 0.01, dtype=dtype))
    unrestricted = ForceAuthorityInputs()
    tolerance = 2e-6 if dtype is np.float32 else 1e-12

    def tick(authority: ForceAuthorityInputs = unrestricted, pose: Any = zero) -> None:
        controller.step_with_authority(zero, desired, zero, pose, dt, authority, runtime.context)
        np.testing.assert_array_equal(runtime.numpy(storage.output.status), 0)

    def assert_row(row: int, integral: float, command: float, sample: float) -> None:
        np.testing.assert_allclose(
            runtime.numpy(storage.state.integrated_error)[row], integral, atol=tolerance, rtol=0
        )
        np.testing.assert_allclose(
            runtime.numpy(storage.output.command)[row], command, atol=tolerance, rtol=0
        )
        np.testing.assert_array_equal(
            runtime.numpy(storage.state.integrator_previous_error)[row], sample
        )

    tick()
    assert_row(0, 0.4, 1.4, 1)
    pose_host = np.zeros((2, 6), dtype=dtype)
    pose = zero
    authority = unrestricted
    limited_seed = 0.4
    held_request = 1.4
    if hold in ("partial-shaping", "zero-shaping"):
        pose_host[0] = 1.5 if hold == "partial-shaping" else 3
        pose = runtime.array(pose_host)
        held_request = 0.7 if hold == "partial-shaping" else 0
    elif hold == "contact":
        authority = ForceAuthorityInputs(contact_active=runtime.array(np.array([False, True])))
        held_request = 0
    else:
        gate = runtime.array(np.broadcast_to([[False], [True]], (2, 6)).copy())
        authority = ForceAuthorityInputs(integration_allowed=gate)
        applied = np.minimum(runtime.numpy(storage.output.command)[0], 1.2)
        np.testing.assert_allclose(applied, 1.2, atol=tolerance, rtol=0)
        if hold == "override":
            limited_seed, held_request = 0.2, 1.2
            tick(
                replace(
                    authority,
                    integral_override=runtime.array(np.full((2, 6), limited_seed, dtype=dtype)),
                    integral_override_mask=runtime.array(np.array([True, False])),
                ),
                pose,
            )
            assert_row(0, 0.2, 1.2, 0)
    tick(authority, pose)
    assert_row(0, limited_seed, held_request, 0)
    progress = 0.42 if hold == "override" else 0.41
    assert_row(1, progress, 1 + progress, 1)
    for _ in range(3):
        tick(authority, pose)
        assert_row(0, limited_seed, held_request, 0)
    controller.reset(runtime.array(np.array([False, True])), runtime.context)
    tick()
    assert_row(0, limited_seed + 0.005, 1 + limited_seed + 0.005, 1)
    assert_row(1, 0.4, 1.4, 1)
    tick()
    assert_row(1, 0.41, 1.41, 1)

    # Method switches reset both histories. Zero error isolates the legacy seed.
    controller.reset(context=runtime.context)
    controller.step(desired, desired, zero, zero, dt, runtime.context)
    assert_row(0, 0.4, 1.0, 0)
    controller.step(desired, desired, zero, zero, dt, runtime.context)
    assert_row(0, 0.4, 1.4, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_force_authority_direction_selection_and_dense_gains(runtime: Any, dtype: Any) -> None:
    batch = 6
    zeros = np.zeros((batch, 6), dtype=dtype)
    zero = runtime.array(zeros)
    dt = runtime.array(np.full(batch, 0.01, dtype=dtype))
    desired = runtime.array(
        np.ascontiguousarray(np.broadcast_to([1, 2, 0, 0, 0, 0], (batch, 6)), dtype=dtype)
    )
    feedforward = runtime.array(
        np.ascontiguousarray(np.broadcast_to([3, 4, 0, 0, 0, 0], (batch, 6)), dtype=dtype)
    )
    select = np.ones((batch, 6), dtype=np.bool_)
    select[:, 0] = False
    direction = runtime.array(select)
    parameters = ForceControllerParameters(
        shared(np.zeros(6, dtype=dtype)),
        shared(np.zeros(6, dtype=dtype)),
        shared(np.zeros(6, dtype=dtype)),
        shared(np.asarray([0, 0.4, 0, 0, 0, 0], dtype=dtype)),
        shared(np.full(6, 2, dtype=dtype)),
        shared(np.ones(6, dtype=dtype)),
    )
    controller, storage = _force_authority_fixture(runtime, dtype, batch, parameters=parameters)
    authority = ForceAuthorityInputs(direction_mask=direction)
    controller.step_with_authority(zero, desired, feedforward, zero, dt, authority, runtime.context)
    np.testing.assert_array_equal(
        runtime.numpy(storage.output.command), np.broadcast_to([0, 6, 0, 0, 0, 0], (batch, 6))
    )

    kp = np.zeros((6, 6), dtype=dtype)
    kp[0, 1], kp[1, 0] = 7, 2
    kd = np.zeros((batch, 6, 6), dtype=dtype)
    kd[:, 1, 0] = np.arange(1, batch + 1)
    ki = np.eye(6, dtype=dtype)
    ki[0, 1] = 3
    parameters = replace(
        parameters,
        proportional_gain=shared(kp),
        differentiator_gain=per_batch(kd),
        integral_gain=shared(ki),
    )
    controller.apply_parameters(runtime.tree(parameters), runtime.context)
    controller.reset(context=runtime.context)
    controller.step_with_authority(zero, desired, feedforward, zero, dt, authority, runtime.context)
    np.testing.assert_allclose(runtime.numpy(storage.output.command)[:, :2], [[0, 8.4]] * batch)
    measured = zeros.copy()
    measured[:, 0] = -1
    measured[:, 2] = -1
    external = runtime.array(measured)
    controller.step_with_authority(
        external, desired, feedforward, zero, dt, authority, runtime.context
    )
    np.testing.assert_allclose(
        runtime.numpy(storage.output.command)[:, 1], 10.4 + 100 * np.arange(1, batch + 1)
    )
    np.testing.assert_array_equal(runtime.numpy(storage.output.command)[:, 0], 0)
    np.testing.assert_allclose(
        runtime.numpy(storage.state.integrated_error)[:, 1:3], [[0.4, 0.005]] * batch
    )
    np.testing.assert_array_equal(runtime.numpy(storage.state.integrator_previous_error)[:, :2], 0)
    np.testing.assert_array_equal(
        runtime.numpy(storage.state.differentiator_previous_error)[:, :2], 2
    )
    controller.step_with_authority(
        external, desired, feedforward, zero, dt, ForceAuthorityInputs(), runtime.context
    )
    np.testing.assert_allclose(
        runtime.numpy(storage.state.integrated_error)[:, :3], [[0.01, 0.41, 0.015]] * batch
    )
    np.testing.assert_allclose(
        runtime.numpy(storage.output.command)[:, :2], [[19.24, 10.41]] * batch
    )

    # Rank two with explicit per-batch batching at B=6 is diagonal.
    diagonal = np.zeros((batch, 6), dtype=dtype)
    diagonal[:, 1] = np.arange(1, batch + 1)
    controller.apply_parameters(
        runtime.tree(replace(parameters, proportional_gain=per_batch(diagonal))), runtime.context
    )
    controller.reset(context=runtime.context)
    controller.step(zero, desired, feedforward, zero, dt, runtime.context)
    np.testing.assert_array_equal(
        runtime.numpy(storage.output.command)[:, 1], 6 + 2 * np.arange(1, batch + 1)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "veto", ["contact", "direction", "zero-shaping", "partial-shaping", "invalid-shaping"]
)
def test_force_authority_fault_cache_veto(runtime: Any, dtype: Any, veto: str) -> None:
    controller, storage = _force_authority_fixture(runtime, dtype, 2)
    zero = runtime.zeros((2, 6), dtype)
    desired = runtime.array(np.ones((2, 6), dtype=dtype))
    dt = runtime.array(np.full(2, 0.01, dtype=dtype))
    invalid_dt = runtime.array(np.array([0, 0.01], dtype=dtype))
    default = ForceAuthorityInputs()
    controller.step_with_authority(zero, desired, zero, zero, dt, default, runtime.context)
    snapshots = {
        name: runtime.numpy(value)[0].copy() for name, value in vars(storage.state).items()
    }
    pose = np.zeros((2, 6), dtype=dtype)
    authority = default
    if veto == "contact":
        authority = replace(default, contact_active=runtime.array(np.array([False, True])))
    elif veto == "direction":
        mask = np.ones((2, 6), dtype=np.bool_)
        mask[0, 0] = False
        authority = replace(default, direction_mask=runtime.array(mask))
    else:
        pose[0, 0] = {"zero-shaping": 3, "partial-shaping": 1.5, "invalid-shaping": np.nan}[veto]
    all_vetoed = veto in ("contact", "invalid-shaping")
    expected = np.array([0] + [0 if all_vetoed else 1.4] * 5)
    for count, current_authority, current_pose in (
        (1, authority, runtime.array(pose)),
        (2, default, zero),
    ):
        controller.step_with_authority(
            zero, desired, zero, current_pose, invalid_dt, current_authority, runtime.context
        )
        np.testing.assert_allclose(runtime.numpy(storage.output.command)[0], expected)
        np.testing.assert_allclose(
            runtime.numpy(storage.output.safety.last_valid_output)[0], expected
        )
        assert runtime.numpy(storage.output.safety.hold_count)[0] == count
        status = STATUS_INVALID_DT | STATUS_SAFE_MODE
        if not all_vetoed:
            status |= STATUS_OUTPUT_HELD
        if veto == "invalid-shaping" and count == 1:
            status |= STATUS_NON_FINITE_INPUT
        np.testing.assert_array_equal(runtime.numpy(storage.output.status), [status, 0])
        for name, before in snapshots.items():
            np.testing.assert_array_equal(runtime.numpy(getattr(storage.state, name))[0], before)
    controller.step_with_authority(zero, desired, zero, zero, dt, default, runtime.context)
    np.testing.assert_allclose(runtime.numpy(storage.output.safety.last_valid_output)[0], 1.41)
    np.testing.assert_array_equal(runtime.numpy(storage.output.safety.hold_count), 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_force_authority_override_validation_and_raw_overflow(runtime: Any, dtype: Any) -> None:
    kp = np.zeros(6, dtype=dtype)
    ki = np.full(6, 0.125, dtype=dtype)
    parameters = ForceControllerParameters(
        shared(kp),
        shared(kp),
        shared(ki),
        shared(kp),
        shared(np.full(6, 2, dtype=dtype)),
        shared(np.ones(6, dtype=dtype)),
    )
    controller, storage = _force_authority_fixture(runtime, dtype, 2, parameters=parameters)
    zero = runtime.zeros((2, 6), dtype)
    dt = runtime.array(np.full(2, 0.01, dtype=dtype))
    default = ForceAuthorityInputs()
    row_mask = runtime.array(np.array([True, False]))
    max_value = float(np.finfo(dtype).max)
    seed = np.full((2, 6), (1 - 1 / 1024) * max_value, dtype=dtype)
    seed[1] = np.nan  # Inactive override values are ignored.
    override = ForceAuthorityInputs(
        integral_override=runtime.array(seed), integral_override_mask=row_mask
    )
    initial_error = np.zeros((2, 6), dtype=dtype)
    initial_error[0] = max_value / 4
    desired = runtime.array(initial_error)
    controller.step_with_authority(zero, desired, zero, zero, dt, override, runtime.context)
    np.testing.assert_array_equal(runtime.numpy(storage.state.integrated_error)[0], seed[0])
    np.testing.assert_array_equal(runtime.numpy(storage.output.status), 0)
    controller.step_with_authority(zero, desired, zero, zero, dt, default, runtime.context)
    # Above was the first eligible tick after the override. Its half step already overflows.
    status = STATUS_NON_FINITE_INPUT | STATUS_SAFE_MODE | STATUS_OUTPUT_HELD
    np.testing.assert_array_equal(runtime.numpy(storage.output.status), [status, 0])

    controller.reset(context=runtime.context)
    contact = runtime.array(np.array([False, True]))
    controller.step_with_authority(
        zero, desired, zero, zero, dt, replace(override, contact_active=contact), runtime.context
    )
    np.testing.assert_array_equal(runtime.numpy(storage.state.integrated_error)[0], seed[0])
    np.testing.assert_array_equal(runtime.numpy(storage.output.command)[0], 0)

    # Initialize with a large seed and a full previous integration sample.
    controller.apply_parameters(
        runtime.tree(replace(parameters, initial_output=shared(seed[0].copy()))), runtime.context
    )
    controller.reset(context=runtime.context)
    controller.step_with_authority(zero, desired, zero, zero, dt, default, runtime.context)
    snapshots = {name: runtime.numpy(value).copy() for name, value in vars(storage.state).items()}
    before = runtime.numpy(storage.output.command).copy()
    status_before = runtime.numpy(storage.output.status).copy()
    invalid = [
        replace(override, integral_override_mask=None),
        replace(override, integral_override=None),
        replace(default, contact_active=storage.state.integrator_initialized),
        replace(override, integral_override=storage.output.command),
        replace(default, direction_mask=runtime.zeros((2, 5), np.bool_)),
        replace(default, direction_mask=runtime.zeros((2, 6), np.uint64)),
    ]
    if runtime.device is Device.CPU:
        invalid.append(replace(default, direction_mask=np.ones((2, 12), dtype=bool)[:, ::2]))
        # The read view begins inside writable storage and crosses the batch boundary.
        overlap = storage.output.command.view(np.uint8).reshape(-1)[1:13].reshape(2, 6).view(bool)
        invalid.append(replace(default, direction_mask=overlap))
    else:
        invalid.append(replace(default, direction_mask=np.ones((2, 6), dtype=bool)))
    for malformed in invalid:
        with pytest.raises(ValueError, match="force authority|integral override"):
            controller.step_with_authority(
                zero, desired, zero, zero, dt, malformed, runtime.context
            )
        np.testing.assert_array_equal(runtime.numpy(storage.output.command), before)
        np.testing.assert_array_equal(runtime.numpy(storage.output.status), status_before)
        for name, value in snapshots.items():
            np.testing.assert_array_equal(runtime.numpy(getattr(storage.state, name)), value)

    current = initial_error.copy()
    current[0] += max_value / 1024
    controller.step_with_authority(
        zero, runtime.array(current), zero, zero, dt, default, runtime.context
    )
    np.testing.assert_array_equal(runtime.numpy(storage.output.status), [status, 0])
    for name, value in snapshots.items():
        np.testing.assert_array_equal(runtime.numpy(getattr(storage.state, name))[0], value[0])
    bad_override = replace(
        override, integral_override=runtime.array(np.full((2, 6), np.nan, dtype=dtype))
    )
    controller.step_with_authority(zero, desired, zero, zero, dt, bad_override, runtime.context)
    np.testing.assert_array_equal(runtime.numpy(storage.output.status), [status, 0])
    for name, value in snapshots.items():
        np.testing.assert_array_equal(runtime.numpy(getattr(storage.state, name))[0], value[0])


def test_static_impedance_and_unified_force_admittance_python_surface() -> None:
    joint_output = _output_storage(1, 2)
    joint = StaticJointImpedanceController(
        JointBlockConfig(
            device=Device.CPU,
            dtype=DType.FLOAT64,
            batch_size=1,
            joint_dim=2,
            mode=ComponentMode.DIAGONAL,
        ),
        StaticJointImpedanceParameters(
            stiffness=shared(np.array([10.0, 20.0])),
            damping=shared(np.array([2.0, 4.0])),
        ),
        joint_output,
    )
    joint.step(np.array([[1.0, -1.0]]), np.array([[0.5, 0.25]]))
    np.testing.assert_allclose(joint_output.command, [[11.0, -19.0]])

    config = ControllerConfig(
        device=Device.CPU,
        dtype=DType.FLOAT64,
        batch_size=1,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
    )
    cartesian_output = _output_storage(1, 6)
    cartesian = StaticCartesianImpedanceController(
        config,
        StaticCartesianImpedanceParameters(
            stiffness_matrix=shared(np.eye(6)), damping_matrix=shared(np.eye(6))
        ),
        cartesian_output,
    )
    cartesian.step(np.ones((1, 6)), np.full((1, 6), 2.0))
    np.testing.assert_allclose(cartesian_output.command, np.full((1, 6), 3.0))

    output = _output_storage(1, 6)
    admittance = AdmittanceState(
        pose_offset=np.zeros((1, 6)),
        twist=np.zeros((1, 6)),
        pose_previous_signal=np.zeros((1, 6)),
        twist_previous_signal=np.zeros((1, 6)),
        pose_integrator_initialized=np.zeros(1, dtype=np.bool_),
        twist_integrator_initialized=np.zeros(1, dtype=np.bool_),
    )
    force_state = _force_state(1)
    unified = CartesianUnifiedForceAdmittanceController(
        config,
        CartesianUnifiedForceAdmittanceParameters(
            stiffness_matrix=shared(np.zeros((6, 6))),
            damping_matrix=shared(np.zeros((6, 6))),
            virtual_mass_matrix=shared(np.eye(6)),
            acceleration_limit=shared(np.full(6, 100.0)),
            twist_limit=shared(np.full(6, 100.0)),
            pose_limit=shared(np.full(6, 100.0)),
            force=ForceErrorPidParameters(
                proportional_gain=shared(np.ones(6)),
                differentiator_gain=shared(np.zeros(6)),
                integral_gain=shared(np.zeros(6)),
                initial_integral=shared(np.zeros(6)),
                integral_lower_limit=shared(np.full(6, -10.0)),
                integral_upper_limit=shared(np.full(6, 10.0)),
                error_deadzone=shared(np.full(6, 0.5)),
            ),
        ),
        CartesianUnifiedForceAdmittanceStorage(
            output=output,
            state=UnifiedForceAdmittanceState(force=force_state, admittance=admittance),
            command_twist=np.zeros((1, 6)),
        ),
    )
    unified.step(np.ones((1, 6)), np.zeros((1, 6)), np.zeros((1, 6)), np.ones(1))
    np.testing.assert_allclose(output.command, np.full((1, 6), -0.5))
    pose_before_failure = admittance.pose_offset.copy()
    force_before_failure = force_state.differentiator_previous_error.copy()
    unified.step(np.ones((1, 6)), np.zeros((1, 6)), np.zeros((1, 6)), np.zeros(1))
    np.testing.assert_array_equal(admittance.pose_offset, pose_before_failure)
    np.testing.assert_array_equal(force_state.differentiator_previous_error, force_before_failure)


def test_unified_force_admittance_equal_wrenches_have_zero_drive() -> None:
    config = ControllerConfig(
        device=Device.CPU,
        dtype=DType.FLOAT64,
        batch_size=1,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
    )
    output = _output_storage(1, 6)
    state = AdmittanceState(
        pose_offset=np.zeros((1, 6)),
        twist=np.zeros((1, 6)),
        pose_previous_signal=np.zeros((1, 6)),
        twist_previous_signal=np.zeros((1, 6)),
        pose_integrator_initialized=np.zeros(1, dtype=np.bool_),
        twist_integrator_initialized=np.zeros(1, dtype=np.bool_),
    )
    proportional_gain = np.zeros(6)
    proportional_gain[2] = 2.0
    controller = CartesianUnifiedForceAdmittanceController(
        config,
        CartesianUnifiedForceAdmittanceParameters(
            stiffness_matrix=shared(np.zeros((6, 6))),
            damping_matrix=shared(np.zeros((6, 6))),
            virtual_mass_matrix=shared(np.eye(6)),
            acceleration_limit=None,
            twist_limit=None,
            pose_limit=None,
            force=ForceErrorPidParameters(
                proportional_gain=shared(proportional_gain),
                differentiator_gain=shared(np.zeros(6)),
                integral_gain=shared(np.zeros(6)),
                initial_integral=shared(np.zeros(6)),
                integral_lower_limit=None,
                integral_upper_limit=None,
                error_deadzone=shared(np.zeros(6)),
            ),
        ),
        CartesianUnifiedForceAdmittanceStorage(
            output=output,
            state=UnifiedForceAdmittanceState(force=_force_state(1), admittance=state),
            command_twist=np.zeros((1, 6)),
        ),
    )
    controller.reset()

    desired_wrench = np.zeros((1, 6))
    desired_wrench[0, 2] = -1.0
    zero = np.zeros((1, 6))
    controller.step(desired_wrench, desired_wrench.copy(), zero, np.array([0.01]))

    assert int(output.status[0]) == 0
    for motion in (output.command, controller.twist, controller.pose_offset):
        np.testing.assert_allclose(motion, zero, rtol=0.0, atol=1.0e-12)


def _admittance_with_optional_limits(
    runtime, dtype, kind, limits, *, batch_size=1, seed=None, stiffness=None
):
    zeros = lambda shape: runtime.zeros(shape, dtype)
    flags = lambda: runtime.zeros(batch_size, np.bool_)
    parameter = lambda values: shared(runtime.array(np.asarray(values, dtype=dtype)))
    config = ControllerConfig(
        runtime.device,
        DType(np.dtype(dtype).name),
        batch_size,
        cartesian_frame=CartesianFrame.ROBOT_BASE,
    )
    state = AdmittanceState(
        pose_offset=zeros((batch_size, 6)),
        twist=zeros((batch_size, 6)),
        pose_previous_signal=zeros((batch_size, 6)),
        twist_previous_signal=zeros((batch_size, 6)),
        pose_integrator_initialized=flags(),
        twist_integrator_initialized=flags(),
    )
    if seed is not None:
        state = replace(state, **{name: runtime.array(values) for name, values in seed.items()})
    output = OutputStorage(
        command=zeros((batch_size, 6)),
        parameter_status=runtime.zeros(batch_size, np.uint64),
        status=runtime.zeros(batch_size, np.uint64),
        safety=SafetyState(zeros((batch_size, 6)), flags(), runtime.zeros(batch_size, np.uint64)),
    )
    motion_limits = {
        name: limits.get(name) for name in ("acceleration_limit", "twist_limit", "pose_limit")
    }
    parameters = dict(
        stiffness_matrix=parameter(np.zeros((6, 6)) if stiffness is None else stiffness),
        damping_matrix=parameter(np.zeros((6, 6))),
        virtual_mass_matrix=parameter(np.eye(6)),
        **{
            name: None if value is None else parameter(np.full(6, value))
            for name, value in motion_limits.items()
        },
    )
    if kind == "normal":
        controller = CartesianAdmittancePoseController(
            config,
            CartesianAdmittanceParameters(
                **parameters, force_filter_threshold=parameter(np.zeros(6))
            ),
            CartesianAdmittanceStorage(
                output=output, state=state, command_twist=zeros((batch_size, 6))
            ),
            runtime.context,
        )
    else:
        force_state = ForceControllerState(
            differentiator_previous_error=zeros((batch_size, 6)),
            differentiator_initialized=flags(),
            integrator_previous_error=zeros((batch_size, 6)),
            integrated_error=zeros((batch_size, 6)),
            integrator_initialized=flags(),
        )
        controller = CartesianUnifiedForceAdmittanceController(
            config,
            CartesianUnifiedForceAdmittanceParameters(
                **parameters,
                force=ForceErrorPidParameters(
                    proportional_gain=parameter(np.zeros(6)),
                    differentiator_gain=parameter(np.zeros(6)),
                    integral_gain=parameter(np.zeros(6)),
                    initial_integral=parameter(np.zeros(6)),
                    integral_lower_limit=None,
                    integral_upper_limit=None,
                    error_deadzone=parameter(np.zeros(6)),
                ),
            ),
            CartesianUnifiedForceAdmittanceStorage(
                output=output,
                state=UnifiedForceAdmittanceState(force_state, state),
                command_twist=zeros((batch_size, 6)),
            ),
            runtime.context,
        )
    if seed is None:
        controller.reset(context=runtime.context)
    return controller, output


@pytest.mark.parametrize("runtime", [Device.CPU], indirect=True)
def test_plain_admittance_follows_signed_disturbance(runtime: Any) -> None:
    controller, output = _admittance_with_optional_limits(
        runtime,
        np.float64,
        "normal",
        dict(acceleration_limit=None, twist_limit=None, pose_limit=None),
    )
    external_wrench = np.zeros((1, 6))
    external_wrench[0, 2] = -0.5
    feedforward_wrench = np.zeros_like(external_wrench)
    dt = np.array([0.01])

    # The first step initializes the trapezoidal integrators.
    for _ in range(2):
        controller.step(external_wrench, feedforward_wrench, dt, runtime.context)
        assert int(output.status[0]) == 0

    orthogonal_axes = [0, 1, 3, 4, 5]
    for motion in (output.command, controller.twist, controller.pose_offset):
        assert motion[0, 2] < 0.0
        np.testing.assert_allclose(
            motion[:, orthogonal_axes], np.zeros((1, 5)), rtol=0.0, atol=1.0e-12
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["normal", "force"])
@pytest.mark.parametrize(
    "limit,value,expected",
    [
        (None, None, (10.0, 1.0, 0.05)),
        ("acceleration_limit", 2.0, (2.0, 0.2, 0.01)),
        ("twist_limit", 0.4, (10.0, 0.4, 0.02)),
        ("pose_limit", 0.02, (10.0, 1.0, 0.02)),
    ],
)
def test_admittance_motion_limits_are_independently_optional(
    runtime, dtype, kind, limit, value, expected
):
    limits = dict(acceleration_limit=None, twist_limit=None, pose_limit=None)
    if limit is not None:
        limits[limit] = value
    controller, output = _admittance_with_optional_limits(runtime, dtype, kind, limits)
    signs = np.array([[1, -1, 1, -1, 1, -1]], dtype=dtype)
    zero = runtime.zeros((1, 6), dtype)
    feedforward = runtime.array(signs * 10.0)
    dt = runtime.array(np.array([0.1], dtype=dtype))
    if kind == "normal":
        # The normal controller initializes its trapezoidal integrators on the first step.
        controller.step(zero, feedforward, dt, runtime.context)
        controller.step(zero, feedforward, dt, runtime.context)
    else:
        controller.step(zero, zero, feedforward, dt, runtime.context)
    runtime.synchronize()
    state = controller.storage.state
    endpoint = state.twist if kind == "normal" else state.admittance.twist
    for actual, magnitude in zip(
        (output.command, endpoint, controller.pose_offset),
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(runtime.numpy(actual), signs * magnitude, atol=1.0e-6)
    np.testing.assert_allclose(
        runtime.numpy(controller.twist), signs * (expected[2] / 0.1), atol=1.0e-6
    )
    status = int(runtime.numpy(output.status)[0])
    assert not status & STATUS_SAFE_MODE
    assert bool(status & STATUS_SATURATION) == (limit is not None)


def _rotation_exp(phi):
    x, y, z = phi
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    angle = np.linalg.norm(phi)
    return (
        np.eye(3)
        + np.sinc(angle / np.pi) * skew
        + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * (skew @ skew)
    )


def _rotation_increment(start, end):
    relative = end @ start.T
    skew = 0.5 * (relative - relative.T)
    axis_sin = skew[[2, 0, 1], [1, 2, 0]]
    sine = np.linalg.norm(axis_sin)
    cosine = 0.5 * (np.trace(relative) - 1)
    return axis_sin * (np.arctan2(sine, cosine) / sine) if sine else axis_sin


def _sampled_twist(start, end, dt):
    return np.r_[
        (end[:3] - start[:3]) / dt,
        _rotation_increment(_rotation_exp(start[3:]), _rotation_exp(end[3:])) / dt,
    ]


def _check_moving_reference_sample(start, end, command, time, dt, tolerance):
    initial_reference = _rotation_exp(np.array([0.3, -0.4, 0.65]))
    reference_rate = np.array([0.2, 0.9, -0.1])
    reference_velocity = np.array([-0.3, 0.1, 0.42])
    initial_tcp = np.array([0.5, 0.4, 0.9])
    ref_start = _rotation_exp(time * reference_rate) @ initial_reference
    ref_end = _rotation_exp((time + dt) * reference_rate) @ initial_reference
    p_start = initial_tcp + time * reference_velocity
    p_end = initial_tcp + (time + dt) * reference_velocity
    q_start, q_end = _rotation_exp(start[3:]), _rotation_exp(end[3:])
    relative_step = _rotation_exp(dt * command[3:])
    relative_translation = dt * command[:3]

    for attached in (False, True):
        if attached:
            start_tcp, end_tcp = p_start + ref_start @ start[:3], p_end + ref_end @ end[:3]
            start_rotation, end_rotation = ref_start @ q_start, ref_end @ q_end
            expected_delta = (
                dt * reference_velocity
                + (ref_end - ref_start) @ start[:3]
                + ref_end @ relative_translation
            )
            expected_step = ref_end @ relative_step @ ref_start.T
        else:
            start_tcp, end_tcp = p_start + start[:3], p_end + end[:3]
            start_rotation, end_rotation = q_start @ ref_start, q_end @ ref_end
            expected_delta = dt * reference_velocity + relative_translation
            expected_step = relative_step @ q_start @ ref_end @ ref_start.T @ q_start.T
        np.testing.assert_allclose((end_tcp - start_tcp) / dt, expected_delta / dt, atol=tolerance)
        np.testing.assert_allclose(
            _rotation_increment(start_rotation, end_rotation) / dt,
            _rotation_increment(np.eye(3), expected_step) / dt,
            atol=tolerance,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["normal", "force"])
@pytest.mark.parametrize(
    "initial_phi,omega",
    [
        ((1, 0, 0), (0, 0, 1)),
        ((0, 0, np.pi - 0.02), (0, 0, 1)),
        ((1e-7, 0, 0), (0, 1e-6, 0)),
    ],
    ids=["noncommuting", "principal-chart-crossing", "small-angle"],
)
def test_admittance_integrates_spatial_twist(runtime, dtype, kind, initial_phi, omega):
    dt = float(dtype(0.1))
    seed = np.array([[0.4, -0.2, 0.6, *initial_phi]], dtype=dtype)
    twist = np.array([[0, 0, 0, *omega]], dtype=dtype)
    controller, _ = _admittance_with_optional_limits(
        runtime,
        dtype,
        kind,
        {},
        seed={"pose_offset": seed, "twist": twist},
    )
    zeros = runtime.zeros((1, 6), dtype)
    duration = runtime.array(np.array([dt], dtype=dtype))
    tick = lambda feedforward: controller.step(
        *((zeros, zeros) if kind == "force" else (zeros,)),
        feedforward,
        duration,
        runtime.context,
    )
    state = controller.storage.state
    state = state if kind == "normal" else state.admittance
    assert controller.twist is controller.storage.command_twist
    np.testing.assert_array_equal(runtime.numpy(controller.twist), 0)
    if kind == "normal":
        tick(zeros)
        np.testing.assert_allclose(runtime.numpy(state.pose_offset), seed)
        np.testing.assert_array_equal(runtime.numpy(state.twist), twist)
        np.testing.assert_array_equal(runtime.numpy(state.pose_previous_signal), twist)
        np.testing.assert_array_equal(runtime.numpy(controller.twist), 0)
    runtime.captured_step(lambda: tick(zeros))
    result = runtime.numpy(controller.pose_offset)[0].copy()
    tolerance = 3e-5 if dtype == np.float32 else 1e-10
    initial = _rotation_exp(seed[0, 3:])
    expected = _rotation_exp(dt * twist[0, 3:].astype(np.float64)) @ initial
    np.testing.assert_allclose(
        _rotation_increment(expected, _rotation_exp(result[3:])), 0, atol=tolerance
    )
    np.testing.assert_array_equal(result[:3], seed[0, :3])
    np.testing.assert_allclose(runtime.numpy(controller.twist)[0], twist[0], atol=tolerance)
    np.testing.assert_allclose(
        runtime.numpy(controller.twist)[0], _sampled_twist(seed[0], result, dt), atol=tolerance
    )
    assert np.linalg.norm(result[3:]) <= np.pi + tolerance
    _check_moving_reference_sample(
        seed[0], result, runtime.numpy(controller.twist)[0], 0.0, dt, tolerance
    )
    if kind == "force":
        np.testing.assert_array_equal(runtime.numpy(state.pose_previous_signal), seed)
        np.testing.assert_array_equal(runtime.numpy(state.twist_previous_signal), twist)

    # Introduce an acceleration off the previous rotation axis.
    drive = np.array([[2, 0, -3, 0.5, -2, 1.5]], dtype=dtype)
    tick(runtime.array(drive))
    updated = runtime.numpy(controller.pose_offset)[0].copy()
    endpoint = twist[0] + (0.5 if kind == "normal" else 1.0) * dt * drive[0]
    np.testing.assert_allclose(runtime.numpy(state.twist)[0], endpoint, atol=tolerance)
    mean = (endpoint.astype(np.float64) + twist[0]) * 0.5
    expected = _rotation_exp(dt * mean[3:]) @ _rotation_exp(result[3:])
    np.testing.assert_allclose(
        _rotation_increment(expected, _rotation_exp(updated[3:])), 0, atol=tolerance
    )
    np.testing.assert_allclose(updated[:3], result[:3] + dt * mean[:3], atol=tolerance)
    np.testing.assert_allclose(
        runtime.numpy(controller.twist)[0], _sampled_twist(result, updated, dt), atol=tolerance
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["normal", "force"])
def test_admittance_projection_reset_and_row_isolation(runtime, dtype, kind):
    dt = float(dtype(0.1))
    seed = np.tile(np.array([0.02, 0, 0, 0, 0, 0.02], dtype=dtype), (2, 1))
    endpoint = np.tile(np.array([1, 0, 0, 0, 0, 1], dtype=dtype), (2, 1))
    controller, _ = _admittance_with_optional_limits(
        runtime,
        dtype,
        kind,
        {"pose_limit": 0.05},
        batch_size=2,
        seed={
            "pose_offset": seed,
            "twist": endpoint,
            "pose_previous_signal": np.full((2, 6), -42, dtype=dtype),
            "pose_integrator_initialized": np.ones(2, dtype=np.bool_),
            "twist_integrator_initialized": np.ones(2, dtype=np.bool_),
        },
    )
    zero = runtime.zeros((2, 6), dtype)

    def tick(periods, feedforward=zero):
        controller.step(
            *((zero, zero) if kind == "force" else (zero,)),
            feedforward,
            runtime.array(np.array(periods, dtype=dtype)),
            runtime.context,
        )

    tick([dt, dt])
    state = controller.storage.state
    state = state if kind == "normal" else state.admittance
    target = runtime.numpy(controller.pose_offset).copy()
    command = runtime.numpy(controller.twist).copy()
    np.testing.assert_allclose(target[:, [0, 5]], 0.05)
    np.testing.assert_allclose(command[:, [0, 5]], 0.3)
    np.testing.assert_allclose(command[0], _sampled_twist(seed[0], target[0], dt), atol=5e-6)
    np.testing.assert_array_equal(runtime.numpy(state.twist), endpoint)
    _check_moving_reference_sample(seed[0], target[0], command[0], 0.0, dt, 5e-6)
    if kind == "normal":
        np.testing.assert_array_equal(runtime.numpy(state.pose_previous_signal), endpoint)

    controller.reset(runtime.array(np.array([True, False])), runtime.context)
    state_after_reset = runtime.numpy(state.pose_offset).copy()
    np.testing.assert_array_equal(state_after_reset[0], 0)
    np.testing.assert_array_equal(state_after_reset[1], target[1])
    np.testing.assert_array_equal(runtime.numpy(controller.twist)[0], 0)
    np.testing.assert_array_equal(runtime.numpy(controller.twist)[1], command[1])
    np.testing.assert_array_equal(runtime.numpy(state.twist)[0], 0)

    # The unmasked row retains its virtual endpoint even when held by the projection.
    tick([dt, dt])
    np.testing.assert_array_equal(runtime.numpy(controller.twist), 0)
    np.testing.assert_array_equal(runtime.numpy(state.pose_offset), state_after_reset)
    np.testing.assert_array_equal(runtime.numpy(state.twist)[1], endpoint[1])
    _check_moving_reference_sample(
        state_after_reset[0], state_after_reset[0], np.zeros(6), dt, dt, 5e-6
    )
    _check_moving_reference_sample(target[1], target[1], np.zeros(6), dt, dt, 5e-6)

    # A rejected row publishes zero while the next row completes an advancing interval.
    reverse = np.tile(np.array([-25, 0, 0, 0, 0, -25], dtype=dtype), (2, 1))
    tick([dt, dt], runtime.array(reverse))
    before_failure = runtime.numpy(state.pose_offset).copy()
    history = [runtime.numpy(value).copy() for value in vars(state).values()]
    if kind == "force":
        history += [
            runtime.numpy(value).copy() for value in vars(controller.storage.state.force).values()
        ]
    tick([0, dt], runtime.array(reverse))
    np.testing.assert_array_equal(runtime.numpy(controller.twist)[0], 0)
    np.testing.assert_array_equal(runtime.numpy(state.pose_offset)[0], before_failure[0])
    state_values = list(vars(state).values())
    if kind == "force":
        state_values += list(vars(controller.storage.state.force).values())
    for before, value in zip(history, state_values, strict=True):
        np.testing.assert_array_equal(runtime.numpy(value)[0], before[0])
    after = runtime.numpy(state.pose_offset)[1]
    np.testing.assert_allclose(
        runtime.numpy(controller.twist)[1], _sampled_twist(before_failure[1], after, dt), atol=5e-6
    )
    assert np.any(after != before_failure[1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["normal", "force"])
def test_admittance_canonical_seed_and_overflow_hold(runtime, dtype, kind):
    pi = np.pi
    pose = np.array(
        [
            [0, 0, 0, 1.0 + 2 * pi, 0, 0],
            [0, 0, 0, 1.0, 0, 0],
            [0, 0, 0, -pi, 0, 0],
        ],
        dtype=dtype,
    )
    seed = {
        "pose_offset": pose,
        "pose_integrator_initialized": np.ones(3, dtype=np.bool_),
        "twist_integrator_initialized": np.ones(3, dtype=np.bool_),
    }
    controller, output = _admittance_with_optional_limits(
        runtime,
        dtype,
        kind,
        {"pose_limit": 2.0, "twist_limit": 4.0},
        batch_size=3,
        seed=seed,
        stiffness=np.eye(6),
    )
    zeros = runtime.zeros((3, 6), dtype)

    def tick(dt, drive):
        controller.step(
            *((zeros, zeros) if kind == "force" else (zeros,)),
            drive,
            runtime.array(np.array(dt, dtype=dtype)),
            runtime.context,
        )

    tick([0.1, 0.1, 0.1], zeros)
    acceleration = runtime.numpy(output.command)
    np.testing.assert_allclose(acceleration[:2, 3], -1, atol=3e-6)
    np.testing.assert_allclose(
        runtime.numpy(controller.pose_offset)[0],
        runtime.numpy(controller.pose_offset)[1],
        atol=3e-6,
    )

    # The negative-axis encoding of a half-turn has positive-x stiffness coordinates.
    np.testing.assert_allclose(acceleration[2, 3], -pi, atol=3e-6)

    before = runtime.numpy(controller.pose_offset).copy()
    forcing = np.zeros((3, 6), dtype=dtype)
    forcing[:, 0] = 3
    tick([np.finfo(dtype).max, 0.1, 0.1], runtime.array(forcing))
    assert int(runtime.numpy(output.status)[0]) & STATUS_SAFE_MODE
    assert not int(runtime.numpy(output.status)[1]) & STATUS_SAFE_MODE
    np.testing.assert_array_equal(runtime.numpy(controller.twist)[0], 0)
    np.testing.assert_array_equal(runtime.numpy(controller.pose_offset)[0], before[0])
    assert runtime.numpy(controller.pose_offset)[1, 0] > before[1, 0]


@pytest.mark.parametrize("kind", ["normal", "force"])
def test_admittance_command_twist_storage(runtime, kind):
    controller, output = _admittance_with_optional_limits(runtime, np.float64, kind, {})
    storage = controller.storage
    descriptors = type(controller).requirements(controller.config).outputs
    assert descriptors[3].name == "command_twist"
    assert descriptors[3].shape == (1, 6)
    np.testing.assert_array_equal(runtime.numpy(storage.command_twist), 0)
    config, parameters, cls = controller.config, controller.parameters, type(controller)
    with pytest.raises(TypeError, match="command_twist"):
        type(storage)(storage.output, storage.state)
    for bad, reason in (
        (runtime.zeros((1, 5), np.float64), "shape"),
        (runtime.zeros((1, 6), np.float32), "dtype"),
        (output.command, "alias|overlap"),
    ):
        with pytest.raises(ValueError, match=reason):
            cls(config, parameters, replace(storage, command_twist=bad), runtime.context)
    if runtime.device == Device.CPU:
        backing = np.zeros(7)
        bad_output = replace(output, command=backing[:6].reshape(1, 6))
        partial = replace(storage, output=bad_output, command_twist=backing[1:].reshape(1, 6))
        readonly = np.zeros((1, 6))
        readonly.flags.writeable = False
        with pytest.raises(ValueError, match="writable"):
            cls(config, parameters, replace(storage, command_twist=readonly), runtime.context)
        with pytest.raises(ValueError, match="alias|overlap"):
            cls(config, parameters, partial, runtime.context)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("lower,upper", [(None, None), (-0.3, None), (None, 0.4), (-0.3, 0.4)])
def test_force_admittance_integral_bounds_are_optional(runtime, dtype, lower, upper):
    controller, output = _admittance_with_optional_limits(
        runtime,
        dtype,
        "force",
        dict(acceleration_limit=None, twist_limit=None, pose_limit=None),
    )
    bound = lambda value: (
        None if value is None else shared(runtime.array(np.full(6, value, dtype=dtype)))
    )
    force = dataclasses.replace(
        controller.parameters.force,
        integral_gain=shared(runtime.array(np.ones(6, dtype=dtype))),
        integral_lower_limit=bound(lower),
        integral_upper_limit=bound(upper),
    )
    controller.apply_parameters(
        dataclasses.replace(controller.parameters, force=force), runtime.context
    )
    signs = np.array([[1, -1, 1, -1, 1, -1]], dtype=dtype)
    zero = runtime.zeros((1, 6), dtype)
    controller.step(
        runtime.array(signs * 1000.0),
        zero,
        zero,
        runtime.array(np.array([0.1], dtype=dtype)),
        runtime.context,
    )
    runtime.synchronize()
    expected = np.where(
        signs < 0, 100.0 if upper is None else upper, -100.0 if lower is None else lower
    )
    np.testing.assert_allclose(runtime.numpy(output.command), expected, atol=1.0e-5)
    np.testing.assert_allclose(
        runtime.numpy(controller.storage.state.force.integrated_error),
        expected,
        atol=1.0e-5,
    )
    assert int(runtime.numpy(output.status)[0]) == 0


@pytest.mark.parametrize("limit", ["acceleration_limit", "twist_limit", "pose_limit"])
@pytest.mark.parametrize("invalid_value", [-1.0, float("nan"), float("inf")])
def test_force_admittance_still_rejects_invalid_supplied_limits(runtime, limit, invalid_value):
    limits = dict(acceleration_limit=None, twist_limit=None, pose_limit=None)
    limits[limit] = invalid_value
    controller, output = _admittance_with_optional_limits(runtime, np.float64, "force", limits)
    runtime.synchronize()
    assert int(runtime.numpy(output.parameter_status)[0]) & STATUS_INVALID_PARAMETER
    zero = runtime.zeros((1, 6), np.float64)
    controller.step(zero, zero, zero, runtime.array(np.array([0.1])), runtime.context)
    runtime.synchronize()
    assert int(runtime.numpy(output.status)[0]) & STATUS_SAFE_MODE
    np.testing.assert_array_equal(runtime.numpy(output.command), np.zeros((1, 6)))


@pytest.mark.parametrize("kind", ("joint_diagonal", "joint_dense", "cartesian"))
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_static_controllers_use_caller_stream_and_graph(runtime, kind, dtype):
    dimension = 6 if kind == "cartesian" else 2
    scalar_kind = DType.FLOAT32 if dtype == np.float32 else DType.FLOAT64
    output = runtime.tree(_output_storage(2, dimension))
    output = replace(output, command=runtime.zeros((2, dimension), dtype))
    # All floating storage must match the requested scalar type.
    output = replace(
        output,
        safety=replace(output.safety, last_valid_output=runtime.zeros((2, dimension), dtype)),
    )
    diagonal = kind == "joint_diagonal"
    stiffness = np.full(dimension, 2, dtype) if diagonal else np.eye(dimension, dtype=dtype) * 2
    damping = np.ones(dimension, dtype) if diagonal else np.eye(dimension, dtype=dtype)
    stiffness_parameter = shared(runtime.array(stiffness))
    damping_parameter = shared(runtime.array(damping))
    if kind == "cartesian":
        config = ControllerConfig(
            runtime.device, scalar_kind, 2, cartesian_frame=CartesianFrame.ROBOT_BASE
        )
        parameters = StaticCartesianImpedanceParameters(stiffness_parameter, damping_parameter)
        controller = StaticCartesianImpedanceController(config, parameters, output, runtime.context)
    else:
        config = JointBlockConfig(
            runtime.device,
            scalar_kind,
            2,
            dimension,
            mode=ComponentMode.DIAGONAL if diagonal else ComponentMode.DENSE,
        )
        parameters = StaticJointImpedanceParameters(stiffness_parameter, damping_parameter)
        controller = StaticJointImpedanceController(config, parameters, output, runtime.context)
    controller.reset(context=runtime.context)
    first = runtime.array(np.ones((2, dimension), dtype))
    second = runtime.array(np.ones((2, dimension), dtype))
    runtime.captured_step(lambda: controller.step(first, second, context=runtime.context))
    np.testing.assert_allclose(runtime.numpy(output.command), 3)
    np.testing.assert_array_equal(runtime.numpy(output.status), 0)
