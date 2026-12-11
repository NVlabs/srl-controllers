# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Recover public damping matrices and check the mass-normalized modal law."""

# Standard Library
import os
from itertools import product
from typing import Any

# Third Party
import numpy as np
import pytest
from numpy.typing import NDArray

# NVIDIA
import nvidia.srl.controllers as ctl

# Local Folder
from .conftest import ArrayRuntime
from .public_blocks_test import storage_for

CONTROLLERS = {
    "joint_damping": ctl.JointDampingDoubleDiagonalization,
    "cartesian_damping": ctl.CartesianDampingDoubleDiagonalization,
    "joint_impedance": ctl.JointImpedanceController,
    "cartesian_impedance": ctl.CartesianImpedanceController,
    "variable_impedance": ctl.VariableCartesianImpedanceController,
    "unified_force_impedance": ctl.CartesianUnifiedForceImpedanceController,
    "variable_unified_force_impedance": ctl.VariableCartesianUnifiedForceImpedanceController,
    "bimanual_impedance": ctl.BimanualCartesianImpedanceController,
    "cartesian_torque": ctl.CartesianImpedanceTorqueController,
    "variable_torque": ctl.VariableCartesianImpedanceTorqueController,
    "unified_force_torque": ctl.CartesianUnifiedForceImpedanceTorqueController,
    "bimanual_torque": ctl.BimanualCartesianImpedanceTorqueController,
}
DEVICES = [ctl.Device.CPU]
if os.environ.get("CONTROLLERS_TEST_CUDA") == "1":
    DEVICES.append(ctl.Device.CUDA)


def _matrix_cases() -> list[Any]:
    return [
        pytest.param(
            device,
            interface,
            precision,
            layout,
            batch,
            id=f"{device.value}-{interface}-{precision}-{layout}-b{batch}",
        )
        for device, interface, precision, layout, batch in product(
            DEVICES, CONTROLLERS, ("f32", "f64"), ("shared", "per_batch"), (1, 16, 256)
        )
    ]


def _batched(matrix: NDArray[Any], batch: int) -> NDArray[Any]:
    return np.broadcast_to(matrix, (batch, *matrix.shape)).copy()


def _modal_oracle(
    mass: NDArray[Any], stiffness: NDArray[Any], ratios: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    root = np.linalg.cholesky(mass.astype(np.float64))
    left = np.linalg.solve(root, stiffness.astype(np.float64))
    normalized = np.linalg.solve(root, left.swapaxes(-1, -2)).swapaxes(-1, -2)
    eigenvalues, modes = np.linalg.eigh(normalized)
    frequencies = np.sqrt(np.maximum(eigenvalues, 0))
    coordinate_to_mode = np.linalg.solve(root.swapaxes(-1, -2), modes)
    modal_diagonal = 2 * ratios.astype(np.float64) * frequencies
    basis = root @ modes
    damping = (basis * modal_diagonal[..., None, :]) @ basis.swapaxes(-1, -2)
    return damping, coordinate_to_mode, modal_diagonal, frequencies


def _assert_matrix(
    measured: NDArray[Any],
    mass: NDArray[Any],
    stiffness: NDArray[Any],
    ratios: NDArray[Any],
    tolerance: float,
) -> None:
    expected, modes, modal_diagonal, frequencies = _modal_oracle(mass, stiffness, ratios)
    scale = max(1.0, float(np.max(abs(expected))))
    np.testing.assert_allclose(measured, expected, rtol=tolerance, atol=tolerance * scale)
    np.testing.assert_allclose(measured, measured.swapaxes(-1, -2), rtol=0, atol=tolerance * scale)
    symmetric = (measured.astype(np.float64) + measured.swapaxes(-1, -2)) / 2
    assert np.min(np.linalg.eigvalsh(symmetric)) >= -tolerance * scale
    mixed = modes @ np.linspace(-1, 1, measured.shape[-1])
    for directions in (modes, mixed[..., None]):
        projected = directions.swapaxes(-1, -2) @ symmetric @ directions
        assert np.min(np.diagonal(projected, axis1=-2, axis2=-1)) >= -tolerance * scale
    projected = modes.swapaxes(-1, -2) @ measured @ modes
    diagonal = np.eye(measured.shape[-1]) * modal_diagonal[..., None, :]
    np.testing.assert_allclose(
        projected, diagonal, rtol=tolerance, atol=tolerance * max(1, float(np.max(diagonal)))
    )
    positive = frequencies > 0
    achieved = np.diagonal(projected, axis1=-2, axis2=-1)[positive] / (2 * frequencies[positive])
    np.testing.assert_allclose(achieved, ratios[positive], rtol=tolerance, atol=tolerance)


def _parameters(
    interface: str,
    stiffness: NDArray[Any],
    ratios: NDArray[Any],
    layout: str,
    batch: int,
    joints: int,
) -> Any:
    def gain(values: Any) -> ctl.Parameter:
        values = np.asarray(values, dtype=stiffness.dtype)
        return (
            ctl.per_batch(_batched(values, batch)) if layout == "per_batch" else ctl.shared(values)
        )

    if layout == "per_batch":
        modal = ctl.per_batch(ratios)
    else:
        modal = ctl.shared(ratios[0].copy())
    if interface == "joint_damping":
        return ctl.JointDampingDoubleDiagonalizationParameters(modal)
    if interface == "cartesian_damping":
        return ctl.CartesianDampingDoubleDiagonalizationParameters(modal)
    if interface == "joint_impedance":
        return ctl.JointImpedanceParameters(gain(stiffness), modal)

    force = ctl.ForceControllerParameters(
        gain(np.zeros(6)),
        gain(np.zeros(6)),
        gain(np.zeros(6)),
        gain(np.zeros(6)),
        gain(np.full(6, 10)),
        gain(np.full(6, 5)),
    )
    task: Any
    if interface.startswith("variable"):
        variable_args = (
            gain(stiffness),
            gain(np.full(6, 1000)),
            gain(np.zeros(6)),
            gain(np.full(6, 1000)),
            modal,
        )
        if interface == "variable_unified_force_impedance":
            return ctl.VariableCartesianUnifiedForceImpedanceControllerParameters(
                *variable_args,
                force.proportional_gain,
                force.differentiator_gain,
                force.integral_gain,
                force.initial_output,
                force.maximum_distance,
                force.shaping_distance,
            )
        task = ctl.VariableCartesianImpedanceParameters(*variable_args)
    elif interface.startswith("unified_force"):
        task = ctl.CartesianUnifiedForceImpedanceParameters(gain(stiffness), modal, force)
    else:
        task = ctl.CartesianImpedanceParameters(gain(stiffness), modal)

    if not interface.endswith("_torque"):
        return task
    return ctl.CartesianTorqueParameters(
        ctl.OperationalSpaceMassParameters(ctl.shared(np.asarray(1e-6, dtype=stiffness.dtype))),
        task,
        ctl.NullspaceParameters(gain(np.eye(joints)), gain(np.eye(joints))),
        ctl.TorqueFilterParameters(
            gain(np.full(joints, -1e5)), gain(np.full(joints, 1e5)), gain(np.full(joints, 1e8))
        ),
    )


def _storage(interface: str, config: ctl.ControllerConfig, runtime: ArrayRuntime) -> Any:
    name = CONTROLLERS[interface].__name__
    if interface.endswith("_damping") or interface == "variable_unified_force_impedance":
        return storage_for(name, config, runtime.zeros)

    batch, dim, joints = config.batch_size, config.task_dim, config.joint_dim

    def signal(*shape: int) -> Any:
        return runtime.zeros((batch, *shape), config.dtype.value)

    def flags() -> Any:
        return runtime.zeros((batch,), np.uint64)

    def initialized() -> Any:
        return runtime.zeros((batch,), np.bool_)

    def output(width: int) -> ctl.OutputStorage:
        return ctl.OutputStorage(
            signal(width),
            flags(),
            flags(),
            ctl.SafetyState(signal(width), initialized(), flags()),
        )

    if interface == "joint_impedance":
        return output(joints)
    inertial = ctl.InertialState(signal(dim, dim), signal(dim, joints), initialized())
    task_output = output(dim)
    task: Any
    if interface.startswith("variable"):
        task = ctl.VariableImpedanceStorage(
            task_output,
            ctl.VariableImpedanceState(signal(dim, dim), signal(dim, dim), initialized(), inertial),
            ctl.VariableImpedanceScratch(
                signal(dim), signal(dim), signal(dim), flags(), flags(), flags()
            ),
        )
    elif interface.startswith("unified_force"):
        force = ctl.ForceControllerState(
            signal(dim), initialized(), signal(dim), signal(dim), initialized()
        )
        task = ctl.UnifiedControllerStorage(
            task_output,
            ctl.UnifiedControllerState(inertial, force),
            ctl.UnifiedControllerScratch(signal(dim), signal(dim), flags(), flags()),
        )
    else:
        task = ctl.CartesianImpedanceStorage(task_output, inertial)
    if not interface.endswith("_torque"):
        return task

    mass = ctl.OperationalSpaceMassStorage(
        signal(dim, dim),
        flags(),
        flags(),
        ctl.OperationalSpaceMassScratch(
            signal(joints, joints), signal(joints, dim), signal(dim, dim)
        ),
    )
    torque = ctl.TaskWrenchToJointTorqueStorage(
        signal(joints),
        ctl.TorqueFilterStorage(
            output(joints), ctl.TorqueFilterState(signal(joints), initialized())
        ),
    )
    if interface == "bimanual_torque":
        kinematics = ctl.BimanualTaskStorage(signal(dim), signal(dim, joints), flags())
        return ctl.BimanualCartesianImpedanceTorqueStorage(
            kinematics, mass, task, output(joints), torque, signal(dim)
        )
    return ctl.CartesianTorqueStorage(mass, task, output(joints), torque)


def _inputs(
    interface: str, mass: NDArray[Any], stiffness: NDArray[Any], joints: int
) -> dict[str, NDArray[Any]]:
    batch, dim, _ = mass.shape
    dtype = mass.dtype
    vector = np.zeros((batch, dim), dtype=dtype)
    joint_vector = np.zeros((batch, joints), dtype=dtype)
    jacobian = _batched(np.eye(dim, joints, dtype=dtype), batch)
    if interface.startswith("joint"):
        return {
            "joint_velocity_error": vector,
            "joint_mass_matrix": mass,
            **(
                {"stiffness_matrix": _batched(stiffness, batch)}
                if interface == "joint_damping"
                else {"joint_position_error": joint_vector, "desired_acceleration": joint_vector}
            ),
        }
    if interface == "cartesian_damping":
        return {
            "cartesian_velocity_error": vector,
            "cartesian_mass_matrix": mass,
            "stiffness_matrix": _batched(stiffness, batch),
        }

    common = {
        "desired_acceleration": vector.copy(),
        "joint_velocity": joint_vector,
        "dt": np.full(batch, 0.01, dtype=dtype),
    }
    if interface == "bimanual_impedance":
        return common | {
            "task_pose_error": vector.copy(),
            "task_velocity_error": vector,
            "task_mass_matrix": mass,
            "task_jacobian": jacobian,
        }
    if interface.endswith("_torque"):
        joint_mass = _batched(np.eye(joints, dtype=dtype), batch)
        joint_mass[:, :dim, :dim] = mass
        common |= {
            "joint_mass_matrix": joint_mass,
            "joint_position_error": joint_vector,
            "joint_bias_torque": joint_vector,
        }
    if interface == "bimanual_torque":
        identity = _batched(np.eye(4, dtype=dtype), batch)
        arm_jacobian = _batched(np.eye(6, 7, dtype=dtype), batch)
        return common | {
            "desired_absolute_pose": identity,
            "arm1_tcp_pose": identity,
            "arm2_tcp_pose": identity,
            "desired_relative_pose": identity,
            "arm1_jacobian": arm_jacobian,
            "arm2_jacobian": arm_jacobian,
            "desired_task_velocity": vector,
        }
    common |= {
        "cartesian_pose_error": vector.copy(),
        "cartesian_velocity_error": vector,
        "jacobian": jacobian,
    }
    if not interface.endswith("_torque"):
        common["cartesian_mass_matrix"] = mass
    if "unified_force" in interface:
        common |= {
            name: np.zeros_like(vector)
            for name in ("external_wrench", "desired_wrench", "feedforward_wrench")
        }
    if interface == "variable_unified_force_impedance":
        common["stiffness_matrix"] = _batched(stiffness, batch)
    elif interface.startswith("variable"):
        common["requested_stiffness_matrix"] = _batched(stiffness, batch)
    return common


@pytest.mark.parametrize(
    "runtime,interface,precision,layout,batch", _matrix_cases(), indirect=["runtime"]
)
def test_modal_damping_matrix(
    runtime: ArrayRuntime, interface: str, precision: str, layout: str, batch: int
) -> None:
    """Check ordered modal ratios through standalone, wrench, and torque APIs."""
    dtype = np.float32 if precision == "f32" else np.float64
    tolerance = 5e-4 if precision == "f32" else 1e-10
    dim, joints = (12, 14) if interface.startswith("bimanual") else (6, 6)
    # The coupled leading blocks are SPD and do not commute. Distinct remaining
    # frequencies are deliberately permuted relative to coordinate order.
    stiffness = np.diag(np.arange(dim, 0, -1, dtype=dtype) + 4)
    stiffness[:2, :2] = [[5, 2], [2, 2]]
    mass = _batched(np.eye(dim, dtype=dtype), batch)
    mass[:, :2, :2] = [[2, 0.4], [0.4, 1.5]]
    if dim == 12:
        mass[:, 0, 7] = mass[:, 7, 0] = 0.3
    ratios = _batched(np.linspace(0.2, 2, dim, dtype=dtype), batch)
    if layout == "per_batch":
        batch_offsets = np.arange(batch, dtype=dtype) % 5
        ratios *= (1 + np.divide(batch_offsets, dtype(4)))[:, None]
        if batch > 1:
            ratios[1::7] = 0.75
    config_type = ctl.BimanualTaskConfig if interface == "bimanual_torque" else ctl.ControllerConfig
    config = config_type(
        device=runtime.device,
        dtype=ctl.DType.FLOAT32 if precision == "f32" else ctl.DType.FLOAT64,
        batch_size=batch,
        joint_dim=joints,
        cartesian_frame=(
            ctl.CartesianFrame.MAIN_FRAME_ORIENTATION
            if dim == 12
            else ctl.CartesianFrame.ROBOT_BASE
        ),
        task_dim=dim,
    )
    storage = _storage(interface, config, runtime)
    parameters = runtime.tree(_parameters(interface, stiffness, ratios, layout, batch, joints))
    controller = CONTROLLERS[interface](config, parameters, storage, context=runtime.context)
    if interface == "bimanual_torque":
        velocity_name = "desired_task_velocity"
    elif interface == "bimanual_impedance":
        velocity_name = "task_velocity_error"
    elif interface.startswith("joint"):
        velocity_name = "joint_velocity_error"
    else:
        velocity_name = "cartesian_velocity_error"
    inputs = _inputs(interface, mass, stiffness, joints)
    device_inputs = {key: runtime.array(value) for key, value in inputs.items()}
    measured = np.empty((batch, dim, dim), dtype=dtype)
    for col in range(dim):
        velocity = np.zeros((batch, dim), dtype=dtype)
        velocity[:, col] = 1
        device_inputs[velocity_name] = runtime.array(velocity)
        controller.reset(context=runtime.context)
        controller.step(**device_inputs, context=runtime.context)
        runtime.synchronize()
        np.testing.assert_array_equal(runtime.numpy(controller.status), np.zeros(batch))
        if interface.endswith("_torque"):
            wrench = runtime.numpy(storage.task.output.command)
            measured[:, :, col] = wrench
            jacobian = (
                runtime.numpy(storage.kinematics.task_jacobian)
                if interface == "bimanual_torque"
                else inputs["jacobian"]
            )
            torque = (jacobian.swapaxes(-1, -2) @ wrench[..., None])[..., 0]
            np.testing.assert_allclose(
                runtime.numpy(controller.output), torque, atol=tolerance, rtol=tolerance
            )
            assert controller.output is storage.output.filter.output.command
        else:
            measured[:, :, col] = runtime.numpy(controller.output)
    for name, values in inputs.items():
        if name != velocity_name:
            np.testing.assert_array_equal(runtime.numpy(device_inputs[name]), values)
    if interface.endswith("_torque"):
        mass = runtime.numpy(storage.mass.cartesian_mass_matrix)
    _assert_matrix(measured, mass, stiffness, ratios, tolerance)


def _standalone(
    runtime: ArrayRuntime,
    interface: str,
    mass: NDArray[Any],
    stiffness: NDArray[Any],
    ratios: NDArray[Any],
) -> tuple[Any, dict[str, Any]]:
    batch, dim, _ = mass.shape
    config = ctl.ControllerConfig(
        runtime.device, ctl.DType(mass.dtype.name), batch, dim, ctl.CartesianFrame.ROBOT_BASE
    )
    parameters = runtime.tree(_parameters(interface, stiffness[0], ratios, "per_batch", batch, dim))
    controller = CONTROLLERS[interface](
        config, parameters, _storage(interface, config, runtime), context=runtime.context
    )
    inputs = _inputs(interface, mass, stiffness[0], dim)
    inputs["stiffness_matrix"] = stiffness
    return controller, {key: runtime.array(value) for key, value in inputs.items()}


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("interface", ["joint_damping", "cartesian_damping"])
def test_counterexample_and_repeated_modes(
    runtime: ArrayRuntime, interface: str, dtype: Any
) -> None:
    """Check the audited input and step through exact degeneracy on the caller stream."""
    batch, dim = 4, 6
    mass = _batched(np.eye(dim, dtype=dtype), batch)
    stiffness = mass.copy()
    stiffness[0, :2, :2] = [[5, 12], [12, 29]]
    stiffness[1:] = np.diag(np.array([2, 2, 1, 4, 5, 6], dtype=dtype))
    stiffness[1:, 0, 1] = stiffness[1:, 1, 0] = 1
    ratios = np.array(
        [[1, 10, 1, 1, 1, 1], [0.75] * dim, [0.25, 1.5, 2, 0, 0.5, 1], [0] * dim],
        dtype=dtype,
    )
    controller, inputs = _standalone(runtime, interface, mass, stiffness, ratios)
    velocity_name = (
        "joint_velocity_error" if interface.startswith("joint") else "cartesian_velocity_error"
    )
    measured = np.empty_like(stiffness)
    for col in range(dim):
        inputs[velocity_name] = runtime.array(_batched(np.eye(dim, dtype=dtype)[col], batch))
        controller.reset(context=runtime.context)
        runtime.captured_step(lambda: controller.step(**inputs, context=runtime.context))
        np.testing.assert_array_equal(runtime.numpy(controller.status), np.zeros(batch))
        measured[:, :, col] = runtime.numpy(controller.output)

    tolerance = 5e-4 if dtype == np.float32 else 1e-10
    for row in (0, 1, 3):
        # Ratios for the counterexample's repeated unit modes may use either valid
        # basis. There the Jacobi solver keeps the original coordinate columns.
        if row == 0:
            _, modes, diagonal, _ = _modal_oracle(mass[row], stiffness[row], ratios[row])
            projected = modes.T @ measured[row] @ modes
            np.testing.assert_allclose(measured[row], measured[row].T, atol=tolerance)
            np.testing.assert_allclose(projected[0, 0], diagonal[0], rtol=tolerance)
            np.testing.assert_allclose(projected[-1, -1], diagonal[-1], rtol=tolerance)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(projected[1:-1, 1:-1]),
                np.sort(diagonal[1:-1]),
                atol=tolerance,
                rtol=tolerance,
            )
            assert np.min(np.linalg.eigvalsh(measured[row])) >= -tolerance
        else:
            _assert_matrix(measured[row], mass[row], stiffness[row], ratios[row], tolerance)

    _, modes, diagonal, _ = _modal_oracle(mass[2], stiffness[2], ratios[2])
    projected = modes.T @ measured[2] @ modes
    np.testing.assert_allclose(measured[2], measured[2].T, atol=tolerance)
    np.testing.assert_allclose(projected[:2, 2:], 0, atol=tolerance)
    np.testing.assert_allclose(projected[2:, :2], 0, atol=tolerance)
    np.testing.assert_allclose(projected[2:, 2:], np.diag(diagonal[2:]), atol=tolerance)
    np.testing.assert_allclose(np.linalg.eigvalsh(projected[:2, :2]), diagonal[:2], atol=tolerance)
    assert np.min(np.linalg.eigvalsh(measured[2])) >= -tolerance


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("interface", ["joint_damping", "cartesian_damping"])
def test_zero_modes_fault_isolation_and_recovery(
    runtime: ArrayRuntime, interface: str, dtype: Any
) -> None:
    """Preserve row-local status and safe output for the joint and task zero policies."""
    batch, dim = 6, 6
    mass = _batched(np.eye(dim, dtype=dtype), batch)
    stiffness = mass.copy()
    stiffness[1, 0, 0] = 0
    stiffness[2] = 0
    stiffness[3, :2, :2] = [[1, 2], [2, 1]]
    mass[4, 0, 0] = 0
    mass[5, 0, 0] = np.nan
    ratios = np.ones((batch, dim), dtype=dtype)
    ratios[1:3, 0] = np.finfo(dtype).max
    controller, inputs = _standalone(runtime, interface, mass, stiffness, ratios)
    joint = interface.startswith("joint")
    velocity_name = "joint_velocity_error" if joint else "cartesian_velocity_error"
    mass_name = "joint_mass_matrix" if joint else "cartesian_mass_matrix"
    velocity = np.ones((batch, dim), dtype=dtype)
    inputs[velocity_name] = runtime.array(velocity)
    controller.step(**inputs, context=runtime.context)
    runtime.synchronize()
    result = runtime.numpy(controller.output)
    status = runtime.numpy(controller.status)
    np.testing.assert_array_equal(result[0], np.full(dim, 2))
    assert status[0] == 0
    for row in ((1, 2, 3, 4, 5) if joint else (3, 4, 5)):
        assert status[row] & ctl.STATUS_SAFE_MODE
        assert status[row] & (ctl.STATUS_INVALID_INPUT | ctl.STATUS_NON_FINITE_INPUT)
        np.testing.assert_array_equal(result[row], np.zeros(dim))
    if not joint:
        np.testing.assert_array_equal(status[1:3], np.zeros(2))
        np.testing.assert_array_equal(result[1], [0, 2, 2, 2, 2, 2])
        np.testing.assert_array_equal(result[2], np.zeros(dim))

    # Repair the invalid rows without replacing storage or parameter views. Move
    # large-ratio rows to a zero velocity so their recovery needs no large output.
    mass[:, :, :] = np.eye(dim, dtype=dtype)
    stiffness[3:] = mass[3:]
    if joint:
        # CPU joint damping also needs a representable dense matrix at zero
        # velocity. Use lower frequencies with the existing large ratios.
        stiffness[1:3] = mass[1:3] * dtype(1 / 16)
    velocity[1:3] = 0
    inputs[mass_name] = runtime.array(mass)
    inputs["stiffness_matrix"] = runtime.array(stiffness)
    inputs[velocity_name] = runtime.array(velocity)
    controller.step(**inputs, context=runtime.context)
    runtime.synchronize()
    np.testing.assert_array_equal(runtime.numpy(controller.status), np.zeros(batch))
    np.testing.assert_array_equal(runtime.numpy(controller.output)[3:], np.full((3, dim), 2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("runtime", [ctl.Device.CUDA], indirect=True, ids=["cuda"])
@pytest.mark.skipif(ctl.Device.CUDA not in DEVICES, reason="CUDA wheel tests are disabled")
def test_finite_cuda_joint_torque_with_unrepresentable_matrix(
    runtime: ArrayRuntime, dtype: Any
) -> None:
    """Exercise direct application through tensor stiffness and parameter stiffness."""
    dim = 6
    mass = _batched(np.eye(dim, dtype=dtype), 2)
    stiffness = mass.copy()
    ratio = dtype(np.ldexp(1.0, np.finfo(dtype).maxexp - 1))
    ratios = np.full((2, dim), ratio, dtype=dtype)
    velocity = np.zeros((2, dim), dtype=dtype)
    velocity[:, 0] = [0.25, 1]
    for interface in ("joint_damping", "joint_impedance"):
        config = ctl.ControllerConfig(runtime.device, ctl.DType(mass.dtype.name), 2, dim)
        parameters = runtime.tree(_parameters(interface, stiffness[0], ratios, "per_batch", 2, dim))
        controller = CONTROLLERS[interface](
            config, parameters, _storage(interface, config, runtime), context=runtime.context
        )
        inputs = _inputs(interface, mass, stiffness[0], dim)
        inputs["joint_velocity_error"] = velocity
        controller.step(
            **{key: runtime.array(value) for key, value in inputs.items()}, context=runtime.context
        )
        runtime.synchronize()
        result = runtime.numpy(controller.output)
        status = runtime.numpy(controller.status)
        assert status[0] == 0
        assert result[0, 0] == ratio / 2
        np.testing.assert_array_equal(result[0, 1:], 0)
        assert status[1] & ctl.STATUS_INVALID_INPUT
        assert status[1] & ctl.STATUS_SAFE_MODE
        np.testing.assert_array_equal(result[1], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("interface", ["joint_damping", "cartesian_damping"])
def test_damping_range_and_unrepresentable_output(
    runtime: ArrayRuntime, interface: str, dtype: Any
) -> None:
    """Keep finite final values across intermediate exponent limits."""
    batch, dim = 3, 6
    identity = np.eye(dim, dtype=dtype)
    near_max = dtype(np.ldexp(1.0, np.finfo(dtype).maxexp - 1))
    mass_exp, stiffness_exp, damping_exp = (
        (80, 30, -70) if dtype == np.float32 else (800, 672, -285)
    )
    mass = np.stack([identity / 16, np.ldexp(identity, mass_exp), identity])
    stiffness = np.stack([identity / 4, np.ldexp(identity, stiffness_exp), identity])
    ratios = np.full((batch, dim), near_max, dtype=dtype)
    ratios[1] = np.finfo(dtype).tiny
    controller, inputs = _standalone(runtime, interface, mass, stiffness, ratios)
    velocity_name = (
        "joint_velocity_error" if interface.startswith("joint") else "cartesian_velocity_error"
    )
    inputs[velocity_name] = runtime.array(np.ones((batch, dim), dtype=dtype))
    controller.step(**inputs, context=runtime.context)
    runtime.synchronize()
    measured = runtime.numpy(controller.output)
    status = runtime.numpy(controller.status)
    np.testing.assert_array_equal(status[:2], np.zeros(2))
    np.testing.assert_allclose(measured[0] / (near_max / 4), np.ones(dim), rtol=5e-6)
    np.testing.assert_allclose(
        measured[1] / np.ldexp(dtype(1), damping_exp), np.ones(dim), rtol=5e-6
    )
    assert status[2] & ctl.STATUS_SAFE_MODE
    assert status[2] & ctl.STATUS_INVALID_INPUT
    np.testing.assert_array_equal(measured[2], np.zeros(dim))


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
def test_bimanual_zero_frequency(runtime: ArrayRuntime, dtype: Any) -> None:
    """An admitted zero mode has no damping even with a large finite ratio."""
    interface, batch, dim, joints = "bimanual_impedance", 1, 12, 14
    config = ctl.ControllerConfig(
        runtime.device,
        ctl.DType(np.dtype(dtype).name),
        batch,
        joints,
        ctl.CartesianFrame.MAIN_FRAME_ORIENTATION,
        task_dim=dim,
    )
    mass = _batched(np.eye(dim, dtype=dtype), batch)
    stiffness = np.eye(dim, dtype=dtype)
    stiffness[5, 5] = 0
    ratios = np.ones((batch, dim), dtype=dtype)
    ratios[0, 0] = np.finfo(dtype).max
    params = runtime.tree(_parameters(interface, stiffness, ratios, "shared", batch, joints))
    controller = CONTROLLERS[interface](
        config, params, _storage(interface, config, runtime), context=runtime.context
    )
    inputs = _inputs(interface, mass, stiffness, joints)
    inputs["task_velocity_error"].fill(1)
    controller.step(
        **{key: runtime.array(value) for key, value in inputs.items()}, context=runtime.context
    )
    runtime.synchronize()
    np.testing.assert_array_equal(runtime.numpy(controller.status), np.zeros(batch))
    expected = np.full((batch, dim), 2)
    expected[0, 5] = 0
    np.testing.assert_array_equal(runtime.numpy(controller.output), expected)
