# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Downstream tests: public storage discovery, numerical primitives and custom composition."""

# Standard Library
import dataclasses
import inspect
from typing import get_type_hints

# Third Party
import numpy as np
import pytest

# NVIDIA
import nvidia.srl.controllers as ctl

NEW_BLOCKS = (
    "ProportionalBlock",
    "IntegratorBlock",
    "DifferentiatorBlock",
    "JointStiffness",
    "JointDamping",
    "JointDampingDoubleDiagonalization",
    "CartesianStiffness",
    "VariableCartesianStiffness",
    "CartesianDamping",
    "CartesianDampingDoubleDiagonalization",
    "CartesianDampingFactorizationDesign",
    "CartesianVirtualMass",
    "ShapingFunction",
    "CommandObserver",
    "FlowFunnel",
    "InverseAPF",
    "InertialCoupling",
    "EnergyTank",
    "VariableCartesianUnifiedForceImpedanceController",
)


def storage_for(name, config, array=np.zeros):
    """Allocate a typed storage tree exclusively from public requirement descriptors."""
    tree = {}
    requirements = getattr(ctl, name).requirements(config)
    for item in (*requirements.outputs, *requirements.state, *requirements.scratch):
        node = tree
        parts = item.name.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = array(item.shape, dtype=item.dtype)

    def build(cls, values):
        types = get_type_hints(cls)
        kwargs = {}
        for field in dataclasses.fields(cls):
            if dataclasses.is_dataclass(types[field.name]):
                kwargs[field.name] = build(types[field.name], values.get(field.name, {}))
            elif field.name in values:
                kwargs[field.name] = values[field.name]
        return cls(**kwargs)

    return build(getattr(ctl, name + "Storage"), tree)


def config_for(name, batch, dtype, mode=ctl.ComponentMode.DENSE):
    kind = ctl.DType.FLOAT64 if dtype == np.float64 else ctl.DType.FLOAT32
    if name in (
        "ProportionalBlock",
        "IntegratorBlock",
        "DifferentiatorBlock",
        "ShapingFunction",
        "CommandObserver",
        "EnergyTank",
    ):
        return ctl.SignalBlockConfig(ctl.Device.CPU, kind, batch, 1 if name == "EnergyTank" else 17)
    config = dict(
        device=ctl.Device.CPU,
        dtype=kind,
        batch_size=batch,
        joint_dim=7,
        cartesian_frame=ctl.CartesianFrame.ROBOT_BASE,
    )
    return (
        ctl.JointBlockConfig(**config, mode=mode)
        if name in ("JointStiffness", "JointDamping")
        else ctl.ControllerConfig(**config)
    )


def parameters_for(name, config, dtype, per_batch=False):
    n = getattr(config, "signal_dim", 6)
    joint = getattr(config, "joint_dim", 7)
    values = {
        "gain": np.full(n, 2.0),
        "initial_output": np.zeros(n),
        "lower_limit": np.full(n, -10.0),
        "upper_limit": np.full(n, 10.0),
        "stiffness": np.eye(joint) * 2,
        "damping": np.eye(joint) * 2,
        "stiffness_matrix": np.eye(6) * 2,
        "initial_stiffness_matrix": np.eye(6) * 2,
        "damping_matrix": np.eye(6) * 2,
        "virtual_mass_matrix": np.eye(6) * 2,
        "damping_factors": np.ones(joint if name.startswith("Joint") else 6),
        "maximum_stiffness": np.full(6, 10),
        "minimum_stiffness": np.zeros(6),
        "maximum_stiffness_rate": np.full(6, 10),
        "maximum_distance": np.full(n, 10),
        "shaping_distance": np.full(n, 5),
        "proportional_gain": np.ones(6),
        "differentiator_gain": np.zeros(6),
        "integral_gain": np.zeros(6),
        "funnel_radius": 1,
        "max_distance": 2,
        "funnel_velocity": 1,
        "funnel_start_point": [0, 0, 0],
        "funnel_end_point": [1, 0, 0],
        "alpha": 1,
        "gamma": 1,
        "d_min": 1,
        "d_max": 2,
        "deadzone": 0.01,
        "upper_energy_limit": 10,
        "lower_energy_limit": 1,
        "initial_energy": 5,
        "empty_threshold": 1,
        "power_noise": 0,
    }
    if getattr(config, "mode", None) == ctl.ComponentMode.DIAGONAL:
        values["stiffness"] = values["damping"] = np.full(joint, 2)
    parameter_type = getattr(ctl, name + "Parameters")
    parameters = {}
    for field in dataclasses.fields(parameter_type):
        value = np.asarray(values[field.name], dtype=dtype)
        if per_batch:
            value = np.broadcast_to(value, (config.batch_size, *value.shape)).copy()
        parameters[field.name] = (ctl.per_batch if per_batch else ctl.shared)(value)
    return parameter_type(**parameters)


def inputs_for(name, config, dtype):
    batch, joints, n = (
        config.batch_size,
        getattr(config, "joint_dim", 7),
        getattr(config, "signal_dim", 6),
    )
    names = inspect.signature(getattr(ctl, name).step).parameters
    result = {}
    for field in names:
        if field in ("self", "context"):
            continue
        if field == "dt":
            value = np.full(batch, 0.01)
        elif field in ("power_signal", "additional_power"):
            value = np.zeros(batch)
        elif field in ("current_pose", "goal_pose", "cartesian_pose"):
            value = np.tile(np.eye(4), (batch, 1, 1))
        elif field in ("joint_mass_matrix", "cartesian_mass_matrix", "stiffness_matrix"):
            size = joints if field == "joint_mass_matrix" or name.startswith("Joint") else 6
            value = np.tile(np.eye(size), (batch, 1, 1))
        elif field == "jacobian":
            value = np.tile(np.eye(6, joints), (batch, 1, 1))
        elif field.startswith("joint_"):
            value = np.zeros((batch, joints))
        else:
            value = np.zeros((batch, n if field in ("input_signal", "error", "command") else 6))
        result[field] = value.astype(dtype)
    return result


@pytest.mark.parametrize("name", NEW_BLOCKS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("per_batch", [False, True])
def test_every_new_block_uses_public_metadata_and_lifecycle(runtime, name, dtype, per_batch):
    config = dataclasses.replace(config_for(name, 2, dtype), device=runtime.device)
    storage = storage_for(name, config, runtime.zeros)
    parameters = runtime.tree(parameters_for(name, config, dtype, per_batch))
    block = getattr(ctl, name)(config, parameters, storage, context=runtime.context)
    block.reset(context=runtime.context)
    inputs = {key: runtime.array(value) for key, value in inputs_for(name, config, dtype).items()}
    runtime.captured_step(lambda: block.step(**inputs, context=runtime.context))
    assert np.isfinite(runtime.numpy(block.output)).all()
    assert not np.any(runtime.numpy(block.status) & ctl.STATUS_SAFE_MODE), name
    block.reset(runtime.array(np.array([True, False])), context=runtime.context)
    runtime.captured_step(lambda: block.step(**inputs, context=runtime.context))
    assert not np.any(runtime.numpy(block.status) & ctl.STATUS_SAFE_MODE), name


@pytest.mark.parametrize("mode", [ctl.ComponentMode.DENSE, ctl.ComponentMode.DIAGONAL])
def test_joint_feedback_matches_independent_matrix_equation(mode):
    config = config_for("JointStiffness", 2, np.float64, mode)
    block = ctl.JointStiffness(
        config,
        parameters_for("JointStiffness", config, np.float64),
        storage_for("JointStiffness", config),
    )
    block.reset()
    error = np.arange(14, dtype=np.float64).reshape(2, 7)
    block.step(error)
    np.testing.assert_allclose(block.output, 2 * error)


def test_pid_primitives_keep_independent_history_and_support_custom_nonlinearity():
    config = config_for("ProportionalBlock", 2, np.float64)
    blocks = [
        getattr(ctl, name)(
            config, parameters_for(name, config, np.float64), storage_for(name, config)
        )
        for name in ("ProportionalBlock", "IntegratorBlock", "DifferentiatorBlock")
    ]
    for block in blocks:
        block.reset()
    first, second = np.ones((2, 17)), np.full((2, 17), 3.0)
    dt = np.array(0.1)
    blocks[0].step(first)
    blocks[1].step(first, dt)
    blocks[2].step(first, dt)
    np.testing.assert_allclose(blocks[2].output, 0)
    previous_integral = blocks[1].output.copy()
    blocks[0].step(second)
    blocks[1].step(second, dt)
    blocks[2].step(second, dt)
    np.testing.assert_allclose(blocks[0].output, 6)
    np.testing.assert_allclose(blocks[1].output, previous_integral + 0.2)
    np.testing.assert_allclose(blocks[2].output, 20)
    custom_command = np.tanh(blocks[0].output + blocks[1].output + blocks[2].output)
    assert np.isfinite(custom_command).all()


def test_storage_aliases_and_invalid_parameters_are_rejected():
    config = config_for("IntegratorBlock", 1, np.float64)
    storage = storage_for("IntegratorBlock", config)
    parameters = parameters_for("IntegratorBlock", config, np.float64)
    overlapping = dataclasses.replace(
        storage, state=dataclasses.replace(storage.state, integrated_signal=storage.output.command)
    )
    with pytest.raises(ValueError, match="overlap"):
        ctl.IntegratorBlock(config, parameters, overlapping)
    block = ctl.IntegratorBlock(config, parameters, storage)
    block.reset()
    with pytest.raises(ValueError, match="overlap"):
        block.step(storage.output.command, np.array(0.1))
    with pytest.raises(ValueError):
        block.apply_parameters(dataclasses.replace(parameters, lower_limit=ctl.shared(np.ones(1))))
    with pytest.raises(ValueError, match="not prepared"):
        block.step(np.ones((1, 17)), np.array(0.1))


def test_signal_dimensions_are_independent_of_joint_solver_limits():
    config = ctl.SignalBlockConfig(ctl.Device.CPU, ctl.DType.FLOAT64, 1, 97)
    block = ctl.ProportionalBlock(
        config,
        ctl.ProportionalBlockParameters(ctl.shared(np.ones(97))),
        storage_for("ProportionalBlock", config),
    )
    block.reset()
    block.step(np.full((1, 97), 3.0))
    np.testing.assert_array_equal(block.output, 3.0)


def test_signal_requirements_reject_overflow_before_emitting_descriptors():
    config = ctl.SignalBlockConfig(ctl.Device.CPU, ctl.DType.FLOAT64, 1, 2**63)
    with pytest.raises(ValueError, match="overflow"):
        ctl.DifferentiatorBlock.requirements(config)


def _factorization_case(
    name: str, dtype: type[np.floating]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return independent exact-root fixtures, including a negative quadratic-form direction."""
    mass = np.eye(6, dtype=dtype)
    mass[1, 1] = 100
    stiffness = np.eye(6, dtype=dtype)
    factors = np.ones(6, dtype=dtype)
    expected = np.diag([2, 20, 2, 2, 2, 2]).astype(dtype)
    if name in ("indefinite", "noncommuting"):
        stiffness[:2, :2] = [[5, 12], [12, 29]] if name == "indefinite" else [[2, 6], [6, 26]]
        off = 22 if name == "indefinite" else 11
        expected[:2, :2] = [[2, off], [off, 100]]
    elif name == "diagonal":
        roots_m = np.arange(1, 7, dtype=dtype)
        roots_k = roots_m[::-1]
        mass = np.diag(roots_m**2)
        stiffness = np.diag(roots_k**2)
        factors = roots_m / 4
        expected = np.diag(2 * roots_m * roots_k * factors)
    elif name == "dense_commuting":
        # Roots [[2,1],[1,2]] and [[3,1],[1,3]] commute; D=2*sqrt(M)*sqrt(K).
        mass[:2, :2] = [[5, 4], [4, 5]]
        stiffness[:2, :2] = [[10, 6], [6, 10]]
        expected[:2, :2] = [[14, 10], [10, 14]]
    elif name == "zero_factors":
        factors.fill(0)
        expected.fill(0)
    elif name == "zero_stiffness":
        stiffness.fill(0)
        expected.fill(0)
    elif name == "rank_deficient":
        stiffness[0, 0] = 0
        expected[0, 0] = 0
    else:
        raise AssertionError(f"Unknown factorization fixture: {name}")
    return mass, stiffness, factors, expected


def _psd_relative_tolerance(dtype: type[np.floating]) -> float:
    """Documented dtype-relative admission tolerance, with no absolute floor."""
    epsilon = float(np.finfo(dtype).eps)
    return 54 * epsilon / (1 - 6 * epsilon)


def _spectrum_with_error(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute an independent spectrum and bound residual, orthogonality and arithmetic error."""
    symmetric = (matrix.astype(np.float64) + matrix.astype(np.float64).T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    scale = float(np.linalg.norm(symmetric, ord=2))
    residual = float(np.linalg.norm(symmetric @ vectors - vectors * values, ord=2))
    orthogonality = float(np.linalg.norm(vectors.T @ vectors - np.eye(6), ord=2))
    error = float(residual + scale * orthogonality + 8 * np.finfo(np.float64).eps * scale)
    return values, vectors, error


def _rounded_boundary_case(
    dtype: type[np.floating], multiple: float, scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Classify the rounded K using an analytic 2x2 root, independent of library Jacobi."""
    eta = _psd_relative_tolerance(dtype)
    # Extended precision preserves the tiny float64 displacement before rounding the input K.
    delta = np.longdouble(102) * multiple * eta / (1 - np.longdouble(multiple) * eta)
    b = np.sqrt((2 + delta) * (100 + delta)) / 11
    stiffness = np.eye(6, dtype=dtype)
    stiffness[:2, :2] = np.array([[1 + b * b, 6 * b], [6 * b, 25 + b * b]], dtype=dtype)
    a, off, c = (np.longdouble(stiffness[i, j]) for i, j in ((0, 0), (0, 1), (1, 1)))
    root_det = np.sqrt(a * c - off * off)
    divisor = np.sqrt(a + c + 2 * root_det)
    expected = np.eye(6, dtype=np.float64) * (2 * scale)
    expected[:2, :2] = (
        np.array(
            [[2 * (a + root_det), 11 * off], [11 * off, 20 * (c + root_det)]],
            dtype=np.float64,
        )
        / float(divisor)
        * scale
    )
    eigenvalues, _, oracle_error = _spectrum_with_error(expected)
    # Account separately for extended-precision root arithmetic and conversion to float64.
    radius = float(np.max(np.abs(eigenvalues)))
    oracle_error += float(
        (16 * np.finfo(np.longdouble).eps + 4 * np.finfo(np.float64).eps) * radius
    )
    margin = float(eigenvalues[0]) + eta * radius
    assert abs(margin) > oracle_error, "Rounded fixture is too close to the PSD boundary"
    assert (margin > 0) == (multiple < 1), "Rounding changed the intended fixture classification"
    mass = np.diag([1, 100, 1, 1, 1, 1]).astype(dtype)
    return mass, stiffness, expected, margin > 0


def _factorization_block(runtime, dtype, factors, per_batch, policy=ctl.SafeOutputPolicy.ZERO):
    config = dataclasses.replace(
        config_for("CartesianDampingFactorizationDesign", 2, dtype),
        device=runtime.device,
        safe_output_policy=policy,
        max_hold_steps=2,
    )
    storage = storage_for("CartesianDampingFactorizationDesign", config, runtime.zeros)
    # Distinct per-row factors exercise batching without changing matrix admission.
    values = np.stack([factors, factors / 2]) if per_batch else factors
    parameters = runtime.tree(
        ctl.CartesianDampingFactorizationDesignParameters(
            (ctl.per_batch if per_batch else ctl.shared)(values)
        )
    )
    block = ctl.CartesianDampingFactorizationDesign(
        config, parameters, storage, context=runtime.context
    )
    block.reset(context=runtime.context)
    return block, parameters


def _factorization_step(runtime, block, mass, stiffness, error):
    inputs = [runtime.array(np.ascontiguousarray(value)) for value in (error, mass, stiffness)]

    def step():
        assert block.step(*inputs, context=runtime.context) is None

    runtime.captured_step(step)
    return runtime.numpy(block.output).copy(), runtime.numpy(block.status).copy()


def _assert_numerical_dissipativity(matrix: np.ndarray, dtype: type[np.floating]) -> None:
    """Check matrix admission and stationary-reference power without a pole-stability oracle."""
    eigenvalues, directions, oracle_error = _spectrum_with_error(matrix)
    bound = _psd_relative_tolerance(dtype) * float(np.max(np.abs(eigenvalues)))
    assert eigenvalues[0] >= -bound - oracle_error
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=oracle_error)
    for velocity in directions.T:
        # w = D e, with e = -v at a stationary reference.
        power = float(velocity @ (matrix @ -velocity))
        assert power <= bound * float(velocity @ velocity) + oracle_error


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("per_batch", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize("zero_velocity", [False, True], ids=["moving", "stationary"])
def test_factorization_rejects_indefinite_matrix_at_any_velocity(
    runtime, dtype, per_batch, zero_velocity
):
    mass, stiffness, factors, indefinite = _factorization_case("indefinite", dtype)
    witness = np.array([1, -0.2, 0, 0, 0, 0])
    assert witness @ indefinite.astype(np.float64) @ witness == pytest.approx(-2.8)
    assert np.linalg.eigvalsh(mass.astype(np.float64)).min() > 0
    assert np.linalg.eigvalsh(stiffness.astype(np.float64)).min() > 0
    assert not np.allclose(mass @ stiffness, stiffness @ mass)
    block, _ = _factorization_block(runtime, dtype, factors, per_batch)
    masses = np.stack([mass, mass])
    stiffnesses = np.stack([stiffness, np.eye(6, dtype=dtype)])
    error = np.zeros((2, 6), dtype=dtype) if zero_velocity else np.ones((2, 6), dtype=dtype)
    output, status = _factorization_step(runtime, block, masses, stiffnesses, error)
    fault = np.uint64(ctl.STATUS_INVALID_INPUT | ctl.STATUS_SAFE_MODE | ctl.STATUS_NO_VALID_OUTPUT)
    np.testing.assert_array_equal(status, [fault, np.uint64(0)])
    np.testing.assert_array_equal(output[0], 0)
    np.testing.assert_allclose(
        output[1], np.array([2, 20, 2, 2, 2, 2]) * error[1] / (2 if per_batch else 1)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("per_batch", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize(
    "case",
    [
        "noncommuting",
        "diagonal",
        "dense_commuting",
        "zero_factors",
        "zero_stiffness",
        "rank_deficient",
    ],
)
def test_factorization_accepted_matrix_and_stationary_power(runtime, dtype, per_batch, case):
    mass, stiffness, factors, expected = _factorization_case(case, dtype)
    block, _ = _factorization_block(runtime, dtype, factors, per_batch)
    matrices = np.empty((2, 6, 6), dtype=np.float64)
    masses, stiffnesses = np.stack([mass, mass]), np.stack([stiffness, stiffness])
    for col in range(6):
        error = np.zeros((2, 6), dtype=dtype)
        error[:, col] = 1
        output, status = _factorization_step(runtime, block, masses, stiffnesses, error)
        np.testing.assert_array_equal(status, 0)
        matrices[:, :, col] = output
    for row, reconstructed in enumerate(matrices):
        reference = expected / (2 if row == 1 and per_batch else 1)
        np.testing.assert_allclose(
            reconstructed,
            reference,
            rtol=128 * np.finfo(dtype).eps,
            atol=128 * np.finfo(dtype).eps * float(np.max(np.abs(reference))),
        )
        _assert_numerical_dissipativity(reconstructed, dtype)
    # Observe the public wrench at the most sensitive direction, not only the reconstructed D.
    _, vectors, _ = _spectrum_with_error(matrices[0])
    velocity = vectors[:, 0].astype(dtype)
    error = np.stack([-velocity, -velocity])
    output, status = _factorization_step(runtime, block, masses, stiffnesses, error)
    np.testing.assert_array_equal(status, 0)
    for row in range(2):
        bound = _psd_relative_tolerance(dtype) * np.linalg.norm(matrices[row], ord=2)
        evaluation_error = 16 * np.finfo(dtype).eps * np.linalg.norm(matrices[row], ord=2)
        assert float(velocity.astype(np.float64) @ output[row]) <= bound + evaluation_error


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("per_batch", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize("multiple", [0.25, 2.0], ids=["within_tolerance", "outside_tolerance"])
@pytest.mark.parametrize("scale", [2.0**-8, 1.0, 2.0**8], ids=["small", "unit", "large"])
def test_factorization_rounded_relative_psd_boundary(runtime, dtype, per_batch, multiple, scale):
    mass, stiffness, expected, accepted = _rounded_boundary_case(dtype, multiple, scale)
    factors = np.full(6, scale, dtype=dtype)
    block, _ = _factorization_block(runtime, dtype, factors, per_batch)
    reconstructed = np.empty((2, 6, 6), dtype=np.float64)
    for col in range(6):
        error = np.zeros((2, 6), dtype=dtype)
        error[:, col] = 1
        output, status = _factorization_step(
            runtime, block, np.stack([mass, mass]), np.stack([stiffness, stiffness]), error
        )
        if accepted:
            np.testing.assert_array_equal(status, 0)
            reconstructed[:, :, col] = output
        else:
            fault = np.uint64(
                ctl.STATUS_INVALID_INPUT | ctl.STATUS_SAFE_MODE | ctl.STATUS_NO_VALID_OUTPUT
            )
            np.testing.assert_array_equal(status, fault)
            np.testing.assert_array_equal(output, 0)
    if accepted:
        for row, matrix in enumerate(reconstructed):
            reference = expected / (2 if row == 1 and per_batch else 1)
            np.testing.assert_allclose(
                matrix,
                reference,
                rtol=128 * np.finfo(dtype).eps,
                atol=128 * np.finfo(dtype).eps * float(np.max(np.abs(reference))),
            )
            _assert_numerical_dissipativity(matrix, dtype)
            # Tolerance acceptance preserves the small negative direction; it does not clip it.
            values, _, error = _spectrum_with_error(matrix)
            assert values[0] < -error


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("per_batch", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize(
    "policy", [ctl.SafeOutputPolicy.ZERO, ctl.SafeOutputPolicy.HOLD_LAST_VALID]
)
def test_factorization_history_budget_recovery_and_selective_reset(
    runtime, dtype, per_batch, policy
):
    mass, good, factors, _ = _factorization_case("noncommuting", dtype)
    _, bad, _, _ = _factorization_case("indefinite", dtype)
    block, parameters = _factorization_block(runtime, dtype, factors, per_batch, policy)
    masses = np.stack([mass, mass])
    mixed = np.stack([bad, good])
    error = np.ones((2, 6), dtype=dtype)
    rejected = np.uint64(ctl.STATUS_INVALID_INPUT | ctl.STATUS_SAFE_MODE)
    output, status = _factorization_step(runtime, block, masses, mixed, error)
    assert status[0] == rejected | np.uint64(ctl.STATUS_NO_VALID_OUTPUT)
    assert status[1] == 0
    np.testing.assert_array_equal(output[0], 0)
    baseline, status = _factorization_step(runtime, block, masses, np.stack([good, good]), error)
    np.testing.assert_array_equal(status, 0)
    safety = block.storage.output.safety
    for failure in range(1, 4):
        held = policy == ctl.SafeOutputPolicy.HOLD_LAST_VALID and failure <= 2
        extra = (
            (ctl.STATUS_OUTPUT_HELD if held else ctl.STATUS_HOLD_EXPIRED)
            if policy == ctl.SafeOutputPolicy.HOLD_LAST_VALID
            else 0
        )
        output, status = _factorization_step(runtime, block, masses, mixed, -error)
        np.testing.assert_array_equal(status, [rejected | np.uint64(extra), np.uint64(0)])
        np.testing.assert_array_equal(output[0], baseline[0] if held else np.zeros(6))
        np.testing.assert_allclose(output[1], -baseline[1])
        np.testing.assert_array_equal(runtime.numpy(safety.last_valid_output)[0], baseline[0])
        np.testing.assert_array_equal(runtime.numpy(safety.hold_count), [failure, 0])
        np.testing.assert_array_equal(runtime.numpy(safety.valid_mask), True)
        # Reapplication must retain history and must not replenish the exhausted hold budget.
        block.apply_parameters(parameters, context=runtime.context)
    recovered, status = _factorization_step(
        runtime, block, masses, np.stack([good, good]), 2 * error
    )
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_allclose(recovered, 2 * baseline)
    np.testing.assert_array_equal(runtime.numpy(safety.hold_count), 0)
    # Recovery replenishes the budget; the next rejection can hold the NEW command.
    output, status = _factorization_step(runtime, block, masses, mixed, error)
    np.testing.assert_array_equal(
        output[0], recovered[0] if policy == ctl.SafeOutputPolicy.HOLD_LAST_VALID else np.zeros(6)
    )
    assert status[0] == rejected | np.uint64(
        ctl.STATUS_OUTPUT_HELD if policy == ctl.SafeOutputPolicy.HOLD_LAST_VALID else 0
    )
    block.reset(runtime.array(np.array([True, False])), context=runtime.context)
    output, status = _factorization_step(runtime, block, masses, mixed, error)
    np.testing.assert_array_equal(
        status, [rejected | np.uint64(ctl.STATUS_NO_VALID_OUTPUT), np.uint64(0)]
    )
    np.testing.assert_array_equal(output[0], 0)
    np.testing.assert_allclose(output[1], baseline[1])
    np.testing.assert_array_equal(runtime.numpy(safety.valid_mask), [False, True])


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("per_batch", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize("bad_factor", [-1.0, np.nan, np.inf], ids=["negative", "nan", "infinite"])
def test_factorization_preserves_parameter_faults(runtime, dtype, per_batch, bad_factor):
    mass, stiffness, factors, _ = _factorization_case("noncommuting", dtype)
    factors[0] = bad_factor
    block, _ = _factorization_block(runtime, dtype, factors, per_batch)
    output, status = _factorization_step(
        runtime,
        block,
        np.stack([mass, mass]),
        np.stack([stiffness, stiffness]),
        np.ones((2, 6), dtype=dtype),
    )
    fault = np.uint64(
        ctl.STATUS_INVALID_PARAMETER | ctl.STATUS_SAFE_MODE | ctl.STATUS_NO_VALID_OUTPUT
    )
    np.testing.assert_array_equal(status, fault)
    np.testing.assert_array_equal(output, 0)
    np.testing.assert_array_equal(
        runtime.numpy(block.storage.output.parameter_status), ctl.STATUS_INVALID_PARAMETER
    )

    # A valid replacement clears the parameter fault and allows normal matrix admission again.
    factors.fill(1)
    values = np.stack([factors, factors / 2]) if per_batch else factors
    parameters = runtime.tree(
        ctl.CartesianDampingFactorizationDesignParameters(
            (ctl.per_batch if per_batch else ctl.shared)(values)
        )
    )
    block.apply_parameters(parameters, context=runtime.context)
    _, status = _factorization_step(
        runtime,
        block,
        np.stack([mass, mass]),
        np.stack([stiffness, stiffness]),
        np.ones((2, 6), dtype=dtype),
    )
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_array_equal(runtime.numpy(block.storage.output.parameter_status), 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("field", ["velocity", "mass", "stiffness"])
def test_factorization_preserves_nonfinite_input_faults(runtime, dtype, field):
    mass, stiffness, factors, _ = _factorization_case("noncommuting", dtype)
    block, _ = _factorization_block(runtime, dtype, factors, False)
    error, masses, stiffnesses = (
        np.ones((2, 6), dtype=dtype),
        np.stack([mass, mass]),
        np.stack([stiffness, stiffness]),
    )
    values = {"velocity": error, "mass": masses, "stiffness": stiffnesses}
    values[field].reshape(2, -1)[0, -1] = np.nan
    output, status = _factorization_step(runtime, block, masses, stiffnesses, error)
    assert status[0] & np.uint64(ctl.STATUS_NON_FINITE_INPUT | ctl.STATUS_SAFE_MODE) == np.uint64(
        ctl.STATUS_NON_FINITE_INPUT | ctl.STATUS_SAFE_MODE
    )
    assert status[1] == 0
    np.testing.assert_array_equal(output[0], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_factorization_structural_failure_raises(runtime, dtype):
    mass, stiffness, factors, _ = _factorization_case("noncommuting", dtype)
    block, _ = _factorization_block(runtime, dtype, factors, False)
    error = runtime.array(np.ones((2, 5), dtype=dtype))
    masses = runtime.array(np.stack([mass, mass]))
    stiffnesses = runtime.array(np.stack([stiffness, stiffness]))
    with pytest.raises(ValueError):
        block.step(error, masses, stiffnesses, context=runtime.context)
