# Public controller composition

All controller computations in the library are available to downstream users. C++ provides
36 typed lifecycle components in `controllers.hpp`, canonical host/device equations in
`equations.hpp`, and status/safety utilities in `composition.hpp`. Python exposes the same
components from `nvidia.srl.controllers` and checked equations from its `equations` module.
The [inventory](public_api_inventory.json) records every component and checked equation.

Users own their controller topology, state machines, feedback paths, and additional algorithms.
There is no registry of permitted controller combinations. Applications can supply custom C++
functions, CUDA kernels, or Python array operations between library blocks. Existing solver
and dimension limits still apply to individual blocks; publishing a block does not generalize
its mathematical assumptions or turn the package into an implementation of every control law.

## Lifecycle and ownership

For C++, construct a component, query `requirements(config, &description)`, allocate typed
`Parameters` and `Storage`, then call `prepare`, `reset`, and `step`. `apply_parameters` updates
parameters without allocating controller buffers. Check every returned `Result`.

Python construction performs preparation. Each new block has public `<Name>Parameters`,
`<Name>State`, `<Name>Scratch`, and `<Name>Storage` dataclasses. Its `requirements(config)`
returns immutable typed descriptors with names, shapes, dtypes, units and frames. The new block
descriptor names are storage field paths, for example `state.previous_signal` or
`output.safety.last_valid_output`. The executable Python example allocates these trees solely
from this metadata.

All arrays are caller-owned and contiguous row-major storage. New blocks reject overlapping
mutable storage, parameter/storage aliases and input/storage aliases before launching work.
Parameters explicitly use `shared(array)` or `per_batch(array)`. Constructors retain Python
parameter/storage owners; asynchronous callers must additionally retain each input and any
replaced parameters until its stream work completes. Never mutate an allocation in use.

Generic signal blocks use `SignalBlockConfig(device, dtype, batch_size, signal_dim)` and do not
inherit the robot joint/task limits. EnergyTank has one scalar state per row and uses
`signal_dim=1`. JointStiffness and JointDamping use `JointBlockConfig` with explicit `DENSE` or
`DIAGONAL` modes. Other blocks retain their existing configuration and dimension constraints:
joint solvers that use dense factorization are limited to 32 joints; ControllerConfig itself
accepts up to 64, fixed Cartesian blocks have six axes, and the bimanual specialization uses
14 joints and 12 task axes. These constraints are checked during storage queries/preparation.

`component_requirements()` on complete torque pipelines describes each stage: `mass`, `task`,
`nullspace`, `output`, and bimanual `kinematics` and `velocity`. The torque-output stage describes
`unfiltered_joint_torque` and nested `filter` requirements. This mirrors the composite storage
hierarchy. The flat `requirements()` query describes the complete pipeline, including intermediate state,
scratch and persistent status arrays. Intermediate descriptors use qualified stage names; final
output descriptors and descriptors within individual stages retain their established semantic
names. The associated typed Storage defines their field placement.

`Requirements` has capacities of 32 state, 32 scratch and 4 output descriptors. This changes the
C++ ABI: rebuild the shared library, C++ consumers and Python native extension together. Failed
queries clear their output; generic signal extents and descriptor sizes are checked for overflow.
Static joint impedance supports up to 64 joints in both diagonal and dense modes.

## Bimanual coordinates

`BimanualTaskConfig::coordination_mode` supports two formulations. The default
`kDecoupledCooperative` mode uses the Cartesian/SO(3) midpoint as its absolute task, shared-base
`p2 - p1` displacement as relative translation, and relative SO(3) orientation. The
`kCoupledRigidTransform` mode uses the moving-frame rigid transform from arm-1 TCP to arm-2 TCP and
therefore includes the expected translation/rotation lever-arm coupling.

Callers provide each robot's authoritative `6x7` TCP Jacobian in its own base frame. The library
applies the configured base calibration and main-frame axis rotation, then constructs the combined
`12x14` task Jacobian. The complete torque controller accepts desired 12D task velocity and computes
`desired_task_velocity - J_task * joint_velocity` internally. Its 14-joint nullspace gains must have
zero cross-arm blocks; each dense `7x7` diagonal block is projected through only that arm's TCP
Jacobian.

## Fault propagation in a custom controller

A structural error (wrong shape, backend, dtype, layout, mode or alias) returns a failed C++
Result or raises a Python exception. Abort the dependent tick immediately. An old array value
left behind by such a failure is not a newly computed command.

Numerical faults are row-local status flags. `merge_status` ORs upstream flags and normalizes
UnsupportedMode, InvalidParameter, InvalidInput, NonFiniteInput, InvalidDt, NoValidOutput and
HoldExpired into SafeMode. Saturation, ResetApplied and OutputHeld alone do not create a fault.
The existing wrench-to-torque composition and safety policy use the same normalization.

After computing a custom command, merge every participating stage's status and call
`apply_safe_output_policy`. Use separately allocated `SafetyState` for the final command;
each lifecycle block already advances its own safety history. Applying a policy twice to the
same history would consume two hold steps. Reset with `reset_safety_state`; optional reset masks
are Boolean `[B]` arrays. Hold-last-valid requires a positive `max_hold_steps` and falls back to
zero when there is no valid command or that budget expires.

Status inputs to C++ `merge_status` are host descriptors, even for CUDA; their underlying arrays
must be on the chosen device. Its output may alias only the first input exactly. All other
partial or exact overlaps are rejected. Python exposes the equivalent `merge_status(*inputs,
output=..., context=...)` operation.

## Factorization damping admission

`CartesianDampingFactorizationDesign` uses the coordinate-factor heuristic
`D = sqrt(M) Z sqrt(K) + sqrt(K) Z sqrt(M)`, where `Z = diag(damping_factors)`.
Its finite nonnegative coordinate factors are **not general modal damping ratios**.
Even positive-definite inertia and stiffness with positive factors can produce indefinite
`D`; symmetry alone does not establish dissipativity. Noncommuting inputs are accepted
when the resulting matrix passes the following numerical PSD check.

After finite symmetrization, both CPU and CUDA compute a scaled symmetric spectrum using
Jacobi iteration, with the same maximum of 360 rotations and early convergence exit.
For the selected scalar dtype's machine epsilon `epsilon`, define
`gamma_6 = 6 epsilon / (1 - 6 epsilon)` and `eta = 9 gamma_6`.
The result is accepted exactly when the computed normalized eigenvalues satisfy
`min(lambda) >= -eta max(abs(lambda))`. The relative tolerance is about `6.44e-6` for
float32 and `1.20e-14` for float64. Scaling uses the maximum absolute matrix entry;
there is no absolute tolerance floor. An all-zero spectrum is accepted. Small negative
values within tolerance remain unchanged: this is numerical PSD acceptance, not exact
PSD or eigenvalue clipping. A nonfinite result or failed eigensolver convergence also
rejects the row. No other damping algorithm is substituted.

**Compatibility change:** previously accepted indefinite factorization results now enter
the existing numerical failure path. Rejection sets `InvalidInput | SafeMode`, preserves
successful history, and applies the configured policy independently to each batch row:

| History and policy | Effective wrench and additional status |
|---|---|
| No successful history, either policy | Zero; `NoValidOutput` |
| Successful history, zero policy | Zero |
| Hold-last-valid with budget remaining | Previous successful wrench; `OutputHeld` |
| Hold-last-valid with exhausted budget | Zero; `HoldExpired` |
| Subsequent accepted input | New wrench; fault flags cleared and hold count reset |

A numerical rejection still returns an OK C++ `Result`; Python `step()` returns `None`.
Callers must inspect the per-row status array. Structural errors still return failed
Results or raise Python exceptions. Negative/nonfinite factor validation is unchanged.

The public output is `wrench = D * velocity_error`, in the configured Cartesian frame
and the block catalog's units. For a stationary reference use `velocity_error = -velocity`,
so damping power is `velocity.T * wrench = -velocity.T * D * velocity`. For an accepted
matrix this is nonpositive up to the numerical PSD tolerance (bounded by
`eta * spectral_radius(D) * squared_norm(velocity)` and numerical evaluation error).
A historical wrench held at a new velocity has no such guarantee. This admission test
establishes neither closed-loop stability nor physical safety.

## Canonical equations and checked arrays

Raw C++ equations are templates in `nvidia::srl::controllers::equations`. They are usable inside
user CUDA kernels, perform no allocation and own no state. Strided vector/matrix views support
user-owned storage. Callers must provide valid pointers and sufficient extents, finite operands,
positive time increments, ordered clamp limits, nonnegative rates, and valid physical parameters.
Dense feedback requires a matrix row within bounds and a matching vector. Rotation operations
require valid homogeneous 4x4 transforms; their Boolean result must be checked. Flow geometry
uses three-element vectors with distinct endpoints. Energy-tank state is positive, its energy
bounds are positive and ordered, and the transition width fits between the bounds.

The 45 checked Python equation adapters use `EquationConfig(device, dtype, batch_size)`.
All numeric operands, including scalar values and Booleans, are explicit shared/per-batch arrays:

| Operand | Shared | Per batch |
|---|---|---|
| Scalar | `[]` | `[B]` |
| Vector | `[N]` | `[B,N]` |
| Matrix | `[M,N]` | `[B,M,N]` |

Indices such as `row` and `col` remain ordinary host integers. All output arrays are supplied
by the caller: scalar results use `[B]`, vector results `[B,N]`, and Boolean results Boolean
`[B]`. Functions with multiple results have named `<FunctionName>Outputs` dataclasses. Every
call receives writable uint64 `[B]` `status`. No implicit broadcasting, dtype conversion,
allocation, device transfer or stream synchronization occurs in the native adapter.

Structural errors abort before writing. Non-finite operands/results and checked domain errors
zero the affected output row and set a fault status. Positive-dt, ordered-limit and geometry
checks are included; the adapters do not prove physical consistency among independently supplied
operands. Predicate equations return false for a failed predicate; callers decide how that
predicate affects the larger controller. Saturation/validity fields in structured results remain
explicit data that callers can incorporate into their policy.

## Backend and timing contract

Every lifecycle component and checked equation supports float32/float64 on CPU and CUDA.
CUDA requires a CUDA-enabled library; a CPU-only build reports BackendUnavailable for CUDA.
All device arrays and streams belong to the caller. Calls enqueue on `ExecutionContext`'s stream
and never silently synchronize another stream. Order producers and consumers on the same stream,
or use explicit application-owned CUDA events. Synchronize before reading results on the host.
Python object handling is not a hard-real-time interface.

The C++ lifecycle uses fixed-size descriptors and caller storage in its hot path. Canonical
C++ equations can be fused in a custom CUDA kernel to avoid one launch per scalar equation.
Graph-capture tests cover all newly public lifecycle blocks and checked equations. Such tests
establish execution/ownership behavior, not a hard-real-time latency guarantee.

## Packaging and verification

`python -m pip wheel . --no-deps -w dist` builds an ordinary platform/ABI-specific native wheel.
The extension and controller shared library are colocated with relative runtime lookup. Set
`CONTROLLERS_CMAKE_ARGS` for optional CUDA flags and `CMAKE_BUILD_PARALLEL_LEVEL` for build
parallelism. CUDA still requires a compatible toolkit/runtime and the project's per-SM launch
profile contract. Candidate functional builds may explicitly set
`NVIDIASRLCONTROLLERS_CUDA_REQUIRE_TUNING_PROFILE=OFF`; this is not deployment qualification.

C++ consumers use `find_package(nvidia-srl-controllers CONFIG REQUIRED)` and link
`nvidia::srl::controllers`. Package tests relocate the installed prefix and compile all 36 public
types, plus host/device canonical equations, without private include paths. Public symbol tests
continue to reject leaked raw backend entrypoints.

Run `CONTROLLERS_TEST_CUDA=1 PYTHONPATH=python/src pytest -q python/tests/controllers` to require
real GPU tests; CUDA errors fail instead of skipping. Run both API generators with `--check`
after changes. The committed inventory is intentionally separate so adding a declaration without
updating coverage and documentation fails its consistency tests.

## Component inventory

Every entry supports shared/per-batch parameters, CPU/CUDA execution and float32/float64.

| Public lifecycle type | Configuration |
|---|---|
| `TorqueFilter` | documented ControllerConfig bounds |
| `JointImpedanceController` | documented ControllerConfig bounds |
| `NullspaceController` | documented ControllerConfig bounds |
| `OperationalSpaceMass` | documented ControllerConfig bounds |
| `CartesianImpedanceController` | documented ControllerConfig bounds |
| `BimanualCartesianImpedanceController` | 14 joints, 12 task axes |
| `BimanualTaskKinematics` | 14 joints, 12 task axes |
| `CartesianAdmittancePoseController` | documented ControllerConfig bounds |
| `OperationalSpaceInverseDynamicsController` | documented ControllerConfig bounds; preferred name for acceleration-level inverse dynamics |
| `OperationalSpaceController` | compatibility name with the same behavior |
| `CartesianForceController` | documented ControllerConfig bounds |
| `CartesianUnifiedForceImpedanceController` | documented ControllerConfig bounds |
| `StaticJointImpedanceController` | diagonal or dense joint gains |
| `StaticCartesianImpedanceController` | 6 task axes in an explicit Cartesian frame |
| `CartesianUnifiedForceAdmittanceController` | 6 task axes in an explicit Cartesian frame |
| `VariableCartesianImpedanceController` | documented ControllerConfig bounds |
| `TaskWrenchToJointTorqueController` | documented ControllerConfig bounds |
| `CartesianImpedanceTorqueController` | documented ControllerConfig bounds |
| `VariableCartesianImpedanceTorqueController` | documented ControllerConfig bounds |
| `CartesianUnifiedForceImpedanceTorqueController` | documented ControllerConfig bounds |
| `BimanualCartesianImpedanceTorqueController` | 14 joints, 12 task axes |
| `ProportionalBlock` | positive signal_dim |
| `IntegratorBlock` | positive signal_dim |
| `DifferentiatorBlock` | positive signal_dim |
| `JointStiffness` | documented ControllerConfig bounds |
| `JointDamping` | documented ControllerConfig bounds |
| `JointDampingDoubleDiagonalization` | documented ControllerConfig bounds |
| `CartesianStiffness` | documented ControllerConfig bounds |
| `VariableCartesianStiffness` | documented ControllerConfig bounds |
| `CartesianDamping` | documented ControllerConfig bounds |
| `CartesianDampingDoubleDiagonalization` | documented ControllerConfig bounds |
| `CartesianDampingFactorizationDesign` | documented ControllerConfig bounds |
| `CartesianVirtualMass` | documented ControllerConfig bounds |
| `ShapingFunction` | positive signal_dim |
| `CommandObserver` | positive signal_dim |
| `FlowFunnel` | documented ControllerConfig bounds |
| `InverseAPF` | documented ControllerConfig bounds |
| `InertialCoupling` | documented ControllerConfig bounds |
| `EnergyTank` | signal_dim = 1 |
| `VariableCartesianUnifiedForceImpedanceController` | documented ControllerConfig bounds |

### Modal damping ratios

Double-diagonalization damping and impedance controllers interpret `damping_factors`
as dimensionless modal damping ratios. For a mass matrix `M = L Lᵀ`, the solver
diagonalizes `L⁻¹ K L⁻ᵀ = U diag(ωᵢ²) Uᵀ` and constructs
`D = 2 (L U) diag(ζᵢ ωᵢ) (L U)ᵀ`. The `ωᵢ` are angular frequencies in radians per second.

Provide ratios in ascending mass-normalized frequency. Each batch row is ordered
at each step using the current mass and stiffness. Bimanual impedance orders the
complete 12-dimensional task spectrum together. The solver orders eigenvalues
before clamping any negative roundoff and uses eigensolver column order for exact
ties. Unequal ratios within an exactly repeated eigenspace depend on the chosen
basis. Use equal ratios within a repeated group for basis independence. Equal
ratios across a nearly repeated group also reduce sensitivity to changes in mode
order and numerical rotations.

Joint double diagonalization and joint impedance require strictly positive
mass-normalized stiffness within the existing numerical tolerance. Cartesian
double diagonalization and shared task impedance admit semidefinite stiffness
and clamp admitted negative roundoff to zero. A zero-frequency mode contributes
zero damping.

For diagonal mass and stiffness, migrate a coordinate-indexed configuration by
sorting its ratio assignments by `sqrt(Kᵢᵢ / Mᵢᵢ)` and applying the repeated-mode
policy. For coupled systems, retune unequal ratios in the mass-normalized
eigenbasis. A uniform ratio preserves the previous result within numerical
tolerance. These semantics apply to automatic double diagonalization.

## Selecting a controller

| Application input / intent | Public component |
|---|---|
| Joint error with model mass and automatic damping | `JointImpedanceController` |
| Joint error with explicit constant K/D | `StaticJointImpedanceController` |
| Cartesian pose/twist error with operational-space mass | `CartesianImpedanceController`, plus mass and torque projection stages |
| Cartesian pose/twist error with explicit constant K/D | `StaticCartesianImpedanceController` |
| Measured wrench producing integrated pose offsets | `CartesianAdmittancePoseController` |
| Force error plus pose admittance | `CartesianUnifiedForceAdmittanceController`; add standalone shaping when required by the application |
| Impedance with force feedback | `CartesianUnifiedForceImpedanceController` |
| Two-arm absolute/relative task | `BimanualTaskKinematics` and the bimanual controller/pipeline |
| Two independent arms sharing a reference | Two separate single-arm controllers; a 12D coupled task changes the control law |

Follow the selected component's `requirements` and typed parameters/storage; do not substitute
static and mass-dependent controllers based only on the robot's joint count. The
[example parity guide](example-parity.md) records complete real-world compositions and distinguishes
native controller output from vendor/simulator actuation.

## Wrench conventions

Cartesian wrench rows use `[Fx, Fy, Fz, Mx, My, Mz]`, with force in N and
moment in N·m. A wrench has both expression axes and a reference point about
which its moments are taken. Supply measured, desired, and feedforward wrenches
in the configured axes about the same task point. The controller's frame
selection describes the coordinates supplied by the caller. The caller rotates
components and transports moments between reference points as needed. For
`Jᵀw`, the Jacobian must express linear and angular velocity in the same axes
and evaluate the linear velocity at the wrench reference point.

| Controller | Wrench inputs and sign | Control law and command |
|---|---|---|
| `CartesianForceController` | The measured wrench, desired wrench, and additional feedforward all use robot-on-environment sign. | The error is desired minus measured. The controller adds the PID correction, desired-wrench feedforward, and additional feedforward, then applies shaping if enabled. The wrench command uses robot-on-environment sign. |
| Unified force/impedance, including variable stiffness | The force term uses the direct-force convention for all three wrench inputs. | The controller adds the force and impedance contributions into a robot-on-environment wrench command. The unified torque form maps the task wrench through `Jᵀ`, adds nullspace feedback and joint bias torque, and applies magnitude and slew-rate filtering to the final joint torque in N·m. |
| `CartesianAdmittancePoseController` | The measured disturbance uses environment-on-robot sign. Additional feedforward is a virtual drive in the same sign. | The virtual dynamics use the thresholded disturbance plus the explicit drive to produce acceleration, twist, and pose offset. |
| `CartesianUnifiedForceAdmittanceController` | Measured and desired wrenches both use environment-on-robot sign. Additional feedforward is a virtual drive in that same sign. | The PID acts on measured minus desired, with an error deadzone. The virtual dynamics use the PID correction plus explicit feedforward and produce acceleration, twist, and pose offset. The desired wrench enters only through the force error. |

In common axes about the same point, a robot-on-environment contact target
`F_d` corresponds to a unified force/admittance desired input of `−F_d`.
The [example parity guide](example-parity.md#example-wrench-mappings) records
the conversions at the hardware and simulator boundaries.

In the issue #8 historical reproduction at `4bb6010791c5`, the direct-force
target was `+1 N` in robot-on-environment sign, with `Kp = 2`, unit shaping,
and zero remaining gains and additional feedforward. The observed command was
`1 + 2 × (1 − (−1)) = 5 N` for a synthetic `−1 N` measurement, representing
the opposite convention. A matching `+1 N` measurement gives
`1 + 2 × (1 − 1) = 1 N` by calculation in the historical issue. These cases
illustrate sensitivity to the API input sign. Establishing the physical sign
of a vendor signal requires a separate measurement.

## Direct-force authority and anti-windup

Use `CartesianForceController::step` in C++ or `CartesianForceController.step`
in Python for the unconstrained PID regulator. It integrates wrench error
independently of pose shaping and has the existing first-tick behavior
where `initial_output` seeds the state and the first command omits the integral term.
The stateless force-command equation combines the supplied terms and shaping.
Use `step_with_authority` with `ForceAuthorityInputs` to gate or replace the
integrated error and select command directions. A full reset of force and safety
history is required before the first authority tick and before switching methods.
Within a method, a masked reset restarts the selected rows. Prepare and Python
construction bind caller-owned history.

Both methods accept float32 or float64. P, D and I can independently be shared
diagonal `[6]`, shared dense `[6,6]`, per-batch diagonal `[B,6]`, or per-batch
dense `[B,6,6]`. Set batching explicitly with `shared` or `per_batch`, including
when the batch size is six. A dense gain maps each input axis (column) into output
axes (rows).

| Field | Packed shape and dtype | Meaning |
|---|---|---|
| `direction_mask` | `[B,6]` bool | Selects final output directions after PID, desired force, feedforward and shaping. |
| `contact_active` | `[B]` bool | An inactive row commands zero and holds its integral unless overridden. |
| `integration_allowed` | `[B,6]` bool | Restricts integration in downstream-limited directions while preserving the requested wrench. |
| `integral_override`, `integral_override_mask` | `[B,6]` controller dtype and `[B]` bool | Supply together to replace the whole integral of each marked row, including inactive rows. |

Supply these optional views on the configured device. In Python, omit them
or pass `None`. Omitted authority masks enable every row and direction.
Overrides use integrated wrench-error units (N·s and N·m·s) and the configured
task axes and wrench reference point. All wrench signals use robot-on-environment
sign and the order `[Fx, Fy, Fz, Mx, My, Mz]`. Use seconds for `dt`.
Keep borrowed CUDA tick views, parameters and storage live through stream
completion, and serialize operations sharing mutable history.

Integration advances in a coordinate only when its direction and all output
directions coupled to it by nonzero I gains have active contact, are selected,
have unit shaping, and allow downstream integration. Partial shaping therefore
attenuates the wrench and holds the affected integral coordinates. The first
valid tick uses the initial seed immediately and has zero derivative and zero
integral increment. Valid ticks always sample raw error for differentiation.
An eligible coordinate saves the current error for trapezoidal integration.
A held coordinate retains its integral and clears its previous integration
sample. An override takes precedence over seeding and integration, applies on
the current tick, and clears all integration samples for the row. With constant
error, the first eligible tick after a hold or override adds half of
`dt × error`. Recovery restores the retained integral contribution unless the
application supplies a new seed.

For example, a limiter that clamps a 1.4 N request to 1.2 N on tick k can
clear `integration_allowed` for that direction on tick k+1. Alternatively, it can
supply a replacement integral based on the applied command. With a 1 N desired
wrench, unit diagonal I gain, and zero other contributions, a seed of 0.2 N·s
requests 1.2 N. Joint-space limits can use application-chosen integral seeds
when there is no unique applied task wrench. Supply known downstream limits and
contact state before the tick. Clearing `direction_mask` suppresses that
direction's complete output even with zero PID gains. The downstream integration
mask leaves selection and the desired and additional feedforward terms intact.

Numerical faults preserve the force histories for the affected row. A
configured hold-last policy may emit cached components within its hold budget
when contact, selection and unit shaping permit them. Fault-time vetoes clear
those components from the cache, and invalid shaping clears the whole row.
Restoring authority during another fault leaves cleared components at zero.
Each fault consumes one step of existing valid history's hold budget and
`OutputHeld` indicates that at least one nonzero cached component was emitted.
A valid tick refreshes the cache.

## Finite-rotation Cartesian admittance

Both prepared admittance controllers store `pose_offset = [d, phi]`. The relative
displacement `d` is in metres at the TCP. The rotation vector `phi` is in radians
and represents `Q = Exp_SO3(phi)`. Both use the configured task axes. The stored
rotation uses the principal angle in `[0, pi]`. At a half-turn, the largest-magnitude
axis component is positive, with ties resolved in x, y, z order. The coordinates
can jump across this chart boundary while the orientation remains continuous.
Translational and rotational feedback use separate Cartesian and SO(3) errors.

The virtual endpoint `state.twist = [u, omega]` contains the relative TCP linear
velocity in m/s and the spatial angular velocity in rad/s, both in task axes.
Here `u = d_dot` and `Q_dot = hat(omega) Q`. Virtual acceleration is in m/s² and
rad/s² at the TCP in the same axes. Apply forces in N and moments in Nm at that
point. The standalone controller integrates acceleration into the endpoint by
the trapezoidal rule. The fused controller uses forward Euler. After bounding
the endpoint, both controllers use the mean of the starting and ending twists.
For step duration `dt` in seconds, they advance translation by `dt * mean(u)`
and orientation by left multiplication, `Q_end = Exp_SO3(dt * mean(omega)) Q_start`.
Pose limits project the resulting displacement and principal rotation vector
component by component.

### Command storage and state lifecycle

Allocate a separate zero-initialized, contiguous writable `[batch_size, 6]`
`command_twist` array in the configured dtype and device. Include its C++
`write_view` as the last field of either controller's `Storage`. This Python example
allocates the buffer for a CPU controller using float64.

```python
command_twist = np.zeros((config.batch_size, 6), dtype=np.float64)
storage = CartesianAdmittanceStorage(output=output, state=state, command_twist=command_twist)
```

The fused storage takes the same field and nests the virtual endpoint under
`state.admittance.twist`. Keep all buffers alive for the prepared controller and
use separate memory for each mutable role. Read the command via C++
`outputs().commanded_twist` or Python `.twist`. Both are views of
`command_twist`. Read the virtual endpoint through the caller-owned state.

Command twist describes the preceding accepted interval in the supplied task
coordinates. Its linear part is `(d_end - d_start) / dt`. Its angular part is
`Log_SO3(Q_end Q_start^T) / dt`, decoded from the stored pose samples. This
principal increment recovers the direction and rate of a fixed-axis step when
the unwrapped increment is below `pi`. A projected step uses its accepted
pose, including the first clipped step and subsequent steps held at the limit.
A rejected numerical row holds controller state and publishes zero command
twist. The acceleration output follows its configured safety policy.

Prepare attaches buffers and preserves seed values. Start with zero state for
relative identity, or seed a finite displacement, rotation vector and geometric
endpoint. If either standalone history flag is clear, the first valid call
canonicalizes the seed and primes both histories with the current bounded
acceleration and the seeded endpoint. This call publishes zero command twist
and applies motion limits starting with the first advancing interval. For an
immediate advancing interval, seed the previous bounded acceleration in
`twist_previous_signal` and set both flags. `pose_previous_signal` mirrors the
endpoint and needs no seed. The fused controller advances on its first valid
call and saves the starting pose and endpoint as snapshots. A masked reset
zeros the relative pose, endpoint, command and histories for selected rows,
including fused PID history. The next standalone step primes again and the
next fused step advances. Queue initialization, preparation, reset, seed writes and
steps on one CUDA stream or order them with stream events.

Rebuild native callers with the new storage field. Python callers add
`command_twist` when constructing storage. When migrating saved states,
preserve the seed orientation `Exp_SO3(phi_old)`. If the angular entries
previously held coordinate derivatives, convert them to
`omega = J_l(phi_old) phi_dot_old` before canonicalizing `phi_old`. Here
`J_l(phi) = I + (1-cos(theta))/theta² * hat(phi) +
(theta-sin(theta))/theta³ * hat(phi)²`, with the continuous limit at zero
and `theta = norm(phi)`. Keep angular entries already expressed as spatial
angular velocity. Re-prime the standalone histories or seed the previous
bounded geometric acceleration explicitly.

### Reference motion and TCP transport

For a reference pose `(p_r, R_r)` and twist `(v_r, omega_r)`, express the
reference twist in the output frame and take `v_r` at the reference TCP.
Let `A` rotate task axes into the output frame and let `omega_A` be the
angular velocity of those axes in the output frame. With `r = A d` and
`S = A Q A^T`, compose

```text
p_cmd = p_r + r
R_cmd = S R_r
v_cmd = v_r + omega_A × r + A u
omega_cmd = omega_A + A omega + S (omega_r - omega_A)
```

The last two equations use instantaneous relative velocity. Base-aligned axes
have `A = I` and `omega_A = 0`. Reference-attached axes have `A = R_r` and
`omega_A = omega_r`, giving `R_cmd = R_r Q`. Zero relative state and velocity
produce the reference pose and twist. With the fixed base-aligned references
used by the examples, rotation alone leaves the TCP position unchanged even
away from the origin.

For sampled velocity with a moving reference, compose the accepted relative
pose and the corresponding reference and axes at each endpoint. Take the TCP
position difference and principal left orientation increment of those composed
samples over `dt`. This also accounts for finite reference motion and a projected
relative step. Use the post-reset relative identity as the next interval's
starting sample and keep the reference on its own timeline.

## Reset, updates and concurrency

Allocate all storage before the control loop, construct/prepare, inspect parameter status, then
reset. A reset mask selects rows whose history should be cleared; it is not a robot motion,
recovery or target-capture operation. For integrators it resets pose/twist/previous-signal history;
for filters it resets previous-command initialization. Application-level stopped rows remain
stopped until the application explicitly permits a restart.

`apply_parameters` preserves the existing storage contract and updates parameters. Retain both old
and new owners until earlier asynchronous work completes; validate the resulting parameter status
before admitting commands. A configuration/dimension change needs appropriately allocated storage
and another preparation. Each mutable state/storage tree belongs to one ordered execution path.
Do not step/reset/update the same instance concurrently from two CPU threads or unrelated CUDA
streams. Separate instances and storage support independent execution.

CPU Python callers can inspect `storage.status` and `storage.parameter_status` directly as NumPy
arrays. CUDA callers keep status processing on-device or explicitly synchronize at a non-real-time
observation boundary. Structural exceptions stop the dependent tick; numerical status must be
checked even when the call returns normally. Zero/hold-last is an output policy, not an instruction
to automatically restart an example after a fault.

## Migration and example registry

Replace retired Eigen `init`/`compute` calls and `Prepared*` interfaces with the single typed
`requirements`/`prepare`/`reset`/`step` lifecycle. Move vendor/Eigen conversion into the application
adapter and pass array views; keep units, frames and input order explicit. Use installed
`controllers.hpp`, `types.hpp`, `composition.hpp`, `equations.hpp` and `example_specs.hpp` instead
of private backend headers. Python uses `nvidia.srl.controllers`, with array providers owning CPU
or CUDA memory.

C++ `controller_example_specs()` preserves the original fixed `std::array<...,20>` return type.
Use `all_controller_example_specs()` for the full iterable 22-entry view and
`find_controller_example_spec()` for lookup. Python's
`controller_example_specs()` returns all 22 entries. Registry model support identifies a native
configuration; [asset availability](example-parity.md#runtime-model-support) is a separate check.

## Energy-tank accounting

`EnergyTank` uses `signal_dim=1`, one state variable `x` per row in sqrt(J), and stored
energy `E = x*x/2`. Energy limits, initial energy, and the depletion transition width
are joules; power inputs and `power_noise` are watts; `dt` is positive seconds.
Positive scaled `power_signal` charges the tank. For a raw wrench to be scaled, supply
`power_signal = -wrench.dot(measured_twist)` with power-conjugate frames and points.
`additional_power` is independent, nonnegative recovered power. Callers are responsible
for its physical provenance and avoiding double-counting it with the main power.

The cosine depletion scale depends only on energy, in both power directions;
velocity reversal does not restore full scale. Positive work is credited after
scaling, so absorbing a raw command that is attenuated cannot overfill the tank.
The scale is capped by start-of-step usable energy divided by the
requested draining work. Energy is integrated directly in joules; recharge is credited
after determining this step's command scale. Excess recharge is discarded at the upper
limit. The deadband affects `filtered_power` and positive recharge only: negative raw
power is always debited. This changes the historical square-root Euler integration,
deadband accounting, and gated/signed `additional_power` behavior without changing
EnergyTank signatures or storage shapes. Budget capping and discarded recharge set
saturation status; ordinary depletion is not safe mode.

Invalid input/state or unrepresentable arithmetic makes lifecycle output zero and
preserves state until a valid step or reset. Checked equation adapters zero their
invalid outputs under their existing status policy. The unchecked equation returns
an invalid-state sentinel (-1) for invalid domains/arithmetic. Inspect status before
reusing checked outputs. Boundary reconstruction roundoff is normalized only within
eight scalar machine epsilons relative to the affected bound. Floating-point energy
balance is checked on reconstructed stored energy with a cumulative tolerance
`32 * epsilon * step_count * upper_energy_limit`.

The energy guarantee concerns supplied sampled power and period. It does not qualify
hardware, enforce a contact-force/travel limit, or account for downstream actuator
filtering and additional controller contributions.

The paired tank example appends `kCartesianForceImpedanceWithTankTorque` to the example
kind enum, exposed as `cartesian_force_impedance_with_tank_torque` in Python.
The fixed-size `controller_example_specs()` accessor remains a 20-entry legacy view.
`all_controller_example_specs()` includes the tank, virtual walls, and goal/obstacle APF examples,
for 21 entries. Non-removed entries retain their relative order and enum values.
Virtual walls and goal/obstacle APF append
`kCartesianVirtualWallsTorque` and `kCartesianPotentialFieldTorque`, exposed as
`cartesian_virtual_walls_torque` and `cartesian_potential_field_torque` in Python.

At the floor, external recovered power is needed to resume the force contribution;
the tank remains operational. The Franka hardware example harvests half its existing
impedance damping dissipation without crediting spring or inertial work.
This sampled energy bound is not a smoothness guarantee or a passivity
qualification of the impedance, Coriolis compensation, or filtered actuator
command.
