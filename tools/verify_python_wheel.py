# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Install a native wheel into a fresh environment and test it without checkout imports."""

# Standard Library
import argparse
import os
import shutil
import subprocess
import sys
import venv
from importlib import metadata
from pathlib import Path, PurePath


def _is_controllers_library(path: PurePath) -> bool:
    name = path.name
    return name.startswith("libnvidia_srl_controllers") and (name.endswith(".so") or ".so." in name)


def _mapped_controllers_libraries(maps: Path) -> set[Path]:
    libraries: set[Path] = set()
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        raw_path = fields[5]
        path = Path(raw_path.removesuffix(" (deleted)"))
        if not _is_controllers_library(path):
            continue
        if raw_path.endswith(" (deleted)") or not path.is_absolute():
            raise RuntimeError(f"Invalid mapped Controllers library {raw_path!r}")
        libraries.add(path.resolve(strict=True))
    return libraries


def _probe_installed() -> None:
    # NVIDIA
    from nvidia.srl import controllers as ctl
    from nvidia.srl._controllers import nvidia_srl_controllers_cpp as native

    prefix = Path(sys.prefix).resolve()
    origins = []
    for module in (ctl, native):
        location = module.__file__
        if location is None:
            raise RuntimeError(f"Missing installed module path for {module.__name__}")
        origins.append(Path(location).resolve(strict=True))
    if not all(path.is_relative_to(prefix) for path in origins):
        raise RuntimeError(f"Imported Controllers modules from outside {prefix}: {origins}")
    print("Installed Controllers module and extension", *origins, flush=True)
    ctl.CartesianForceController.requirements(
        ctl.ControllerConfig(
            device=ctl.Device.CPU,
            dtype=ctl.DType.FLOAT64,
            batch_size=1,
            cartesian_frame=ctl.CartesianFrame.ROBOT_BASE,
        )
    )
    if not sys.platform.startswith("linux"):
        return

    distribution = metadata.distribution("nvidia-srl-controllers")
    installed = {
        Path(str(distribution.locate_file(file))).resolve(strict=True)
        for file in distribution.files or ()
        if _is_controllers_library(file)
    }
    mapped = _mapped_controllers_libraries(Path("/proc/self/maps"))
    print("Mapped Controllers libraries", *sorted(mapped), flush=True)
    print("Wheel-owned Controllers libraries", *sorted(installed), flush=True)
    with Path("native-linkage.txt").open("w") as diagnostics:
        for binary in [origins[1], *sorted(mapped)]:
            for command in (["readelf", "-d", str(binary)], ["ldd", str(binary)]):
                print(" ".join(command), file=diagnostics, flush=True)
                if shutil.which(command[0]):
                    subprocess.run(command, stdout=diagnostics, stderr=subprocess.STDOUT)
                else:
                    print(f"{command[0]} is unavailable", file=diagnostics)
    if (
        len(mapped) != 1
        or not mapped <= installed
        or not all(path.is_relative_to(prefix) for path in mapped)
    ):
        raise RuntimeError(f"Expected one wheel-owned Controllers library under {prefix}")


def main() -> None:
    """Create a fresh isolated consumer and run public lifecycle/equation contracts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--junitxml", type=Path, help="Write the installed test report here")
    parser.add_argument(
        "--cuda", action="store_true", help="Require real GPU tests for a CUDA wheel"
    )
    arguments = parser.parse_args()
    wheel = arguments.wheel.resolve(strict=True)
    work = arguments.work_dir.resolve()
    junit = arguments.junitxml.resolve() if arguments.junitxml else None
    work.mkdir(parents=True, exist_ok=False)
    environment = work / "environment"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", str(wheel), "pytest"], check=True)
    tests = work / "tests"
    tests.mkdir()
    source = Path(__file__).resolve().parents[1] / "python/tests/controllers"
    for name in (
        "__init__.py",
        "conftest.py",
        "controller_api_test.py",
        "public_blocks_test.py",
        "equations_test.py",
        "composition_test.py",
        "modal_damping_test.py",
    ):
        shutil.copy2(source / name, tests / name)
    loader_overrides = {
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LD_AUDIT",
        "DYLD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
    }
    runtime_environment = {
        name: value for name, value in os.environ.items() if name not in loader_overrides
    }
    runtime_environment["CONTROLLERS_TEST_CUDA"] = "1" if arguments.cuda else "0"
    # -I excludes the current directory, user packages and Python environment overrides.
    probe = work / "verify_installed.py"
    shutil.copy2(__file__, probe)
    subprocess.run(
        [str(python), "-I", str(probe), "--probe-installed"],
        check=True,
        cwd=work,
        env=runtime_environment,
    )
    # These source-only tests inspect simulator launchers; they are covered by
    # checkout tests, while the installed consumer exercises their public registry separately.
    selected = (
        "not test_registry_has_exactly_one_launcher_for_every_hardware_example and "
        "not test_single_arm_example_rejects_static_impedance_for_non_ur_robots"
    )
    command = [str(python), "-I", "-m", "pytest", "-q", "-k", selected, str(tests)]
    if junit:
        command.extend(["--junitxml", str(junit)])
    subprocess.run(
        command,
        check=True,
        cwd=work,
        env=runtime_environment,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe-installed"]:
        _probe_installed()
    else:
        main()
