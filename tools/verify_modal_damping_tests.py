# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Verify the modal damping matrix and required CUDA coverage in a pytest JUnit report."""

# Standard Library
import argparse
from itertools import product
from pathlib import Path
from xml.etree import ElementTree

# Third Party
from verify_cuda_python_tests import read_report, verify_report

MODAL_FAMILY = "test_modal_damping_matrix"
MODAL_INTERFACES = (
    "joint_damping",
    "cartesian_damping",
    "joint_impedance",
    "cartesian_impedance",
    "variable_impedance",
    "unified_force_impedance",
    "variable_unified_force_impedance",
    "bimanual_impedance",
    "cartesian_torque",
    "variable_torque",
    "unified_force_torque",
    "bimanual_torque",
)


def expected_modal_cases(backends: tuple[str, ...]) -> set[str]:
    """Enumerate the required case IDs independently of the pytest collection."""
    return {
        f"{MODAL_FAMILY}[{backend}-{interface}-{dtype}-{layout}-b{batch}]"
        for backend, interface, dtype, layout, batch in product(
            backends, MODAL_INTERFACES, ("f32", "f64"), ("shared", "per_batch"), (1, 16, 256)
        )
    }


def verify_modal_report(root: ElementTree.Element, backends: tuple[str, ...]) -> int:
    """Require exactly one passing result for each modal matrix case."""
    expected = expected_modal_cases(backends)
    seen: set[str] = set()
    for case in root.findall(".//testcase"):
        name = case.get("name", "")
        if name.partition("[")[0] != MODAL_FAMILY:
            continue
        if name not in expected:
            raise ValueError(f"Unexpected modal damping case: {name}")
        if name in seen:
            raise ValueError(f"Duplicate modal damping case: {name}")
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            raise ValueError(f"Modal damping case did not execute successfully: {name}")
        seen.add(name)
    missing = expected - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} modal damping cases, including {min(missing)}")
    return len(seen)


def self_test() -> None:
    """Reject missing or duplicate cases while accepting a complete modal matrix."""
    modal_names = sorted(expected_modal_cases(("cpu", "cuda")))
    modal_suite = ElementTree.Element("testsuites")
    for name in modal_names:
        ElementTree.SubElement(modal_suite, "testcase", name=name)
    assert verify_modal_report(modal_suite, ("cpu", "cuda")) == len(modal_names)
    first = modal_suite[0]
    duplicate = ElementTree.SubElement(modal_suite, "testcase", name=modal_names[0])
    try:
        verify_modal_report(modal_suite, ("cpu", "cuda"))
    except ValueError as error:
        assert "Duplicate" in str(error)
    else:
        raise AssertionError("Accepted a duplicate modal damping case")
    modal_suite.remove(duplicate)
    modal_suite.remove(first)
    try:
        verify_modal_report(modal_suite, ("cpu", "cuda"))
    except ValueError as error:
        assert "Missing 1" in str(error)
    else:
        raise AssertionError("Accepted an incomplete modal damping matrix")


def main() -> None:
    """Validate a bounded JUnit report or exercise the modal coverage check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("--modal-backends", choices=("cpu", "cpu,cuda"), default="cpu,cuda")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.report:
        root = read_report(args.report)
        backends = tuple(args.modal_backends.split(","))
        count = verify_modal_report(root, backends)
        print(f"Verified {count} modal damping matrix cases on {args.modal_backends}")
        if "cuda" in backends:
            count = verify_report(root)
            print(f"Verified actual execution of {count} mandatory Python CUDA cases")
    elif not args.self_test:
        parser.error("report or --self-test is required")


if __name__ == "__main__":
    main()
