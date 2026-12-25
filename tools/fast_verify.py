#!/usr/bin/env python3
"""Diff-aware verification planner and CI test selector for GaussRegular."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import fnmatch
import json
import os
import pathlib
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

PURE_RUST_CRATES: tuple[str, ...] = ("gaussregular-core",)

CRATE_DEPENDENTS: dict[str, tuple[str, ...]] = {
    "gaussregular-core": ("gaussregular-core", "gaussregular-py"),
    "gaussregular-py": ("gaussregular-py",),
}

DOCS_ONLY_GLOBS: tuple[str, ...] = (
    "README.md",
    "*.md",
    "assets/*",
    "assets/**",
    "legacy/*",
    "legacy/**",
    "benchmarks/*",
    "benchmarks/**",
    "LICENSE*",
    ".github/dependabot.yml",
)

GLOBAL_TRIGGER_GLOBS: tuple[str, ...] = (
    "Cargo.toml",
    "Cargo.lock",
    "clippy.toml",
    "pyproject.toml",
    ".cargo/*",
    ".cargo/**",
    ".github/workflows/ci.yml",
)

FULL_RUST_OS_MATRIX: tuple[str, ...] = (
    "ubuntu-24.04",
    "ubuntu-24.04-arm",
    "macos-15",
    "windows-latest",
)
FAST_RUST_OS_MATRIX: tuple[str, ...] = ("ubuntu-24.04", "windows-latest")

FULL_PYTHON_MATRIX: tuple[dict[str, str], ...] = (
    {"os": "ubuntu-24.04", "python-version": "3.10"},
    {"os": "ubuntu-24.04", "python-version": "3.12"},
    {"os": "ubuntu-24.04", "python-version": "3.14"},
    {"os": "ubuntu-24.04-arm", "python-version": "3.12"},
    {"os": "macos-15", "python-version": "3.12"},
    {"os": "macos-15", "python-version": "3.14"},
    {"os": "windows-latest", "python-version": "3.12"},
)
FAST_PYTHON_MATRIX: tuple[dict[str, str], ...] = (
    {"os": "ubuntu-24.04", "python-version": "3.12"},
    {"os": "windows-latest", "python-version": "3.12"},
)


@dataclass(frozen=True)
class VerificationPlan:
    """Computed CI / local verification routing plan."""

    tier: str
    rust_quality: bool
    rust_test: bool
    rust_crates: tuple[str, ...]
    rust_test_args: str
    clippy_targets: tuple[str, ...]
    type_check: bool
    python_test: bool
    full_ci: bool
    rust_os_matrix: tuple[str, ...]
    python_matrix: tuple[dict[str, str], ...]
    changed_files: tuple[str, ...]

    def to_github_outputs(self) -> dict[str, str]:
        """Serialize outputs as GitHub Actions step key/value pairs."""
        return {
            "tier": self.tier,
            "rust_quality": _bool_str(self.rust_quality),
            "rust_test": _bool_str(self.rust_test),
            "rust_crates": json.dumps(list(self.rust_crates), separators=(",", ":")),
            "rust_test_args": self.rust_test_args,
            "type_check": _bool_str(self.type_check),
            "python_test": _bool_str(self.python_test),
            "full_ci": _bool_str(self.full_ci),
            "rust_os_matrix": json.dumps(list(self.rust_os_matrix), separators=(",", ":")),
            "python_matrix": json.dumps(list(self.python_matrix), separators=(",", ":")),
        }

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary dict."""
        return {
            "tier": self.tier,
            "rust_quality": self.rust_quality,
            "rust_test": self.rust_test,
            "rust_crates": list(self.rust_crates),
            "rust_test_args": self.rust_test_args,
            "clippy_targets": list(self.clippy_targets),
            "type_check": self.type_check,
            "python_test": self.python_test,
            "full_ci": self.full_ci,
            "rust_os_matrix": list(self.rust_os_matrix),
            "python_matrix": list(self.python_matrix),
            "changed_files": list(self.changed_files),
        }


def _bool_str(flag: bool) -> str:
    return "true" if flag else "false"


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _matches_any(path: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in globs)


def _format_rust_test_args(rust_crates: tuple[str, ...]) -> str:
    if not rust_crates:
        return ""
    if set(rust_crates) == set(PURE_RUST_CRATES):
        return "--workspace --exclude gaussregular-py"
    return " ".join(f"-p {crate}" for crate in sorted(rust_crates))


def _normalize_path(raw: str) -> str:
    norm = raw.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def build_verification_plan(
    changed_files: Sequence[str],
    *,
    event_name: str,
    repo_private: bool,
    input_full_matrix: bool,
    pr_has_full_ci_label: bool = False,
) -> VerificationPlan:
    """Classify changed paths into selective CI and local verification gates."""
    normalized = tuple(
        norm for item in changed_files if (norm := _normalize_path(item))
    )

    full_ci = (
        event_name in {"push", "schedule"}
        or (event_name == "workflow_dispatch" and input_full_matrix)
        or (event_name == "pull_request" and pr_has_full_ci_label)
    )
    use_full_matrix = (not repo_private and full_ci) or (
        event_name == "workflow_dispatch" and input_full_matrix
    )
    rust_os_matrix = FULL_RUST_OS_MATRIX if use_full_matrix else FAST_RUST_OS_MATRIX
    python_matrix = FULL_PYTHON_MATRIX if use_full_matrix else FAST_PYTHON_MATRIX

    if event_name in {"schedule", "workflow_dispatch"} or not normalized:
        rust_crates = tuple(sorted(PURE_RUST_CRATES))
        return VerificationPlan(
            tier="L2",
            rust_quality=True,
            rust_test=True,
            rust_crates=rust_crates,
            rust_test_args=_format_rust_test_args(rust_crates),
            clippy_targets=rust_crates,
            type_check=True,
            python_test=True,
            full_ci=full_ci,
            rust_os_matrix=rust_os_matrix,
            python_matrix=python_matrix,
            changed_files=normalized,
        )

    pure_set: set[str] = set()
    clippy_set: set[str] = set()
    rust_quality = False
    rust_test = False
    type_check = False
    python_test = False
    has_non_doc = False

    for path in normalized:
        if _matches_any(path, DOCS_ONLY_GLOBS):
            continue
        has_non_doc = True

        if _matches_any(path, GLOBAL_TRIGGER_GLOBS):
            pure_set.update(PURE_RUST_CRATES)
            clippy_set.update(PURE_RUST_CRATES)
            rust_quality = True
            rust_test = True
            type_check = True
            python_test = True
            continue

        if path.startswith("rust/"):
            parts = path.split("/", 2)
            crate = parts[1] if len(parts) > 1 else ""
            if crate in CRATE_DEPENDENTS:
                deps = CRATE_DEPENDENTS[crate]
                pure_deps = [c for c in deps if c in PURE_RUST_CRATES]
                pure_set.update(pure_deps)
                clippy_set.update(pure_deps if pure_deps else [crate])
                rust_quality = True
                python_test = True
                if crate == "gaussregular-py":
                    type_check = True
                if pure_set:
                    rust_test = True
            else:
                pure_set.update(PURE_RUST_CRATES)
                clippy_set.update(PURE_RUST_CRATES)
                rust_quality = True
                rust_test = True
                type_check = True
                python_test = True
            continue

        if path.startswith(("src/", "tests/", "tools/")):
            type_check = True
            python_test = True
            continue

        if path.startswith(".github/workflows/"):
            continue

        pure_set.update(PURE_RUST_CRATES)
        clippy_set.update(PURE_RUST_CRATES)
        rust_quality = True
        rust_test = True
        type_check = True
        python_test = True

    if full_ci and has_non_doc:
        if rust_test or pr_has_full_ci_label:
            pure_set.update(PURE_RUST_CRATES)
            clippy_set.update(PURE_RUST_CRATES)
        if pr_has_full_ci_label:
            rust_quality = True
            rust_test = True
            type_check = True
            python_test = True

    rust_crates = tuple(sorted(pure_set))
    clippy_targets = tuple(sorted(clippy_set))
    rust_test_args = _format_rust_test_args(rust_crates)

    if not (rust_quality or rust_test or type_check or python_test):
        tier = "docs"
    elif rust_quality or rust_test:
        tier = "L2"
    else:
        tier = "L1"

    return VerificationPlan(
        tier=tier,
        rust_quality=rust_quality,
        rust_test=rust_test,
        rust_crates=rust_crates,
        rust_test_args=rust_test_args,
        clippy_targets=clippy_targets,
        type_check=type_check,
        python_test=python_test,
        full_ci=full_ci,
        rust_os_matrix=rust_os_matrix,
        python_matrix=python_matrix,
        changed_files=normalized,
    )


def _git_lines(root: pathlib.Path, args: list[str]) -> list[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def collect_ci_changed_files(
    root: pathlib.Path,
    *,
    event_name: str,
    base_ref: str,
    push_before: str,
    push_sha: str,
) -> list[str]:
    """Collect changed files for pull_request / push events in CI."""
    if event_name == "pull_request" and base_ref:
        return _git_lines(root, ["diff", "--name-only", f"origin/{base_ref}...HEAD"])
    if (
        event_name == "push"
        and push_before
        and push_before != "0" * 40
        and subprocess.run(
            ["git", "cat-file", "-e", f"{push_before}^{{commit}}"],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    ):
        target = push_sha or "HEAD"
        return _git_lines(root, ["diff", "--name-only", f"{push_before}..{target}"])
    return []


def collect_local_changed_files(root: pathlib.Path, base_ref: str) -> list[str]:
    """Collect committed diff vs base_ref plus unstaged/untracked local files."""
    files: set[str] = set()
    if subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0:
        files.update(_git_lines(root, ["diff", "--name-only", f"{base_ref}...HEAD"]))
    files.update(_git_lines(root, ["diff", "--name-only"]))
    files.update(_git_lines(root, ["diff", "--cached", "--name-only"]))
    status_lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if status_lines.returncode == 0:
        entries = status_lines.stdout.split(b"\x00")
        idx = 0
        while idx < len(entries):
            raw = entries[idx].decode("utf-8", errors="ignore")
            idx += 1
            if len(raw) < 4:
                continue
            code = raw[:2]
            path = raw[3:]
            if path:
                files.add(path)
            if "R" in code or "C" in code:
                idx += 1
    return sorted(files)


def _pkg_flags(targets: Sequence[str]) -> list[str]:
    if not targets:
        return []
    if set(targets) == set(PURE_RUST_CRATES):
        return ["--workspace", "--exclude", "gaussregular-py"]
    flags: list[str] = []
    for crate in sorted(targets):
        flags.extend(["-p", crate])
    return flags


def build_local_commands(
    plan: VerificationPlan,
    *,
    base_ref: str,
    skip_rust: bool = False,
    use_ramdisk: bool = False,
    run_pytest: bool = True,
) -> list[list[str]]:
    """Build ordered local verification commands matching the computed plan tier."""
    commands: list[list[str]] = []
    py_exe = sys.executable

    if plan.type_check or plan.python_test:
        commands.append(["ruff", "check", "--no-cache", "src", "tests", "tools"])
        for py_ver in ("3.10", "3.12"):
            commands.append(
                [
                    py_exe,
                    "-B",
                    "-m",
                    "mypy",
                    "--config-file",
                    "pyproject.toml",
                    "--python-version",
                    py_ver,
                    "--no-incremental",
                    "--cache-dir",
                    "/dev/null",
                    "src/gaussregular",
                    "tools",
                ]
            )
        commands.append(
            [py_exe, "-B", "tools/check_ci_guardrails.py", "--base-ref", base_ref]
        )
        if run_pytest and plan.tier == "L1":
            commands.append(
                [
                    py_exe,
                    "-B",
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-q",
                    "tests/",
                ]
            )

    if not skip_rust and (plan.rust_quality or plan.rust_test):
        prefix = ["./tools/with_ramdisk.sh"] if use_ramdisk and sys.platform == "darwin" else []
        clippy_flags = _pkg_flags(plan.clippy_targets)
        commands.append(prefix + ["cargo", "fmt", "--all", "--", "--check"])
        commands.append(
            prefix
            + [
                "cargo",
                "clippy",
                *clippy_flags,
                "--all-targets",
                "--profile",
                "fast-test",
                "--",
                "-A",
                "clippy::all",
                "-D",
                "clippy::correctness",
                "-D",
                "clippy::suspicious",
                "-D",
                "clippy::disallowed_methods",
                "-D",
                "clippy::undocumented_unsafe_blocks",
                "-D",
                "clippy::todo",
                "-D",
                "clippy::unimplemented",
                "-D",
                "warnings",
            ]
        )
        commands.append(
            prefix
            + [
                "cargo",
                "clippy",
                *clippy_flags,
                "--lib",
                "--bins",
                "--profile",
                "fast-test",
                "--",
                "-A",
                "clippy::all",
                "-D",
                "clippy::correctness",
                "-D",
                "clippy::suspicious",
                "-D",
                "clippy::perf",
                "-D",
                "clippy::disallowed_methods",
                "-D",
                "clippy::panic",
                "-D",
                "clippy::panic_in_result_fn",
                "-D",
                "clippy::unwrap_used",
                "-D",
                "clippy::expect_used",
                "-D",
                "clippy::checked_conversions",
                "-D",
                "clippy::undocumented_unsafe_blocks",
                "-D",
                "clippy::todo",
                "-D",
                "clippy::unimplemented",
                "-D",
                "warnings",
            ]
        )
        if plan.rust_crates:
            test_flags = _pkg_flags(plan.rust_crates)
            commands.append(
                prefix + ["cargo", "test", "--profile", "fast-test", *test_flags]
            )

    return commands


def _write_github_outputs(path: pathlib.Path, outputs: dict[str, str]) -> None:
    lines: list[str] = []
    for key, value in outputs.items():
        if "\n" in value:
            raise ValueError(f"Unexpected newline in output {key!r}")
        lines.append(f"{key}={value}\n")
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ci-plan",
        action="store_true",
        help="Emit CI routing plan (and optionally write --github-output).",
    )
    parser.add_argument(
        "--github-output",
        type=pathlib.Path,
        default=None,
        help="Path to $GITHUB_OUTPUT file for --ci-plan.",
    )
    parser.add_argument(
        "--base-ref",
        default="origin/main",
        help="Base git ref for local diff inspection (default: origin/main).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit changed files list (overrides git diff discovery).",
    )
    parser.add_argument(
        "--plan-only",
        "--dry-run",
        dest="plan_only",
        action="store_true",
        help="Print computed plan and commands without executing them.",
    )
    parser.add_argument(
        "--skip-rust",
        action="store_true",
        help="Skip Rust cargo steps in local execution mode.",
    )
    parser.add_argument(
        "--ramdisk",
        action="store_true",
        help="Wrap local cargo commands with tools/with_ramdisk.sh on macOS.",
    )
    parser.add_argument(
        "--no-pytest",
        action="store_true",
        help="Skip local pytest invocation in L1 mode.",
    )
    args = parser.parse_args(argv)

    if args.ci_plan:
        event_name = os.environ.get("EVENT_NAME", "pull_request")
        base_ref = os.environ.get("BASE_REF", "")
        push_before = os.environ.get("PUSH_BEFORE", "")
        push_sha = os.environ.get("PUSH_SHA", "")
        repo_private = _parse_bool(os.environ.get("REPO_PRIVATE"), default=False)
        input_full_matrix = _parse_bool(os.environ.get("INPUT_FULL_MATRIX"), default=True)
        pr_has_full_ci_label = _parse_bool(
            os.environ.get("PR_HAS_FULL_CI_LABEL"), default=False
        )
        changed = (
            list(args.files)
            if args.files is not None
            else collect_ci_changed_files(
                REPO_ROOT,
                event_name=event_name,
                base_ref=base_ref,
                push_before=push_before,
                push_sha=push_sha,
            )
        )
        plan = build_verification_plan(
            changed,
            event_name=event_name,
            repo_private=repo_private,
            input_full_matrix=input_full_matrix,
            pr_has_full_ci_label=pr_has_full_ci_label,
        )
        print(json.dumps(plan.to_dict(), indent=2))
        if args.github_output is not None:
            _write_github_outputs(args.github_output, plan.to_github_outputs())
        return 0

    changed = (
        list(args.files)
        if args.files is not None
        else collect_local_changed_files(REPO_ROOT, args.base_ref)
    )
    plan = build_verification_plan(
        changed,
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    commands = build_local_commands(
        plan,
        base_ref=args.base_ref,
        skip_rust=args.skip_rust,
        use_ramdisk=args.ramdisk,
        run_pytest=not args.no_pytest,
    )

    payload = {
        "plan": plan.to_dict(),
        "commands": [shlex.join(cmd) for cmd in commands],
    }
    print(json.dumps(payload, indent=2))

    if args.plan_only:
        return 0

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARGO_PROFILE_TEST_DEBUG"] = "0"
    env["CARGO_PROFILE_TEST_STRIP"] = "symbols"

    for cmd in commands:
        print(f"+ {shlex.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
