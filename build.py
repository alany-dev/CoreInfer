#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
BUILD_ROOT = PROJECT_ROOT / "build"
LOCAL_CONAN_HOME = PROJECT_ROOT / ".conan2"
GENERATED_PRESETS = (
    PROJECT_ROOT / "CMakeUserPresets.json",
    PROJECT_ROOT / "CMakePresets.json",
)


def run(cmd: list[str], *, env: dict[str, str], cwd: Path = PROJECT_ROOT) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def make_env(conan_home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("CONAN_HOME", str(conan_home))
    return env


def ensure_conan(env: dict[str, str]) -> None:
    if shutil.which("conan") is None:
        raise RuntimeError("`conan` was not found in PATH.")

    LOCAL_CONAN_HOME.mkdir(parents=True, exist_ok=True)
    default_profile = Path(env["CONAN_HOME"]) / "profiles" / "default"
    if not default_profile.exists():
        run(["conan", "profile", "detect", "--force"], env=env)


def clean(remove_conan_home: bool) -> None:
    if BUILD_ROOT.exists():
        shutil.rmtree(BUILD_ROOT)
        print(f"Removed {BUILD_ROOT}")

    for preset in GENERATED_PRESETS:
        if preset.exists():
            preset.unlink()
            print(f"Removed {preset}")

    if remove_conan_home and LOCAL_CONAN_HOME.exists():
        shutil.rmtree(LOCAL_CONAN_HOME)
        print(f"Removed {LOCAL_CONAN_HOME}")


def build_dir(build_type: str, backend: str) -> Path:
    return BUILD_ROOT / f"{backend}-{build_type.lower()}"


def cmake_preset_name(build_type: str, backend: str) -> str:
    return f"conan-{backend}-{build_type.lower()}"


def conan_common_args(args: argparse.Namespace) -> list[str]:
    cmd = [
        "-s",
        f"build_type={args.build_type}",
        "-s",
        "compiler.cppstd=23",
        "-o",
        f"&:build_tests={args.tests}",
        "-o",
        "&:enable_cpu=True",
        "-o",
        f"&:enable_cuda={args.backend == 'cuda'}",
    ]

    if args.jobs:
        cmd.extend(["-c", f"tools.build:jobs={args.jobs}"])

    if args.profile_host:
        cmd.extend(["-pr:h", args.profile_host])

    if args.profile_build:
        cmd.extend(["-pr:b", args.profile_build])

    return cmd


def conan_install_args(args: argparse.Namespace) -> list[str]:
    cmd = [
        "conan",
        "install",
        str(PROJECT_ROOT),
        "--build=missing",
    ]
    cmd.extend(conan_common_args(args))

    if args.update:
        cmd.append("--update")

    return cmd


def generated_preset_path(args: argparse.Namespace) -> Path:
    return build_dir(args.build_type, args.backend) / "generators" / "CMakePresets.json"


def load_preset(args: argparse.Namespace) -> dict:
    preset_file = generated_preset_path(args)
    if not preset_file.exists():
        raise RuntimeError(f"Generated preset file was not found: {preset_file}")

    with preset_file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_root_preset_includes(args: argparse.Namespace) -> None:
    root_preset = PROJECT_ROOT / "CMakeUserPresets.json"
    include_path = generated_preset_path(args).relative_to(PROJECT_ROOT).as_posix()

    data = {"version": 4, "vendor": {"conan": {}}, "include": []}
    if root_preset.exists():
        with root_preset.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

    if "conan" not in data.get("vendor", {}):
        return

    includes = [
        entry for entry in data.get("include", [])
        if (PROJECT_ROOT / entry).exists()
    ]
    if include_path not in includes:
        includes.append(include_path)

    data["version"] = max(int(data.get("version", 4)), 4)
    data["vendor"] = {"conan": {}}
    data["include"] = includes

    with root_preset.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4)
        handle.write("\n")


def cmake_executable_from_preset(preset: dict) -> str:
    return preset["configurePresets"][0].get("cmakeExecutable", "cmake")


def ctest_executable_from_preset(preset: dict) -> str:
    cmake_executable = Path(cmake_executable_from_preset(preset))
    ctest_executable = cmake_executable.with_name("ctest")
    if ctest_executable.exists():
        return str(ctest_executable)
    return "ctest"


def run_cmake_configure(args: argparse.Namespace, env: dict[str, str]) -> None:
    preset = load_preset(args)
    cmd = [
        cmake_executable_from_preset(preset),
        "--preset",
        cmake_preset_name(args.build_type, args.backend),
    ]
    run(cmd, env=env)


def run_cmake_build(args: argparse.Namespace, env: dict[str, str]) -> None:
    preset = load_preset(args)
    cmd = [
        cmake_executable_from_preset(preset),
        "--build",
        "--preset",
        cmake_preset_name(args.build_type, args.backend),
    ]
    run(cmd, env=env)


def test_runtime_env(path: Path, env: dict[str, str]) -> dict[str, str]:
    runtime_env = env.copy()
    runtime_paths = [
        str(path / "lib"),
        "/usr/local/cuda-13.0/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
    ]
    runtime_env["LD_LIBRARY_PATH"] = ":".join(runtime_paths)
    return runtime_env


def run_ctest(path: Path, args: argparse.Namespace, env: dict[str, str]) -> None:
    preset = load_preset(args)
    buildenv_script = path / "generators" / "conanbuild.sh"
    if not buildenv_script.exists():
        raise RuntimeError(f"Conan build environment script was not generated: {buildenv_script}")

    test_preset = cmake_preset_name(args.build_type, args.backend)
    ctest_executable = ctest_executable_from_preset(preset)
    cmd = [
        "bash",
        "-lc",
        "source "
        f"{shlex.quote(str(buildenv_script))} && "
        f"{shlex.quote(ctest_executable)} --preset {shlex.quote(test_preset)} --output-on-failure",
    ]
    run(cmd, env=test_runtime_env(path, env))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-click Conan + Ninja build entrypoint for CoreInfer.",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Build backend. CPU is the default.",
    )
    parser.add_argument(
        "--build-type",
        choices=("Release", "Debug"),
        default="Release",
        help="CMake/Conan build type.",
    )
    parser.add_argument("--debug", action="store_true", help="Shortcut for --build-type Debug.")
    parser.add_argument("--tests", action="store_true", help="Build unit tests.")
    parser.add_argument("--run-tests", action="store_true", help="Run ctest after the build.")
    parser.add_argument("--clean", action="store_true", help="Remove build artifacts and exit.")
    parser.add_argument("--rebuild", action="store_true", help="Clean first, then build.")
    parser.add_argument(
        "--purge-conan-home",
        action="store_true",
        help="Also remove the project-local Conan cache when cleaning.",
    )
    parser.add_argument("-j", "--jobs", type=int, default=0, help="Parallel build jobs.")
    parser.add_argument("--profile-host", help="Optional Conan host profile.")
    parser.add_argument("--profile-build", help="Optional Conan build profile.")
    parser.add_argument("--update", action="store_true", help="Update Conan remotes before resolving.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.debug:
        args.build_type = "Debug"

    if args.run_tests:
        args.tests = True

    if args.clean:
        clean(remove_conan_home=args.purge_conan_home)
        return 0

    if args.rebuild:
        clean(remove_conan_home=False)

    env = make_env(LOCAL_CONAN_HOME)

    try:
        ensure_conan(env)
        run(conan_install_args(args), env=env)
        ensure_root_preset_includes(args)
        run_cmake_configure(args, env=env)
        run_cmake_build(args, env=env)
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    current_build_dir = build_dir(args.build_type, args.backend)

    if args.run_tests:
        try:
            run_ctest(current_build_dir, args, env)
        except subprocess.CalledProcessError as exc:
            return exc.returncode

    print("")
    print("Build completed.")
    print(f"Conan home: {LOCAL_CONAN_HOME}")
    print(f"Build dir : {current_build_dir}")
    print(f"Generator : Ninja")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
