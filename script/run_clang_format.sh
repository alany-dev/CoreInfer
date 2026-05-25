#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  script/run_clang_format.sh [OPTIONS]

Options:
  --check          Validate formatting without modifying files.
  -j, --jobs N     Number of parallel jobs (default: 1).
  --timeout SEC    Timeout per clang-format invocation in seconds (default: 30).
  -h, --help       Show this help message.
EOF
}

mode="format"
jobs=1
timeout_sec=30
batch_size=100

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            mode="check"
            shift
            ;;
        -j|--jobs)
            if [[ -z "${2:-}" || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "error: -j/--jobs requires a positive integer" >&2
                exit 1
            fi
            jobs="$2"
            shift 2
            ;;
        --timeout)
            if [[ -z "${2:-}" || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "error: --timeout requires a positive integer" >&2
                exit 1
            fi
            timeout_sec="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v clang-format >/dev/null 2>&1; then
    echo "error: clang-format not found in PATH" >&2
    exit 1
fi

if ! command -v timeout >/dev/null 2>&1; then
    echo "error: timeout not found in PATH" >&2
    exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

declare -a find_args=(
    .
    "(" -type d
        "("
            -name .git
            -o -name third_party
            -o -name third_party_install
            -o -name build
            -o -name build-\*
            -o -name cmake-build-\*
        ")"
        -prune
    ")"
    -o
    "(" -type f
        "("
            -name "*.h"
            -o -name "*.hh"
            -o -name "*.hpp"
            -o -name "*.c"
            -o -name "*.cc"
            -o -name "*.cpp"
            -o -name "*.cxx"
            -o -name "*.cu"
            -o -name "*.cuh"
        ")"
        -print0
    ")"
)

mapfile -d '' -t files < <(find "${find_args[@]}")

if [[ ${#files[@]} -eq 0 ]]; then
    echo "No source files matched clang-format."
    exit 0
fi

echo "clang-format mode: ${mode}"
echo "clang-format target count: ${#files[@]}"
echo "Parallel jobs: ${jobs}"
echo "Timeout per invocation: ${timeout_sec}s"

declare -a clang_args
if [[ "${mode}" == "check" ]]; then
    clang_args=(clang-format --dry-run --Werror)
else
    clang_args=(clang-format -i)
fi

set +e
printf '%s\0' "${files[@]}" \
    | xargs -0 -r -n "${batch_size}" -P "${jobs}" \
        timeout --foreground "${timeout_sec}" "${clang_args[@]}"
xargs_status=$?
set -e

case "${xargs_status}" in
    0)
        exit 0
        ;;
    123)
        if [[ "${mode}" == "check" ]]; then
            echo "clang-format check failed: at least one file is not properly formatted." >&2
        else
            echo "clang-format failed on at least one file." >&2
        fi
        ;;
    124)
        echo "clang-format timed out after ${timeout_sec}s." >&2
        ;;
    125)
        echo "xargs failed to run clang-format." >&2
        ;;
    *)
        echo "clang-format exited with status ${xargs_status}." >&2
        ;;
esac

exit "${xargs_status}"
