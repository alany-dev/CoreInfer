#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  script/run_clang_format.sh
  script/run_clang_format.sh --check

Options:
  --check    Validate formatting without modifying files.
EOF
}

mode="format"
if [[ $# -gt 1 ]]; then
    usage
    exit 1
fi

if [[ $# -eq 1 ]]; then
    case "$1" in
    --check)
        mode="check"
        ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        usage
        exit 1
        ;;
    esac
fi

if ! command -v clang-format >/dev/null 2>&1; then
    echo "error: clang-format not found in PATH" >&2
    exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

declare -a files=()
while IFS= read -r -d '' file; do
    files+=("${file#./}")
done < <(
    find . \
        \( -type d \( -name '.git' -o -name 'third_party' -o -name 'third_party_install' -o -name 'build' -o -name 'build-*' -o -name 'cmake-build-*' \) -prune \) -o \
        -type f \
        \( -name '*.h' -o -name '*.hh' -o -name '*.hpp' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' -o -name '*.cu' -o -name '*.cuh' \) \
        -print0
)

if [[ ${#files[@]} -eq 0 ]]; then
    echo "No source files matched clang-format."
    exit 0
fi

echo "clang-format mode: ${mode}"
echo "clang-format target count: ${#files[@]}"

if [[ "${mode}" == "check" ]]; then
    clang-format --dry-run --Werror "${files[@]}"
else
    clang-format -i "${files[@]}"
fi
