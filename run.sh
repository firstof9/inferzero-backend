#!/usr/bin/env bash
set -euo pipefail

CURDIR="$(cd "$(dirname "$0")" && pwd)"

if [ -d "$CURDIR/lib" ]; then
  export LD_LIBRARY_PATH="$CURDIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # Point OpenCL ICD loader at our bundled Intel OpenCL driver if present
  if [ -f "$CURDIR/lib/libigdrcl.so" ] && [ -z "${OCL_ICD_VENDORS:-}" ]; then
    ICD_DIR="${TMPDIR:-/tmp}/inferzero-ocl-icd-$$"
    mkdir -p "$ICD_DIR"
    printf '%s\n' "$CURDIR/lib/libigdrcl.so" > "$ICD_DIR/intel.icd"
    export OCL_ICD_VENDORS="$ICD_DIR"
  fi
fi

# Respect a user-supplied INFERZERO_BIN (e.g. a custom inferzero build); fall back to the bundled one.
if [ -z "${INFERZERO_BIN:-}" ] && [ -x "$CURDIR/bin/serverz" ]; then
  export INFERZERO_BIN="$CURDIR/bin/serverz"
fi

if [ -x "$CURDIR/.venv/bin/python3" ]; then
  exec "$CURDIR/.venv/bin/python3" "$CURDIR/backend.py" "$@"
else
  exec python3 "$CURDIR/backend.py" "$@"
fi
