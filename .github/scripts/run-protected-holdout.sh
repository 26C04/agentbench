#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${HOLDOUT_PACKAGE_SPEC:-}" ]]; then
  echo "Protected holdout package is not provisioned."
  exit 1
fi
if [[ "$HOLDOUT_PACKAGE_SPEC" == *$'\n'* || "$HOLDOUT_PACKAGE_SPEC" == *$'\r'* ]]; then
  echo "Protected holdout package specification is invalid."
  exit 1
fi
if [[ -z "${RUNNER_TEMP:-}" || ! -d "$RUNNER_TEMP" ]]; then
  echo "Protected holdout temporary storage is unavailable."
  exit 1
fi

umask 077
spec_file=""
install_log=""
test_log=""
cleanup() {
  [[ -z "$spec_file" ]] || rm -f -- "$spec_file"
  [[ -z "$install_log" ]] || rm -f -- "$install_log"
  [[ -z "$test_log" ]] || rm -f -- "$test_log"
}
trap cleanup EXIT

spec_file="$(mktemp "$RUNNER_TEMP/agentbench-holdout-spec.XXXXXX")"
install_log="$(mktemp "$RUNNER_TEMP/agentbench-holdout-install.XXXXXX")"
printf '%s\n' "$HOLDOUT_PACKAGE_SPEC" >"$spec_file"
unset HOLDOUT_PACKAGE_SPEC

if ! uv pip install --quiet --requirement "$spec_file" >"$install_log" 2>&1; then
  echo "Protected holdout package installation failed."
  exit 1
fi
echo "Protected holdout package installation succeeded."

test_log="$(mktemp "$RUNNER_TEMP/agentbench-holdout-test.XXXXXX")"
if ! uv run pytest tests/browser_e2e/holdout \
  -m "browser and holdout and not local_model and not staging and not isolation" \
  --tb=no -q -p no:cacheprovider >"$test_log" 2>&1; then
  echo "Protected holdout conformance failed."
  exit 1
fi
echo "Protected holdout conformance succeeded."
