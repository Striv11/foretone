#!/usr/bin/env bash
# Build the wasm module and run the Node smoke test against native output.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo build --release -p foretone-wasm --target wasm32-unknown-unknown
cargo run --release -q -p foretone-wasm --example reference > target/native-reference.txt
node web/test/smoke.mjs target/wasm32-unknown-unknown/release/foretone_wasm.wasm target/native-reference.txt
# Browser e2e (headless Chromium over CDP, no npm deps); skipped if no browser is installed.
if command -v chromium >/dev/null || command -v chromium-browser >/dev/null || command -v google-chrome >/dev/null || [ -n "${CHROME:-}" ]; then
  node web/test/e2e.mjs target/wasm32-unknown-unknown/release/foretone_wasm.wasm
else
  echo "skipping browser e2e (no Chromium found)"
fi
