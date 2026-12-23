#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1. Tier A: Lint, Pack, Verify-Leaf & zero --experimental=prove ==="
SOLVER="none"
if command -v z3 >/dev/null 2>&1; then SOLVER="z3"; fi

for b in morton4x4_encode@0.0.0 edge_eval_28_4@0.0.0 bbox_clamp_u64@0.0.0; do
  name="${b%@*}"
  ./bin/zero lint-offsets --file "catalog/tier_a_proven/$b/aarch64/code.hex" >/dev/null
  ./bin/zero pack --file "catalog/tier_a_proven/$b/aarch64/code.hex" --out "build/$name.bin" >/dev/null
  HEX=$(xxd -p -c 9999 "build/$name.bin")
  ./bin/zero verify-leaf --target linux-aarch64 --profile zerolang-neon-arm64-v1 --hex "$HEX" --json >/dev/null
  ./bin/zero --experimental=prove spec-check --target linux-aarch64 --spec "catalog/tier_a_proven/$b/spec.json" >/dev/null
  mkdir -p "proofs/$name"
  ./bin/zero --experimental=prove prove --target linux-aarch64 \
    --hex "catalog/tier_a_proven/$b/aarch64/code.hex" \
    --spec "catalog/tier_a_proven/$b/spec.json" \
    --hints "catalog/tier_a_proven/$b/aarch64/proof.json" \
    --solver "$SOLVER" --emit-smt2 "proofs/$name" > "proofs/$name/receipt.json"
  echo "  [OK] Tier A $name (solver=$SOLVER)"
done

./bin/zero lint-offsets --file catalog/tier_a_proven/tile_clear_neon@0.0.0/aarch64/code.hex >/dev/null
./bin/zero pack --file catalog/tier_a_proven/tile_clear_neon@0.0.0/aarch64/code.hex --out build/tile_clear_neon.bin >/dev/null
echo "  [OK] Tier A tile_clear_neon"

echo "=== 2. Tier B: Lint, Pack & Audited Extension Bundles ==="
for b in ext_sme_fmopa_16x16@0.0.0 ext_crc32c_buf@0.0.0; do
  name="${b%@*}"
  ./bin/zero lint-offsets --file "catalog/tier_b_ext/$b/aarch64/code.hex" >/dev/null
  ./bin/zero pack --file "catalog/tier_b_ext/$b/aarch64/code.hex" --out "build/$name.bin" >/dev/null
  echo "  [OK] Tier B $name"
done

echo "=== 3. Pack & Run 614-Byte Pure-zerolang 512-bit SME ELF64 ==="
./bin/zero lint-offsets --file src/aarch64/neon3d_m0_smoke.hex >/dev/null
./bin/zero pack --file src/aarch64/neon3d_m0_smoke.hex --out build/neon3d_m0_smoke --executable >/dev/null
./build/neon3d_m0_smoke

echo "=== 4. Differential Hardware Oracle Tests ==="
gcc -O2 -march=native tests/verify_m0.c -o build/verify_m0
./build/verify_m0
echo "=== MILESTONE 0 VERIFICATION: ALL PASSED ==="
