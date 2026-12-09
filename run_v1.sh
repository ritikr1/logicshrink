#!/usr/bin/env bash
# v1 experiment (one GPT-2 MLP block, WikiText fine-tune). Reproduces results/runs_s0/.
#
#   ./run_all.sh                         # 200 steps, lr 1e-3, 3 tiles per matrix
#   STEPS=600 NT=6 SEED=1 ./run_all.sh   # longer run, another seed, separate folder
#
# Finished runs (runs_s<SEED>/<name>/metrics.json present) are skipped, so the
# script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONWARNINGS=ignore

STEPS=${STEPS:-200}
LR=${LR:-1e-3}
LAYER=${LAYER:-6}
SEED=${SEED:-0}
TILE=${TILE:-64}
NT=${NT:-3}
OUT=${OUT:-runs_s$SEED}

T() {  # T --name NAME [train_layer args...]
  local name=$2
  if [ -f "$OUT/$name/metrics.json" ]; then echo "skip $name"; return; fi
  python scripts/train_layer.py --layers "$LAYER" --train-data wikitext --lr "$LR" --seed "$SEED" --out "$OUT" "$@"
}

echo "== 0. tests + proxy calibration"
python -m pytest -q tests
python scripts/calibrate_proxy.py --n 120 --rows 32 --cols 32 --out results/calibration

echo "== 1. baselines"
T --name ptq_int4         --bits 4 --steps 0
T --name csdround_int4    --bits 4 --steps 0 --csd-round 0.25
T --name qat_int4         --bits 4 --steps "$STEPS"
T --name qat_int4_prune50 --bits 4 --steps "$STEPS" --prune 0.5
T --name qat_ternary      --bits 2 --steps "$STEPS"

echo "== 2. adder proxy (lam sweep)"
for LAM in 0.03 0.1 0.3 1 3 10; do
  T --name "proxy_int4_lam$LAM" --bits 4 --steps "$STEPS" --lam "$LAM"
done

echo "== 3. proxy + chunk-sharing codebook"
T --name proxy_cb_int4    --bits 4 --steps "$STEPS" --lam 0.1 --cb 1.0
T --name proxy_cb_ternary --bits 2 --steps "$STEPS" --lam 0.1 --cb 1.0
for CB in 10 30; do
  T --name "proxy_cb${CB}_k4" --bits 4 --steps "$STEPS" --lam 0.3 --cb "$CB" --cb-k 4
done

echo "== 4. CSD-rounded init"
T --name csdinit_qat    --bits 4 --steps "$STEPS" --csd-round 0.25
T --name csdinit_lam0.3 --bits 4 --steps "$STEPS" --csd-round 0.25 --lam 0.3
T --name csdinit_lam3   --bits 4 --steps "$STEPS" --csd-round 0.25 --lam 3

echo "== 5. synthesis (Yosys + ABC on sampled tiles)"
python scripts/synth_tiles.py "$OUT"/* --tile "$TILE" --n-tiles "$NT"

echo "== 6. report"
python scripts/report.py "$OUT"/* --out "results/$OUT"
python scripts/full_adders.py "$OUT"/* --out "results/$OUT/full_matrix_adders.csv"
