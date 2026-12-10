#!/usr/bin/env bash
# v2 experiment: three GPT-2 MLP blocks, C4 fine-tune, two eval sets, method sweeps, 3 seeds.
#
#   ./run_all.sh                          # seeds 0 1 2, 1000 steps -> runs_v2_s<seed>/, results/v2/
#   SEEDS="0" STEPS=200 ./run_all.sh      # quicker single-seed pass
#
# Seeds run one after another, each fully (train -> synthesise), so partial
# results are usable if the batch is stopped. Finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONWARNINGS=ignore

SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-1000}
LR=${LR:-1e-3}
LAYERS=${LAYERS:-2,6,10}
TILE=${TILE:-64}
NT=${NT:-2}                       # tiles per matrix (6 matrices -> 12 tiles per run)
TRAIN_TOKENS=${TRAIN_TOKENS:-2000000}
EVAL_WINDOWS=${EVAL_WINDOWS:-80}
PREFIX=${PREFIX:-runs_v2}
RESULTS=${RESULTS:-results/v2}

echo "== 0. tests, proxy calibration, constant-multiplier areas"
python -m pytest -q tests
[ -f results/calibration/summary.json ] || python scripts/calibrate_proxy.py --out results/calibration
[ -f results/const_area_int8.json ] || python -m logicshrink.constcost --out results/const_area_int8.json

for SEED in $SEEDS; do
  OUT=${PREFIX}_s$SEED
  T() {  # T --name NAME [train_layer args...]
    local name=$2
    if [ -f "$OUT/$name/metrics.json" ]; then echo "skip $OUT/$name"; return; fi
    python scripts/train_layer.py --layers "$LAYERS" --lr "$LR" --seed "$SEED" --out "$OUT" \
      --train-tokens "$TRAIN_TOKENS" --eval-windows "$EVAL_WINDOWS" "$@"
  }
  echo "== seed $SEED: no-training references"
  T --name ptq_int4      --bits 4 --steps 0
  T --name csdround_int4 --bits 4 --steps 0 --csd-round 0.25

  echo "== seed $SEED: ours (adder proxy sweep; lam=0 is qat_int4)"
  T --name qat_int4 --bits 4 --steps "$STEPS"
  for LAM in 0.3 1 3 10 30 100; do T --name "proxy_int4_lam$LAM" --bits 4 --steps "$STEPS" --lam "$LAM"; done

  echo "== seed $SEED: restricted value set (Xu et al. 2024 style), int8 levels ranked by synthesised area"
  for K in 7 15 31; do T --name "allowed_k$K" --bits 8 --steps "$STEPS" --allowed-k "$K"; done
  for K in 3 5 6; do T --name "allowed4_k$K" --bits 4 --steps "$STEPS" --allowed-k "$K"; done   # k=7 is qat_int4

  echo "== seed $SEED: magnitude pruning sweep"
  for P in 0.3 0.5 0.7 0.85; do T --name "qat_int4_prune$P" --bits 4 --steps "$STEPS" --prune "$P"; done

  echo "== seed $SEED: ternary threshold sweep"
  for TS in 1.0 1.4 2.0 3.0; do T --name "ternary_ts$TS" --bits 2 --steps "$STEPS" --tern-scale "$TS"; done

  echo "== seed $SEED: synthesis + per-seed report"
  todo=$(for r in "$OUT"/*; do [ -f "$r/synth.json" ] || echo "$r"; done)
  [ -n "$todo" ] && python scripts/synth_tiles.py $todo --tile "$TILE" --n-tiles "$NT"
  python scripts/report.py "$OUT"/* --out "results/$OUT"
done

echo "== aggregate over seeds"
python scripts/aggregate.py ${PREFIX}_s* --out "$RESULTS" --metric ppl_c4
python scripts/aggregate.py ${PREFIX}_s* --out "$RESULTS" --metric ppl
