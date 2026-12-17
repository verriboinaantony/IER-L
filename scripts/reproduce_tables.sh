#!/usr/bin/env bash
# Reproduce every table and figure of the paper from the saved base-model features, identity-encoder embeddings
# and trained 330-parameter modules (docs/REPRODUCE.md, steps 1-5), then compare the reports with results/reference/.
# Run from the repository root after "source scripts/env_local.sh":
#     bash scripts/reproduce_tables.sh          (about an hour on one GPU)
#     bash scripts/reproduce_tables.sh full     (adds the neighbourhood sweep of the supplementary material, 84 minutes)
# Only text reports and figures are written; no checkpoint, feature file or trained module is changed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${IERL_ROOT:?IERL_ROOT is not set: run 'source scripts/env_local.sh' first}"

echo "[1/12] Tables 2 and 3, supplementary APTM tables: RSTPReid"
python -m ierl.evaluate --dataset rstp
echo "[2/12] Tables 2 and 3: CUHK-PEDES"
python -m ierl.evaluate --dataset cuhk
echo "[3/12] Tables 2 and 3: ICFG-PEDES"
python -m ierl.evaluate --dataset icfg
echo "[4/12] Table 1 (IRRA and APTM on RSTPReid, ICFG-PEDES rows), Table 5 'fixed weights', cost table"
python -m ierl.main_experiments
echo "[5/12] Table 1: released RDE on RSTPReid"
python -m ierl.main_experiments --matchers "RDE=$IERL_ROOT/rde_models/rde_rstp" \
    --ierl_dir "$IERL_ROOT/runs/RSTPReid/learned_ier_released" --skip_icfg 1 \
    --out "$IERL_ROOT/runs/RSTPReid/final_released.txt"
echo "[6/12] Table 1: CUHK-PEDES rows"
python -m ierl.main_experiments_cuhk
echo "[7/12] Table 5: ablation"
python -m ierl.ablation
echo "[8/12] k-reciprocal and GCR stand-alone runs and times"
for ds in rstp cuhk icfg; do python -m ierl.graph_eval --dataset "$ds"; done
echo "[9/12] ICFG-PEDES / RSTPReid overlap audit (supplementary)"
python tools/overlap_audit.py
echo "[10/12] Fig. 3 and the supplementary figures"
python -m ierl.qualitative
if [ "${1:-}" = "full" ]; then
    echo "[11/12] supplementary neighbourhood sweep"
    python -m ierl.neighbourhood_sweep
else
    echo "[11/12] neighbourhood sweep skipped (add 'full' to run it)"
fi
echo "[12/12] comparison with results/reference"
python scripts/compare_reports.py
