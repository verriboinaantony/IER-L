# IER-L: Lightweight Dual-Branch Identity Evidence Re-ranking for Text-to-Image Person Re-identification

Code for the paper *Lightweight Dual-Branch Identity Evidence Re-ranking for Text-to-Image Person
Re-identification* (under review). It contains

* the **source-photo shortcut test** (Table 1): how much Rank-1 drops when the photo a description was written from
  is removed from the gallery, compared with removing another photo of the same person;
* **IER-L**, a 330-parameter re-ranker that works on top of any frozen base retrieval model (IRRA, RDE, APTM). A
  frozen identity encoder supplies image-image identity affinities; a photo-side attention branch pools the scores of
  each candidate's look-alikes, a description-side branch pools its affinities to the top-ranked images, and a
  mixer turns this evidence into an additive score correction;
* every baseline of the paper (QE, k-reciprocal encoding, GCR, BCF), all using the same identity encoder;
* the scripts that produce every table and figure, and the reference reports they produced
  (`results/reference/`), so a re-run can be checked number by number.

## Results

Official protocol, mean over identity-encoder seeds (three; two on ICFG-PEDES), released base-model checkpoints.
IER-L is trained on validation data only; on ICFG-PEDES (no validation split) the module trained on RSTPReid is used
unchanged. Full tables, the realistic protocol without the source photo, and the comparison with large-model
re-rankers are in the paper.

| Base model | Dataset | Base R1 | Base R5 | Base mAP | IER-L R1 | IER-L R5 | IER-L mAP | IER-L† R1 | IER-L† mAP |
|---|---|---|---|---|---|---|---|---|---|
| IRRA | CUHK-PEDES | 73.15 | 89.85 | 66.10 | 73.52 | 89.01 | 71.64 | 73.30 | 76.19 |
| RDE | CUHK-PEDES | 75.86 | 90.16 | 67.52 | 75.87 | 89.90 | 74.17 | 75.82 | 78.00 |
| IRRA | ICFG-PEDES | 63.75 | 80.28 | 38.44 | 65.77 | 79.09 | 53.82 | 65.64 | 57.41 |
| RDE | ICFG-PEDES | 68.05 | 82.59 | 40.51 | 69.25 | 83.36 | 52.03 | 69.01 | 59.82 |
| IRRA | RSTPReid | 60.20 | 81.45 | 47.18 | 60.13 | 78.05 | 58.41 | 59.28 | 62.70 |
| RDE | RSTPReid | 65.05 | 84.20 | 50.85 | 66.00 | 84.27 | 57.19 | 65.70 | 67.02 |
| APTM | RSTPReid | 66.45 | 85.60 | 50.64 | 68.50 | 84.97 | 63.65 | 68.18 | 69.07 |

IER-L = balanced mode (score correction with a validation-chosen strength plus an identity-diverse head);
IER-L† = mAP mode. Numbers are copied from `results/reference/<dataset>/eval_r2.txt`.

## Names in the code

The code was written before the paper, so a few names differ. The paper's terms are used in all comments and
documentation; the code names are kept because the saved files on disk use them.

| Paper | Code |
|---|---|
| base retrieval model (IRRA, RDE, APTM) | `matcher`, option `--matchers NAME=FOLDER` |
| identity encoder E_id | `sorter`; folders `reid_sorter`, `reid_sorter_seed1`, `reid_sorter_seed2`; files `val_sorter_emb.pt`, `test_sorter_emb.pt`, `reid_sorter_head_and_visual.pt`; option `--sorters` |
| IER-L, mAP mode (IER-L† in the tables) | `IER-L` in the reports |
| IER-L, balanced mode | `IER-L balanced` in the reports |
| hand-set weights (ablation) | `fixed IER` |
| realistic protocol (source photo removed) | `source removed`, `fair test` |

## Repository layout

```
ierl/                      the method, the baselines and every experiment (run as python -m ierl.<name>)
  paths.py                 all folder locations, read from environment variables (see "Folder layout")
  common.py                feature files, evaluation protocols, metrics, re-ID losses
  scoring.py               score helpers, APTM score files, significance tests
  model.py                 IER-L (330 parameters) and its training on the validation split
  diverse_head.py          identity-diverse head of the balanced mode
  baselines.py             QE and k-reciprocal encoding (full gallery)
  graph_baselines.py       k-reciprocal encoding and GCR on each description's top-100
  compare.py               BCF and the lightweight-baseline comparison
  fixed_ier.py             evidence terms with hand-set weights
  icfg_fixed.py, icfg_transfer.py   transfer of RSTPReid settings and modules to ICFG-PEDES
  gated_head.py            an exploratory variant (not in the paper); its helpers are imported by icfg_transfer.py
  main_experiments.py      Table 1 (shortcut test), main comparison, cost; main_experiments_cuhk.py: CUHK-PEDES
  evaluate.py              final evaluation with Rank-1/2/5/10 and mAP: Tables 2 and 3, supplementary APTM tables
  graph_eval.py            stand-alone k-reciprocal / GCR runs and their run times
  ablation.py              Table 5 and the analyses of the source-photo preference
  neighbourhood_sweep.py   supplementary neighbourhood-size table
  qualitative.py           Fig. 3, t-SNE and ranked lists of the supplementary material
tools/                     data preparation, base-model features, identity-encoder training, overlap audit
configs/rde_rstpreid.yaml  arguments of our own RDE training run on RSTPReid
scripts/                   folder settings (env_example.*), one-command reproduction, report comparison
results/reference/         the reports behind every number in the paper
```

## Installation

1. Python 3.10. Install PyTorch 2.11 with CUDA 12.8 as shown at the top of `requirements.txt`, then `pip install -r requirements.txt`.
   `tools/extract_aptm_scores.py` needs a few more packages (`transformers` 4.36, `timm` 0.9): we installed
   `requirements_aptm.txt` in a separate virtual environment on top of the main one, as described at its top.
2. Clone the official code of the three base models (their code is used unchanged; we only call it):
   [RDE](https://github.com/QinYang79/RDE) (the code is in its `2024-CVPR-RDE/` folder),
   [IRRA](https://github.com/anosorae/IRRA) and [APTM](https://github.com/Shuyu-XJTU/APTM).
3. Copy `scripts/env_example.bat` (Windows) or `scripts/env_example.sh` (Linux) to `env_local.*`, set the folders,
   and load it in every new terminal (`call scripts\env_local.bat` or `source scripts/env_local.sh`). It sets
   `IERL_ROOT`, `IERL_RAW_DATA`, `IERL_RDE_CODE`, `IERL_IRRA_CODE`, `IERL_APTM_CODE`, puts the RDE code on
   `PYTHONPATH` (the ierl modules read dataset annotations with the RDE data loaders) and sets
   `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (needed to load the base-model checkpoints with PyTorch 2.6 and later).
   On Windows, data loaders use `num_workers=0`, which the code already does.

## Folder layout

All data, checkpoints and results live in one working folder, `$IERL_ROOT`:

```
$IERL_ROOT/
  data/
    RSTPReid/                 imgs/, data_captions.json
    CUHK-PEDES/               reid_raw.json (image paths point to $IERL_RAW_DATA/CUHK-PEDES/imgs)
    ICFG-PEDES/               ICFG-PEDES.json, imgs/
  irra_rstp_model/  irra_cuhk_model/  irra_icfg_model/          released IRRA checkpoints (configs.yaml, best.pth)
  rde_models/rde_rstp/  rde_models/rde_cuhk/  rde_models/rde_icfg/    released RDE checkpoints (configs.yaml, best.pth)
  aptm_models/ft_rstp/        released APTM RSTPReid checkpoint (checkpoint_best.pth)
  aptm_models/finetune/       APTM annotation files (rstp_val.json, rstp_test.json)
  runs/
    RSTPReid/<our RDE run>/   our RDE model trained on RSTPReid (see IERL_RDE_RSTP_OURS below)
    RSTPReid/reid_sorter/  reid_sorter_seed1/  reid_sorter_seed2/   identity encoders (three seeds)
    RSTPReid/learned_ier/  RSTPReid/learned_ier_released/           trained 330-parameter modules
    CUHK-PEDES/reid_sorter*/  CUHK-PEDES/learned_ier/
    ICFG-PEDES/reid_sorter/  ICFG-PEDES/reid_sorter_seed1/
    ... the text reports of every experiment
```

Feature files are written next to each checkpoint (`val_features.pt`, `test_features.pt`; APTM:
`sim_aptm_*.pt`, `aptm_meta*.pt`). `IERL_RDE_RSTP_OURS` is the folder of an RDE model we trained ourselves on
RSTPReid with the official RDE code (arguments in `configs/rde_rstpreid.yaml`; RDE names the folder
`<time stamp>_RDE_random_TAL+sr0.3_tau0.015_margin0.1_n0.0`). Its image branch initialises the identity encoders of
RSTPReid and CUHK-PEDES. It is also the RSTPReid RDE base model in the default runs of `ierl.model`,
`ierl.main_experiments`, `ierl.compare`, `ierl.fixed_ier` and `ierl.ablation`, and the module trained on its
RSTPReid validation scores is the one transferred to ICFG-PEDES for RDE. The RSTPReid RDE accuracy
numbers of the paper use the released checkpoint (`rde_models/rde_rstp`).

## Datasets

[CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description),
[ICFG-PEDES](https://github.com/zifyloo/SSAN) and
[RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset), obtained from their authors. ICFG-PEDES images come from
MSMT17, which `tools/build_icfg_pedes.py` uses to complete an ICFG-PEDES image
folder.

```
python tools/setup_datasets.py               # RSTPReid and CUHK-PEDES into $IERL_ROOT/data
python tools/build_icfg_pedes.py --check     # ICFG-PEDES: check only
python tools/build_icfg_pedes.py             # ICFG-PEDES: check, then build $IERL_ROOT/data/ICFG-PEDES
```

## Reproducing the paper

Commands are written for Linux; on Windows write `%IERL_ROOT%` instead of `$IERL_ROOT`. Every `ierl` module runs
from the repository root (`python -m ierl.<name>`); the scripts in `tools/` that use base-model code run from inside
that code's folder, because the official code uses relative paths. Settings are always chosen on validation data;
the test split is used once.

### Step 1. Base models

Put the released IRRA, RDE and APTM checkpoints into the folders above. Then train our own RSTPReid RDE model with
the command in `configs/rde_rstpreid.yaml`, inside `$IERL_RDE_CODE`, and point `IERL_RDE_RSTP_OURS` to its folder.

### Step 2. Features and scores of the base models

```
cd $IERL_IRRA_CODE
python <IER-L>/tools/extract_irra_features.py --model_dir $IERL_ROOT/irra_rstp_model --root_dir $IERL_ROOT/data --dataset RSTPReid
python <IER-L>/tools/extract_irra_features.py --model_dir $IERL_ROOT/irra_cuhk_model --root_dir $IERL_ROOT/data --dataset CUHK-PEDES
python <IER-L>/tools/extract_irra_features.py --model_dir $IERL_ROOT/irra_icfg_model --root_dir $IERL_ROOT/data --dataset ICFG-PEDES --split test

cd $IERL_RDE_CODE        # for each split (val, test) of rde_rstp, rde_cuhk and our RSTPReid run; ICFG-PEDES: test only
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_ROOT/rde_models/rde_rstp --root_dir $IERL_ROOT/data --dataset RSTPReid --split val
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_ROOT/rde_models/rde_rstp --root_dir $IERL_ROOT/data --dataset RSTPReid --split test
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_ROOT/rde_models/rde_cuhk --root_dir $IERL_ROOT/data --dataset CUHK-PEDES --split val
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_ROOT/rde_models/rde_cuhk --root_dir $IERL_ROOT/data --dataset CUHK-PEDES --split test
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_RDE_RSTP_OURS --root_dir $IERL_ROOT/data --dataset RSTPReid --split val
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_RDE_RSTP_OURS --root_dir $IERL_ROOT/data --dataset RSTPReid --split test
python <IER-L>/tools/extract_rde_features.py --model_dir $IERL_ROOT/rde_models/rde_icfg --root_dir $IERL_ROOT/data --dataset ICFG-PEDES --split test

cd $IERL_APTM_CODE        # in the environment with requirements_aptm.txt
python <IER-L>/tools/extract_aptm_scores.py --checkpoint $IERL_ROOT/aptm_models/ft_rstp/checkpoint_best.pth --test_json $IERL_ROOT/aptm_models/finetune/rstp_test.json --image_root $IERL_ROOT/data/RSTPReid --out_dir $IERL_ROOT/aptm_models/ft_rstp
python <IER-L>/tools/extract_aptm_scores.py --checkpoint $IERL_ROOT/aptm_models/ft_rstp/checkpoint_best.pth --test_json $IERL_ROOT/aptm_models/finetune/rstp_val.json --image_root $IERL_ROOT/data/RSTPReid --out_dir $IERL_ROOT/aptm_models/ft_rstp --tag _val
```

### Step 3. Identity encoders

Inside `$IERL_RDE_CODE`, once per dataset and seed (RSTPReid and CUHK-PEDES: seeds 0, 1, 2 into `reid_sorter`,
`reid_sorter_seed1`, `reid_sorter_seed2`; ICFG-PEDES: seeds 0 and 1 into `reid_sorter`, `reid_sorter_seed1`).
`--model_dir` is the RDE model whose image branch initialises the encoder: our RSTPReid RDE run on RSTPReid and
CUHK-PEDES (RSTPReid images come from MSMT17, CUHK-PEDES images from other datasets), the released ICFG-PEDES RDE on
ICFG-PEDES. `python tools/overlap_audit.py --encoders ... --candidates ...` shows which checkpoint an encoder
started from (relative weight distance).

```
python <IER-L>/tools/train_identity_encoder.py --model_dir $IERL_RDE_RSTP_OURS --dataset RSTPReid --seed 0 --out_dir $IERL_ROOT/runs/RSTPReid/reid_sorter
python <IER-L>/tools/train_identity_encoder.py --model_dir $IERL_RDE_RSTP_OURS --dataset CUHK-PEDES --seed 0 --out_dir $IERL_ROOT/runs/CUHK-PEDES/reid_sorter
python <IER-L>/tools/train_identity_encoder.py --model_dir $IERL_ROOT/rde_models/rde_icfg --dataset ICFG-PEDES --seed 0 --out_dir $IERL_ROOT/runs/ICFG-PEDES/reid_sorter
```

### Step 4. The 330-parameter modules

```
python -m ierl.model          # RSTPReid: IRRA, our RDE run, APTM; three seeds -> runs/RSTPReid/learned_ier/
python -m ierl.model --matchers RDE=$IERL_ROOT/rde_models/rde_rstp --out $IERL_ROOT/runs/RSTPReid/learned_ier_released.txt --save_dir $IERL_ROOT/runs/RSTPReid/learned_ier_released
python -m ierl.model --matchers IRRA=$IERL_ROOT/irra_cuhk_model RDE=$IERL_ROOT/rde_models/rde_cuhk --sorters $IERL_ROOT/runs/CUHK-PEDES/reid_sorter $IERL_ROOT/runs/CUHK-PEDES/reid_sorter_seed1 $IERL_ROOT/runs/CUHK-PEDES/reid_sorter_seed2 --out $IERL_ROOT/runs/CUHK-PEDES/learned_ier.txt --save_dir $IERL_ROOT/runs/CUHK-PEDES/learned_ier
```

### Step 5. Tables and figures

`scripts/reproduce_tables.bat` (Windows) or `bash scripts/reproduce_tables.sh` runs every evaluation below in order
(about an hour on one GPU; add `full` for the 84-minute neighbourhood sweep) and then compares the reports with
`results/reference/` (`python scripts/compare_reports.py`). These steps only write reports and figures.

| Paper | Command | Report |
|---|---|---|
| Table 1, IRRA and APTM on RSTPReid; ICFG-PEDES rows | `python -m ierl.main_experiments` (E2) | `runs/final_all.txt` |
| Table 1, RDE on RSTPReid (released checkpoint) | `python -m ierl.main_experiments --matchers RDE=$IERL_ROOT/rde_models/rde_rstp --ierl_dir $IERL_ROOT/runs/RSTPReid/learned_ier_released --skip_icfg 1 --out $IERL_ROOT/runs/RSTPReid/final_released.txt` | `runs/RSTPReid/final_released.txt` |
| Table 1, CUHK-PEDES rows | `python -m ierl.main_experiments_cuhk` | `runs/CUHK-PEDES/final_all.txt` |
| Tables 2 and 3; IER-L rows of Table 4 | `python -m ierl.evaluate --dataset rstp` (also `cuhk`, `icfg`) | `runs/<dataset>/eval_r2.txt` |
| Table 5 (ablation) | `python -m ierl.ablation` (Part A); fixed-weights row: `fixed IER` rows of `final_all.txt` | `runs/evidence.txt` |
| Fig. 3 (attention); supplementary t-SNE and ranked lists | `python -m ierl.qualitative` | `runs/qualitative/` |
| Supplementary: APTM tables | `python -m ierl.evaluate --dataset rstp` | `runs/RSTPReid/eval_r2.txt` |
| Supplementary: neighbourhood sizes | `python -m ierl.neighbourhood_sweep` | `runs/RSTPReid/k_sweep.txt` |
| Supplementary: cost | E4 of `ierl.main_experiments` and `ierl.main_experiments_cuhk`; k-reciprocal and GCR: `python -m ierl.graph_eval --dataset rstp` (also `cuhk`, `icfg`) | `final_all.txt`, `runs/<dataset>/graph_rerank.txt` |
| Supplementary: ICFG-PEDES / RSTPReid overlap | `python tools/overlap_audit.py` | `runs/ICFG-PEDES/overlap_audit.txt` |

THI and VLIR results in Table 4 are taken from their papers. `ierl.evaluate` and `ierl.neighbourhood_sweep` end with
a SELF-CHECK line that compares their numbers with the paper. Run times depend on the GPU and its load.

## Checkpoints

The trained identity encoders and 330-parameter modules will be released with the final version of the paper.

## License

MIT (see `LICENSE`). The base-model code and checkpoints (IRRA, RDE, APTM) and the datasets keep their own licenses
and terms of use.
