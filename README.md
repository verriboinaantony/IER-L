# IER-L: Beyond the Source Photo: Identity Evidence Re-ranking for Text-to-Image Person Re-identification

Code for the paper *Beyond the Source Photo: Identity Evidence Re-ranking for Text-to-Image Person
Re-identification* (under review). It contains

* the **source-photo shortcut test** (Table 1): how much Rank-1 drops when the photo a description was written from
  is removed from the gallery, compared with removing another photo of the same person;
* **IER-L**, a re-ranker with a 330-parameter trained head on top of a frozen base retrieval model (IRRA, RDE, APTM).
  An identity encoder (CLIP ViT-B/16, about 86M parameters, fine-tuned once per dataset with re-ID training and then
  frozen, run once per gallery image) supplies image-image identity affinities; a photo-side attention branch pools the scores of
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

## Quick start

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

1. Clone the official [RDE](https://github.com/QinYang79/RDE), [IRRA](https://github.com/anosorae/IRRA) and
   [APTM](https://github.com/Shuyu-XJTU/APTM) code, and download their released checkpoints and the datasets.
2. Copy `scripts/env_example.bat` (Windows) or `scripts/env_example.sh` (Linux) to `env_local.*`, set your folders,
   and load it in each new terminal.
3. Once the base-model features, identity encoders and modules exist (steps 1-4 of
   [docs/REPRODUCE.md](docs/REPRODUCE.md)), rebuild every table and figure and compare with `results/reference/`:

```
scripts\reproduce_tables.bat          (Windows)
bash scripts/reproduce_tables.sh       (Linux)
```

The full pipeline from raw data (features, identity encoders, the 330-parameter modules), the folder layout and
a table-by-table command list are in **[docs/REPRODUCE.md](docs/REPRODUCE.md)**.

## Repository layout

```
ierl/                the method, the baselines and every experiment (python -m ierl.<name>)
tools/               data preparation, base-model features, identity-encoder training, overlap audit
scripts/             folder settings, one-command reproduction, report comparison
configs/             arguments of our own RDE training run on RSTPReid
results/reference/   the reports behind every number in the paper
docs/REPRODUCE.md    step-by-step reproduction guide
```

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

## Checkpoints

The trained identity encoders and 330-parameter modules will be released with the final version of the paper.

## License

MIT (see [LICENSE.md](LICENSE.md)). The base-model code and checkpoints (IRRA, RDE, APTM) and the datasets keep their own licenses
and terms of use.
