#!/usr/bin/env bash
# Folder settings for IER-L (Linux / macOS). Copy this file to scripts/env_local.sh, change the folders to yours,
# and load it once in every new terminal:   source scripts/env_local.sh
# (scripts/env_local.sh is listed in .gitignore, so your own paths are never committed.)

# working folder: data/, base-model checkpoints and features, runs/ (see docs/REPRODUCE.md, "Folder layout")
export IERL_ROOT="$HOME/ierl_work"
# original dataset downloads, only read (tools/setup_datasets.py, tools/build_icfg_pedes.py)
export IERL_RAW_DATA="$IERL_ROOT/raw_datasets"
# clones of the official base-model code
export IERL_RDE_CODE="$IERL_ROOT/RDE/2024-CVPR-RDE"
export IERL_IRRA_CODE="$IERL_ROOT/IRRA"
export IERL_APTM_CODE="$IERL_ROOT/APTM"

# the ierl modules read the dataset annotations with the RDE data loaders
export PYTHONPATH="$IERL_RDE_CODE"
# PyTorch 2.6 and later load checkpoints with weights_only=True by default; the base-model checkpoints need the old behaviour
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
