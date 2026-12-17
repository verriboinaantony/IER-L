@echo off
rem Folder settings for IER-L (Windows). Copy this file to scripts\env_local.bat, change the folders to yours,
rem and run it once in every new terminal:   call scripts\env_local.bat
rem (scripts\env_local.bat is listed in .gitignore, so your own paths are never committed.)

rem working folder: data\, base-model checkpoints and features, runs\ (see docs/REPRODUCE.md, "Folder layout")
set IERL_ROOT=C:\ierl_work
rem original dataset downloads, only read (tools\setup_datasets.py, tools\build_icfg_pedes.py)
set IERL_RAW_DATA=%IERL_ROOT%\raw_datasets
rem clones of the official base-model code
set IERL_RDE_CODE=%IERL_ROOT%\RDE\2024-CVPR-RDE
set IERL_IRRA_CODE=%IERL_ROOT%\IRRA
set IERL_APTM_CODE=%IERL_ROOT%\APTM

rem the ierl modules read the dataset annotations with the RDE data loaders
set PYTHONPATH=%IERL_RDE_CODE%
rem PyTorch 2.6 and later load checkpoints with weights_only=True by default; the base-model checkpoints need the old behaviour
set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
