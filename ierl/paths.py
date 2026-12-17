"""Locations of data, base-model checkpoints, third-party code and results.

Every path in the code is built from these values, so the code itself contains no machine-specific path.
Set them with environment variables before running anything (see README, "Folder layout"):

    IERL_ROOT       working folder: data/, base-model checkpoints and features, runs/ (results)
    IERL_RAW_DATA   folder with the original dataset downloads (read only; used by tools/setup_datasets.py and
                    tools/build_icfg_pedes.py)
    IERL_RDE_CODE   clone of the official RDE code      (needed by tools/train_identity_encoder.py, tools/rde_encode.py,
                                                          tools/extract_rde_features.py)
    IERL_IRRA_CODE  clone of the official IRRA code     (needed by tools/extract_irra_features.py)
    IERL_APTM_CODE  clone of the official APTM code     (needed by tools/extract_aptm_scores.py)
    IERL_RDE_RSTP_OURS  an RDE model we trained on RSTPReid with the official RDE code (configs/rde_rstpreid.yaml).
                    Its image branch initialises the RSTPReid and CUHK-PEDES identity encoders.
                    It is also the RSTPReid "RDE" base model in the default runs of ierl.model, ierl.main_experiments,
                    ierl.compare, ierl.fixed_ier and ierl.ablation, and the source of the RDE module that is
                    transferred to ICFG-PEDES. The paper's RSTPReid RDE results use the released checkpoint
                    ($IERL_ROOT/rde_models/rde_rstp; see README, "Reproducing the paper").

"""
import os


def _env(name, default):
    return os.environ.get(name, default).replace('\\', '/').rstrip('/')


_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROOT = _env('IERL_ROOT', os.path.join(_REPO, 'workdir'))
RAW_DATA = _env('IERL_RAW_DATA', ROOT + '/raw_datasets')
RDE_CODE = _env('IERL_RDE_CODE', ROOT + '/RDE/2024-CVPR-RDE')
IRRA_CODE = _env('IERL_IRRA_CODE', ROOT + '/IRRA')
APTM_CODE = _env('IERL_APTM_CODE', ROOT + '/APTM')
RDE_RSTP_OURS = _env('IERL_RDE_RSTP_OURS', ROOT + '/runs/RSTPReid/20261128_111546_RDE_random_TAL+sr0.3_tau0.015_margin0.1_n0.0')
