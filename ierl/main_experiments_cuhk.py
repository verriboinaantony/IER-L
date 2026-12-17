"""ierl/main_experiments.py on CUHK-PEDES (settings chosen on the CUHK-PEDES validation split).

CUHK-PEDES file names do not always contain a camera number; such images get their own camera id, so
"source camera removed" equals "source removed" for them. Section titles in the report say "RSTPReid" because the
report code is shared; all numbers are CUHK-PEDES. Run after ierl.model has been run on CUHK-PEDES.

Run from the repository root: python -m ierl.main_experiments_cuhk     Output: <runs>/CUHK-PEDES/final_all.txt
"""
from ierl.paths import ROOT  # noqa: E402
import sys

import torch

from ierl import common

_orig_load = common.load


def load_cuhk(model_dir, split, root_dir):
    d = _orig_load(model_dir, split, root_dir)
    cam = d['cam'].clone()
    unknown = cam < 0
    if unknown.any():
        cam[unknown] = -1 - torch.arange(int(unknown.sum()), device=cam.device)   # unique id per unknown photo
        d['cam'] = cam
    return d


common.load = load_cuhk
from ierl import main_experiments  # noqa: E402  (imported after the patch on purpose)

main_experiments.load = load_cuhk

C = (ROOT + '/runs/CUHK-PEDES')
if len(sys.argv) == 1:
    sys.argv += ['--matchers', ('IRRA=' + ROOT + '/irra_cuhk_model'), ('RDE=' + ROOT + '/rde_models/rde_cuhk'),
                 '--sorters', C + '/reid_sorter', C + '/reid_sorter_seed1', C + '/reid_sorter_seed2',
                 '--ierl_dir', C + '/learned_ier', '--skip_icfg', '1', '--out', C + '/final_all.txt']
print('NOTE: section titles below say "RSTPReid" because the report code is shared; all numbers are CUHK-PEDES.',
      flush=True)
main_experiments.main()
