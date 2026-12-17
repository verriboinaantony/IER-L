"""Save RDE features for one split in the format every ierl module reads (<model_dir>/<split>_features.pt):
text_feats, img_feats ([BGE, TSE] / sqrt(2)), text_pids, img_pids, src (index of each description's source photo),
cams (camera of each image), img_paths.

Needs the official RDE code (IERL_RDE_CODE). Run from inside that code folder:
  python <IER-L>/tools/extract_rde_features.py --model_dir <RDE model folder> --root_dir $IERL_ROOT/data --dataset RSTPReid
         --split val      (then --split test; ICFG-PEDES: test only)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RDE_CODE  # noqa: E402
_sys.path.insert(0, RDE_CODE)  # third-party base-model code (see README)
import argparse
import math
import os.path as op
import re

import torch
from torch.utils.data import DataLoader

from datasets.bases import ImageDataset, TextDataset
from datasets.build import __factory as DATASETS
from datasets.build import build_transforms
from model import build_model
from rde_encode import encode
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    p.add_argument('--weights', default='best.pth')
    p.add_argument('--batch_size', type=int, default=256)
    a = p.parse_args()

    args = load_train_configs(op.join(a.model_dir, 'configs.yaml'))
    args.training = False
    args.distributed = False
    ds = DATASETS[a.dataset](root=a.root_dir, verbose=False)
    annos = {'train': ds.train_annos, 'val': getattr(ds, 'val_annos', []), 'test': ds.test_annos}[a.split]

    img_paths, img_pids, cams, caps, cap_pids, src = [], [], [], [], [], []
    for k, anno in enumerate(annos):
        img_paths.append(op.join(ds.img_dir, (anno.get('img_path') or anno['file_path'])))
        img_pids.append(int(anno['id']))
        nm = op.basename((anno.get('img_path') or anno['file_path']))
        mc = re.search(r'_c(\d+)', nm) or re.match(r'\d+_\d+_(\d+)_', nm)
        cams.append(int(mc.group(1)) if mc else -1)
        for c in anno['captions']:
            caps.append(c)
            cap_pids.append(int(anno['id']))
            src.append(k)
    print(f'{a.split}: {len(img_paths)} photos, {len(caps)} descriptions, {len(set(img_pids))} persons', flush=True)

    tfm = build_transforms(img_size=args.img_size, is_train=False)
    img_loader = DataLoader(ImageDataset(img_pids, img_paths, tfm), batch_size=a.batch_size, shuffle=False,
                            num_workers=0)
    txt_loader = DataLoader(TextDataset(cap_pids, caps, text_length=args.text_length), batch_size=a.batch_size,
                            shuffle=False, num_workers=0)

    model = build_model(args, len(ds.train_id_container))
    Checkpointer(model).load(f=op.join(a.model_dir, a.weights))
    model = model.cuda()
    f = encode(model, img_loader, txt_loader)

    tf = torch.cat([f['tb'], f['tt']], 1) / math.sqrt(2)
    gf = torch.cat([f['ib'], f['it']], 1) / math.sqrt(2)
    out = {'text_feats': tf.half(), 'img_feats': gf.half(), 'text_pids': f['tid'], 'img_pids': f['iid'],
           'src': torch.tensor(src), 'cams': torch.tensor(cams), 'img_paths': img_paths, 'split': a.split}
    path = op.join(a.model_dir, f'{a.split}_features.pt')
    torch.save(out, path)
    print('saved', path)


if __name__ == '__main__':
    main()
