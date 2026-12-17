"""Save IRRA features for the validation and test splits in the same format as tools/extract_rde_features.py
(<model_dir>/val_features.pt and test_features.pt, with the source index and camera of every image).

Needs the official IRRA code (IERL_IRRA_CODE). Run from inside that code folder:
  python <IER-L>/tools/extract_irra_features.py --model_dir <IRRA model folder> --root_dir $IERL_ROOT/data --dataset RSTPReid
ICFG-PEDES has no validation split: add --split test there.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import IRRA_CODE  # noqa: E402
_sys.path.insert(0, IRRA_CODE)  # third-party base-model code (see README)
import argparse
import os.path as op
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.bases import ImageDataset, TextDataset
from datasets.build import __factory as DATASETS
from datasets.build import build_transforms
from model import build_model
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--dataset', default='RSTPReid')
    p.add_argument('--split', default='both', choices=['val', 'test', 'both'])
    p.add_argument('--batch_size', type=int, default=256)
    a = p.parse_args()

    args = load_train_configs(op.join(a.model_dir, 'configs.yaml'))
    args.training = False
    args.distributed = False
    ds = DATASETS[a.dataset](root=a.root_dir, verbose=False)
    model = build_model(args, num_classes=len(ds.train_id_container))
    Checkpointer(model).load(f=op.join(a.model_dir, 'best.pth'))
    model = model.cuda().eval()
    for split in (['val', 'test'] if a.split == 'both' else [a.split]):
        save_split(model, args, ds, split, a)


@torch.no_grad()
def save_split(model, args, ds, split, a):
    annos = {'val': getattr(ds, 'val_annos', []), 'test': ds.test_annos}[split]
    img_paths, img_pids, cams, caps, cap_pids, src = [], [], [], [], [], []
    for k, anno in enumerate(annos):
        img_paths.append(op.join(ds.img_dir, (anno.get('img_path') or anno['file_path'])))
        img_pids.append(int(anno['id']))
        nm = op.basename((anno.get('img_path') or anno['file_path']))
        mc = re.search(r'_c(\d+)', nm) or re.match(r'\d+_\d+_(\d+)_', nm)
        cams.append(int(mc.group(1)) if mc else -1)
        for c in anno['captions']:
            caps.append(c); cap_pids.append(int(anno['id'])); src.append(k)
    print(f'{split}: {len(img_paths)} photos, {len(caps)} descriptions')

    tfm = build_transforms(img_size=args.img_size, is_train=False)
    img_loader = DataLoader(ImageDataset(img_pids, img_paths, tfm), batch_size=a.batch_size, num_workers=0)
    txt_loader = DataLoader(TextDataset(cap_pids, caps, text_length=args.text_length), batch_size=a.batch_size,
                            num_workers=0)
    qf, gf, qid, gid = [], [], [], []
    for pid, cap in txt_loader:
        qf.append(F.normalize(model.encode_text(cap.cuda()).float(), dim=1).cpu()); qid.append(pid.view(-1))
    for pid, img in img_loader:
        gf.append(F.normalize(model.encode_image(img.cuda()).float(), dim=1).cpu()); gid.append(pid.view(-1))
    out = {'text_feats': torch.cat(qf).half(), 'img_feats': torch.cat(gf).half(), 'text_pids': torch.cat(qid),
           'img_pids': torch.cat(gid), 'src': torch.tensor(src), 'cams': torch.tensor(cams), 'img_paths': img_paths}
    path = op.join(a.model_dir, f'{split}_features.pt')
    torch.save(out, path)
    sim = out['text_feats'].float() @ out['img_feats'].float().t()
    r1 = (out['img_pids'][sim.argmax(1)] == out['text_pids']).float().mean().item() * 100
    print(f'saved {path}   (quick check: {split} Rank-1 = {r1:.2f})')


if __name__ == '__main__':
    main()
