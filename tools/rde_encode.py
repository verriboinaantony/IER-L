"""Encode the test split with a trained RDE model and report its retrieval accuracy.

RDE's final score is (BGE similarity + TSE similarity) / 2; we store text and image features as
[BGE, TSE] / sqrt(2), so text_feats @ img_feats.T is exactly RDE's final score. encode() is used by
tools/extract_rde_features.py.

Needs the official RDE code (IERL_RDE_CODE). Run from inside that code folder:
  python <IER-L>/tools/rde_encode.py --model_dir <folder with configs.yaml and best.pth> --root_dir $IERL_ROOT/data
         --dataset RSTPReid
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RDE_CODE  # noqa: E402
_sys.path.insert(0, RDE_CODE)  # third-party base-model code (see README)
import argparse
import math
import os.path as op

import torch
import torch.nn.functional as F

from datasets import build_dataloader
from datasets.build import __factory as DATASETS
from model import build_model
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs
from utils.metrics import rank


@torch.no_grad()
def encode(model, img_loader, txt_loader):
    model.eval()
    out = {k: [] for k in ['tb', 'tt', 'ib', 'it', 'tid', 'iid']}
    for pid, cap in txt_loader:
        cap = cap.cuda()
        out['tb'].append(F.normalize(model.encode_text(cap), dim=1).cpu())
        out['tt'].append(F.normalize(model.encode_text_tse(cap), dim=1).cpu())
        out['tid'].append(pid.view(-1))
    for pid, img in img_loader:
        img = img.cuda()
        out['ib'].append(F.normalize(model.encode_image(img), dim=1).cpu())
        out['it'].append(F.normalize(model.encode_image_tse(img), dim=1).cpu())
        out['iid'].append(pid.view(-1))
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--weights', default='best.pth')
    a = p.parse_args()

    args = load_train_configs(op.join(a.model_dir, 'configs.yaml'))
    args.training = False
    args.distributed = False
    args.root_dir = a.root_dir
    args.dataset_name = a.dataset
    args.output_dir = a.model_dir
    args.num_workers = 0
    img_loader, txt_loader, num_classes = build_dataloader(args)
    model = build_model(args, num_classes)
    Checkpointer(model).load(f=op.join(a.model_dir, a.weights))
    model = model.cuda()

    f = encode(model, img_loader, txt_loader)
    print(f'text queries: {len(f["tid"])}   gallery images: {len(f["iid"])}')
    sims = {'BGE': f['tb'] @ f['ib'].t(), 'TSE': f['tt'] @ f['it'].t()}
    sims['BGE+TSE (RDE final)'] = (sims['BGE'] + sims['TSE']) / 2
    print('\n==================== RESULT (text -> image) ====================')
    for k, s in sims.items():
        cmc, mAP, mINP, _ = rank(similarity=s.cuda(), q_pids=f['tid'], g_pids=f['iid'], max_rank=10, get_mAP=True)
        cmc = cmc.cpu().numpy()
        print(f'{k:22s} Rank-1 {cmc[0]:.2f}  Rank-5 {cmc[4]:.2f}  Rank-10 {cmc[9]:.2f}  mAP {mAP.item():.2f}  mINP {mINP.item():.2f}')
    print('================================================================\n')

    ds = DATASETS[a.dataset](root=a.root_dir, verbose=False).test
    tf = torch.cat([f['tb'], f['tt']], 1) / math.sqrt(2)
    gf = torch.cat([f['ib'], f['it']], 1) / math.sqrt(2)
    torch.save({'text_feats': tf, 'img_feats': gf, 'text_pids': f['tid'], 'img_pids': f['iid'],
                'captions': ds['captions'], 'img_paths': ds['img_paths'], 'dataset': a.dataset, 'model': 'RDE'},
               op.join(a.model_dir, 'test_features.pt'))
    print('saved', op.join(a.model_dir, 'test_features.pt'))


if __name__ == '__main__':
    main()
