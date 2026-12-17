"""Train the identity encoder E_id (an image re-ID model; text is not used).

Starts from the image encoder (CLIP ViT-B/16) of a trained RDE model and fine-tunes it on the TRAINING split:
16 identities x 4 images per batch, batch-hard triplet loss + identity classification with label smoothing 0.1 through a
BN-neck, flip / pad-crop / random-erasing augmentation, AdamW (5e-6 backbone, 5e-4 head), one-cycle schedule, 12 epochs.
Keeps the epoch with the best validation neighbour purity@4; on ICFG-PEDES (no validation split) the last epoch.
Saves reid_sorter_head_and_visual.pt and the image embeddings val_sorter_emb.pt / test_sorter_emb.pt in --out_dir
(same image order as the base model's feature files).

Needs the official RDE code (IERL_RDE_CODE). Run from inside that code folder (its relative paths are used),
once per dataset and seed, e.g.:
  python <IER-L>/tools/train_identity_encoder.py --model_dir $IERL_RDE_RSTP_OURS --dataset RSTPReid --seed 0
         --out_dir $IERL_ROOT/runs/RSTPReid/reid_sorter
The paper uses our RSTPReid RDE run (IERL_RDE_RSTP_OURS) as --model_dir on RSTPReid and CUHK-PEDES, and the released
ICFG-PEDES RDE ($IERL_ROOT/rde_models/rde_icfg) on ICFG-PEDES.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RDE_CODE, ROOT  # noqa: E402
_sys.path.insert(0, RDE_CODE)  # third-party base-model code (see README)
import argparse
import os
import os.path as op
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets.build import __factory as DATASETS
from datasets.build import build_transforms
from model import build_model
from ierl.common import batch_hard_triplet, sorting_quality
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs


class Photos(Dataset):
    def __init__(self, items, tfm):
        self.items, self.tfm = items, tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, pid, cam = self.items[i]
        return self.tfm(Image.open(path).convert('RGB')), pid, cam


def pk_batches(items, P, K):
    by_id = {}
    for i, (_, pid, _) in enumerate(items):
        by_id.setdefault(pid, []).append(i)
    ids = list(by_id)
    random.shuffle(ids)
    batches = []
    for s in range(0, len(ids) - P + 1, P):
        b = []
        for pid in ids[s:s + P]:
            pool = by_id[pid]
            b += random.sample(pool, K) if len(pool) >= K else random.choices(pool, k=K)
        batches.append(b)
    return batches


class ReID(nn.Module):
    def __init__(self, rde, n_ids):
        super().__init__()
        self.backbone = rde.base_model
        d = rde.base_model.visual.proj.shape[1] if hasattr(rde.base_model.visual, 'proj') else 512
        self.bn = nn.BatchNorm1d(d)
        self.bn.bias.requires_grad_(False)
        self.cls = nn.Linear(d, n_ids, bias=False)

    def forward(self, x):
        tok, _ = self.backbone.encode_image(x)
        f = tok[:, 0, :].float()
        return f, self.cls(self.bn(f))

    @torch.no_grad()
    def embed(self, loader):
        self.eval()
        out = []
        for img, _, _ in loader:
            with torch.autocast('cuda', dtype=torch.float16):
                tok, _ = self.backbone.encode_image(img.cuda())
            out.append(F.normalize(self.bn(tok[:, 0, :].float()), dim=1))
        return torch.cat(out)


def items_of(ds, annos):
    out = []
    for anno in annos:
        nm = op.basename((anno.get('img_path') or anno['file_path']))
        mc = re.search(r'_c(\d+)', nm) or re.match(r'\d+_\d+_(\d+)_', nm)
        out.append((op.join(ds.img_dir, (anno.get('img_path') or anno['file_path'])), int(anno['id']), int(mc.group(1)) if mc else -1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--dataset', default='RSTPReid', help='RSTPReid, CUHK-PEDES or ICFG-PEDES (without a validation split the last epoch is kept)')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--P', type=int, default=16)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--head_lr', type=float, default=5e-4)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)

    args = load_train_configs(op.join(a.model_dir, 'configs.yaml'))
    args.training = False
    ds = DATASETS[a.dataset](root=a.root_dir, verbose=False)
    val_annos = getattr(ds, 'val_annos', [])
    print(f'dataset {a.dataset}: train {len(ds.train_annos)} / val {len(val_annos)} / test {len(ds.test_annos)} photos',
          flush=True)
    no_val = len(val_annos) == 0
    if no_val:
        print('no validation split -> no checkpoint picking: train all epochs, keep the LAST epoch', flush=True)
    tr_items, va_items, te_items = items_of(ds, ds.train_annos), items_of(ds, val_annos), items_of(ds, ds.test_annos)
    pids = sorted({x[1] for x in tr_items})
    pid2i = {q: i for i, q in enumerate(pids)}
    tr_items = [(pth, pid2i[q], c) for pth, q, c in tr_items]

    rde = build_model(args, len(ds.train_id_container))
    Checkpointer(rde).load(f=op.join(a.model_dir, 'best.pth'))
    rde = rde.float()                       # RDE keeps CLIP in fp16; train in fp32 + mixed precision
    model = ReID(rde, len(pids)).cuda()
    for n, prm in model.named_parameters():
        prm.requires_grad_(n.startswith('backbone.visual') or n.startswith('bn') or n.startswith('cls'))
    model.bn.bias.requires_grad_(False)

    tf_tr = build_transforms(img_size=args.img_size, aug=True, is_train=True)
    tf_te = build_transforms(img_size=args.img_size, is_train=False)
    tr_ds = Photos(tr_items, tf_tr)
    va_ld = DataLoader(Photos(va_items, tf_te), batch_size=128, num_workers=0)
    te_ld = DataLoader(Photos(te_items, tf_te), batch_size=128, num_workers=0)
    va_pid = torch.tensor([x[1] for x in va_items]).cuda()
    va_cam = torch.tensor([x[2] for x in va_items]).cuda()

    back = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith('backbone')]
    head = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith('backbone')]
    opt = torch.optim.AdamW([{'params': back, 'lr': a.lr}, {'params': head, 'lr': a.head_lr}], weight_decay=1e-4)
    n_steps = a.epochs * (len(pids) // a.P)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.head_lr], total_steps=n_steps, pct_start=0.08)
    scaler = torch.cuda.amp.GradScaler()

    if not no_val:
        q0 = sorting_quality(model.embed(va_ld), va_pid, va_cam)
        print('before training : ' + '  '.join(f'{k} {v:5.1f}' for k, v in q0.items()), flush=True)
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for bi, idx in enumerate(pk_batches(tr_items, a.P, a.K)):
            batch = [tr_ds[i] for i in idx]
            img = torch.stack([b[0] for b in batch]).cuda()
            y = torch.tensor([b[1] for b in batch]).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                f, logit = model(img)
            loss = batch_hard_triplet(f.float(), y) + F.cross_entropy(logit.float(), y, label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            if bi % 50 == 0:
                print(f'  epoch {ep} batch {bi} loss {tot / n:.3f}', flush=True)
        if no_val:
            print(f'epoch {ep:2d} done', flush=True)
            if ep < a.epochs:
                continue
            q = {'purity@4': 0.0}
        else:
            q = sorting_quality(model.embed(va_ld), va_pid, va_cam)
            print(f'epoch {ep:2d} : ' + '  '.join(f'{k} {v:5.1f}' for k, v in q.items()), flush=True)
        if q['purity@4'] > best:
            best = q['purity@4']
            if not no_val:
                torch.save(model.embed(va_ld).half().cpu(), op.join(a.out_dir, 'val_sorter_emb.pt'))
            torch.save(model.embed(te_ld).half().cpu(), op.join(a.out_dir, 'test_sorter_emb.pt'))
            torch.save({k: v for k, v in model.state_dict().items() if not k.startswith('backbone.transformer')},
                       op.join(a.out_dir, 'reid_sorter_head_and_visual.pt'))
            print(f'  saved embeddings (best purity@4 so far: {best:.1f})', flush=True)
    print('done.' if no_val else f'done. best purity@4 on val: {best}')


if __name__ == '__main__':
    main()
