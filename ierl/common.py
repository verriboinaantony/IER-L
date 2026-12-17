"""Shared basics: feature files, evaluation protocols, metrics and re-ID losses.

  load()            reads a base model's saved features (<model_dir>/<split>_features.pt: text and image features,
                    person ids, the source photo of every description, cameras) and the split's annotations
  protocols()       builds the galleries of the paper: official (all images), source removed (each description's
                    source photo hidden), source camera removed; plus the descriptions kept for each test
  evaluate()        Rank-k and mAP for a score matrix under a protocol
  batch_hard_triplet(), pk_batch(), sorting_quality()
                    image re-ID training losses / sampling and the neighbour-purity check used by
                    tools/train_identity_encoder.py
  Sorter            a small identity head on frozen base-model image features (an early variant, kept because
                    other modules can load it with --head)

Run as a script it trains that small head and prints its neighbour purity (Run from the repository root: python -m ierl.common --model_dir DIR).
Terminology in the code: "sorter" = identity encoder E_id; "matcher" = base model.
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import os.path as op
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


def load(model_dir, split, root_dir):
    s = torch.load(op.join(model_dir, f'{split}_features.pt'), weights_only=False)
    if 'src' not in s:
        from datasets.build import __factory as DATASETS
        ds = DATASETS['RSTPReid'](root=root_dir, verbose=False)
        src, cams = [], []
        for k, anno in enumerate(ds.test_annos):
            mc = re.search(r'_c(\d+)', op.basename(anno['img_path']))
            cams.append(int(mc.group(1)) if mc else -1)
            src += [k] * len(anno['captions'])
        s['src'], s['cams'] = torch.tensor(src), torch.tensor(cams)
    return {'t': F.normalize(s['text_feats'].float(), dim=1).cuda(), 'g': F.normalize(s['img_feats'].float(), dim=1).cuda(),
            'tp': s['text_pids'].long().cuda(), 'gp': s['img_pids'].long().cuda(), 'src': s['src'].long().cuda(),
            'cam': s['cams'].long().cuda()}


# ----------------------------------------------------------------------------- identity encoder
class Sorter(nn.Module):
    def __init__(self, din, n_ids, d=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(1024, d))
        self.skip = nn.Linear(din, d, bias=False)
        self.bn = nn.BatchNorm1d(d)
        self.cls = nn.Linear(d, n_ids, bias=False)

    def forward(self, x):
        f = self.net(x) + self.skip(x)
        return f, self.cls(self.bn(f))

    @torch.no_grad()
    def embed(self, x):
        self.eval()
        return F.normalize(self.forward(x)[0], dim=1)


def batch_hard_triplet(f, y, margin=0.3):
    f = F.normalize(f, dim=1)
    d = 2 - 2 * f @ f.t()
    same = y.view(-1, 1) == y.view(1, -1)
    hardest_pos = (d * same).max(1).values
    hardest_neg = d.masked_fill(same, 1e4).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def pk_batch(by_id, ids, P, K):
    chosen = ids[torch.randperm(len(ids))[:P]]
    idx = []
    for c in chosen.tolist():
        pool = by_id[c]
        pick = pool[torch.randperm(len(pool))[:K]] if len(pool) >= K else pool[torch.randint(len(pool), (K,))]
        idx.append(pick)
    return torch.cat(idx)


# ----------------------------------------------------------------------------- checks
@torch.no_grad()
def sorting_quality(emb, pid, cam):
    S = emb @ emb.t()
    S.fill_diagonal_(-2)
    same = pid.view(-1, 1) == pid.view(1, -1)
    eye = torch.eye(len(pid), dtype=torch.bool, device=pid.device)
    out = {}
    for k in (2, 4):
        nn_ = S.topk(k, 1).indices
        out[f'purity@{k}'] = 100 * same[torch.arange(len(pid)).view(-1, 1), nn_].float().mean().item()
    # photo->photo cross-camera retrieval (same person + same camera = ignored, like Market-1501)
    junk = same & (cam.view(-1, 1) == cam.view(1, -1))
    s2 = S.masked_fill(junk | eye, -1e9)
    order = s2.argsort(1, descending=True)
    m = torch.gather(same & ~junk, 1, order).float()
    pos = m.sum(1)
    ok = pos > 0
    prec = m.cumsum(1) / torch.arange(1, m.shape[1] + 1, device=m.device)
    out['xcam R1'] = 100 * m[:, 0][ok].mean().item()
    out['xcam mAP'] = 100 * ((prec * m).sum(1) / pos.clamp(min=1))[ok].mean().item()
    return out


def protocols(d):
    Q, G = len(d['tp']), len(d['gp'])
    match = d['tp'].view(-1, 1) == d['gp'].view(1, -1)
    is_src = torch.zeros(Q, G, dtype=torch.bool, device=match.device)
    is_src[torch.arange(Q), d['src']] = True
    same_cam = d['cam'].view(1, -1) == d['cam'][d['src']].view(-1, 1)
    keep = (match & ~same_cam).any(1)
    return match, keep, {'standard': torch.ones_like(match), 'source removed': ~is_src,
                         'source CAMERA removed': ~(match & same_cam)}


def evaluate(sim, match, valid):
    s = sim.masked_fill(~valid, -1e9)
    order = s.argsort(1, descending=True)
    m = torch.gather(match & valid, 1, order).float()
    pos = m.sum(1)
    ok = pos > 0
    prec = m.cumsum(1) / torch.arange(1, m.shape[1] + 1, device=m.device)
    return 100 * m[:, 0][ok].mean().item(), 100 * ((prec * m).sum(1) / pos.clamp(min=1))[ok].mean().item()


@torch.no_grad()
def pile_scores(sim, valid, emb, k, alpha, extra=8, bs=250):
    """leak-free: neighbours of each photo chosen among the photos PRESENT for each description."""
    S = emb @ emb.t()
    S.fill_diagonal_(-2)
    L = S.topk(k + extra, 1).indices                              # [G, k+extra]
    out = torch.empty_like(sim)
    for b in range(0, sim.shape[0], bs):
        v = valid[b:b + bs]
        pres = v[:, L]                                             # [B,G,k+extra]
        take = pres & (pres.long().cumsum(-1) <= k)
        order = torch.argsort((~take).float(), dim=-1, stable=True)[..., :k]
        nb = torch.gather(L.expand(v.shape[0], -1, -1), 2, order)  # [B,G,k]
        sb = sim[b:b + bs]
        sn = torch.gather(sb[:, None, :].expand(-1, sb.shape[1], -1), 2, nb)
        out[b:b + bs] = sb + alpha * sn.mean(-1)
    return out


def table(d, emb, settings, title):
    match, keep, protos = protocols(d)
    sim = d['t'] @ d['g'].t()
    res = {}
    for (k, alpha) in settings:
        row = []
        for pn, v in protos.items():
            s = sim if alpha == 0 else pile_scores(sim, v, emb, k, alpha)
            row.append(evaluate(s[keep], match[keep], v[keep]))
        res[(k, alpha)] = row
    return res


def show(res, title, base_key=(0, 0)):
    b = res[base_key]
    for key, row in res.items():
        name = 'plain matcher' if key == base_key else f'piles k={key[0]} alpha={key[1]}'
        print(f'  {title} {name:24s} ' + '  '.join(
            f'R1 {r[0]:5.2f} ({r[0]-bb[0]:+.2f}) mAP {r[1]:5.2f} ({r[1]-bb[1]:+.2f})' for r, bb in zip(row, b)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--iters', type=int, default=4000)
    p.add_argument('--P', type=int, default=64)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    tr, va, te = (load(a.model_dir, s, a.root_dir) for s in ('train', 'val', 'test'))
    ids = tr['gp'].unique()
    remap = torch.full((int(ids.max()) + 1,), -1, dtype=torch.long, device='cuda')
    remap[ids] = torch.arange(len(ids), device='cuda')
    y_all = remap[tr['gp']]
    by_id = {int(c): torch.nonzero(tr['gp'] == c).view(-1) for c in ids.tolist()}
    ids_cpu = ids.cpu()

    print('sorting quality on VAL (columns: purity@2, purity@4, photo->photo cross-camera R1 / mAP)')
    q0 = sorting_quality(va['g'], va['gp'], va['cam'])
    print('  raw matcher features : ' + '  '.join(f'{k} {v:5.1f}' for k, v in q0.items()), flush=True)

    model = Sorter(tr['g'].shape[1], len(ids)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1)
    best, best_state = -1, None
    for it in range(1, a.iters + 1):
        model.train()
        idx = pk_batch(by_id, ids_cpu, a.P, a.K).cuda()
        x = tr['g'][idx] + 0.02 * torch.randn_like(tr['g'][idx])
        f, logit = model(x)
        loss = batch_hard_triplet(f, y_all[idx]) + F.cross_entropy(logit, y_all[idx], label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0:
            q = sorting_quality(model.embed(va['g']), va['gp'], va['cam'])
            print(f'  iter {it:5d} loss {loss.item():.3f} : ' + '  '.join(f'{k} {v:5.1f}' for k, v in q.items()),
                  flush=True)
            if q['purity@4'] > best:
                best, best_state = q['purity@4'], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    emb_va, emb_te = model.embed(va['g']), model.embed(te['g'])
    print('  BEST sorter          : ' + '  '.join(f'{k} {v:5.1f}' for k, v in
                                                 sorting_quality(emb_va, va['gp'], va['cam']).items()))
    torch.save(best_state, op.join(a.model_dir, f'sorter_head_seed{a.seed}.pt'))

    settings = [(0, 0)] + [(k, al) for k in (2, 4) for al in (0.3, 0.5, 0.7, 1.0)]
    print('\nPILE JUDGING, leak-free.   columns: standard | source removed | source CAMERA removed  (change vs plain)')
    print('-- piles from RAW matcher features (VAL)')
    show(table(va, va['g'], settings, 'val'), 'val ')
    print('-- piles from the NEW SORTER (VAL)')
    rv = table(va, emb_va, settings, 'val')
    show(rv, 'val ')
    score = lambda row: row[0][0] + row[1][0] + row[2][0] + 0.5 * (row[0][1] + row[1][1] + row[2][1])
    best_key = max((k for k in rv if k != (0, 0)), key=lambda k: score(rv[k]))
    print(f'\n=========== FINAL (setting chosen on VAL: k={best_key[0]} alpha={best_key[1]}) ===========')
    show({(0, 0): rv[(0, 0)], best_key: rv[best_key]}, 'val ')
    rt_raw = table(te, te['g'], [(0, 0), best_key], 'test')
    rt = table(te, emb_te, [(0, 0), best_key], 'test')
    print('  test, piles from RAW features:')
    show(rt_raw, 'test')
    print('  test, piles from NEW SORTER:')
    show(rt, 'test')


if __name__ == '__main__':
    main()
