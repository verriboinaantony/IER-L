"""Score helpers shared by all re-rankers.

  scores_of()       base-model score matrix (text features @ image features) of a loaded split
  load_aptm()       APTM scores and metadata saved by tools/extract_aptm_scores.py
  neighbours(), pile_scores()
                    neighbour lists rebuilt for every description on the images that are present in its gallery,
                    so a removed image never contributes evidence
  per_query(), sign_test_p(), significance()
                    per-description results and paired significance tests (sign test, bootstrap)

Image-image similarity comes from the identity encoder (--emb_dir: val_sorter_emb.pt / test_sorter_emb.pt written by
tools/train_identity_encoder.py) or from a small identity head (--head, see ierl/common.py).
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import itertools
import math
import os.path as op

import torch
import torch.nn.functional as F

from ierl.common import Sorter, evaluate, load, protocols


@torch.no_grad()
def neighbours(valid, L, k):
    pres = valid[:, L]
    take = pres & (pres.long().cumsum(-1) <= k)
    order = torch.argsort((~take).float(), dim=-1, stable=True)[..., :k]
    return torch.gather(L.expand(valid.shape[0], -1, -1), 2, order)


@torch.no_grad()
def pile_scores(sim, valid, S, L, rule, k, alpha, p, bs=250):
    out = torch.empty_like(sim)
    G = sim.shape[1]
    ar = torch.arange(G, device=sim.device).view(1, -1, 1)
    for b in range(0, sim.shape[0], bs):
        v, sb = valid[b:b + bs], sim[b:b + bs]
        nb = neighbours(v, L, k)                                         # [B,G,k]
        sn = torch.gather(sb[:, None, :].expand(-1, G, -1), 2, nb)      # text scores of neighbours
        ss = S[ar.expand(nb.shape[0], -1, k), nb]                       # identity similarity g <-> neighbour
        if rule == 'mean':
            agg = sn.mean(-1)
        elif rule == 'thr':
            m = (ss > p).float()
            agg = torch.where(m.sum(-1) > 0, (sn * m).sum(-1) / m.sum(-1).clamp(min=1), sb)
        else:                                                           # wmean
            agg = ((ss / p).softmax(-1) * sn).sum(-1)
        out[b:b + bs] = sb + alpha * agg
    return out


def per_query(sim, match, valid):
    """per-description Rank-1 hit (0/1) and average precision."""
    s = sim.masked_fill(~valid, -1e9)
    order = s.argsort(1, descending=True)
    m = torch.gather(match & valid, 1, order).float()
    pos = m.sum(1)
    prec = m.cumsum(1) / torch.arange(1, m.shape[1] + 1, device=m.device)
    return m[:, 0], (prec * m).sum(1) / pos.clamp(min=1)


def sign_test_p(fixed, broken):
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def significance(d, S, setting, n_boot=2000, extra=8):
    """is the method better than the plain base model on the SAME descriptions?
    Rank-1: sign test on descriptions fixed vs broken.  mAP: paired bootstrap 95% interval of the difference."""
    match, keep, protos = protocols(d)
    sim = scores_of(d)
    S2 = S.clone()
    S2.fill_diagonal_(-2)
    L = S2.topk(4 + extra, 1).indices
    g = torch.Generator(device=sim.device).manual_seed(0)
    for pn, v in protos.items():
        s1 = pile_scores(sim, v, S, L, *setting)
        h0, a0 = per_query(sim[keep], match[keep], v[keep])
        h1, a1 = per_query(s1[keep], match[keep], v[keep])
        fixed = int(((h1 == 1) & (h0 == 0)).sum())
        broken = int(((h1 == 0) & (h0 == 1)).sum())
        diff = a1 - a0
        idx = torch.randint(0, len(diff), (n_boot, len(diff)), generator=g, device=diff.device)
        boots = diff[idx].mean(1) * 100
        lo, hi = boots.quantile(0.025).item(), boots.quantile(0.975).item()
        p = sign_test_p(fixed, broken)
        verdict = ('(NOT significant)' if p >= 0.05 else
                   '(significantly better)' if fixed > broken else '(significantly WORSE)')
        print(f'  {pn:22s} Rank-1: {fixed:3d} descriptions fixed, {broken:3d} broken  -> sign-test p = {p:.3f} '
              f'{verdict} | mAP gain 95% interval [{lo:+.2f}, {hi:+.2f}] '
              f'{"(significantly better)" if lo > 0 else "(significantly WORSE)" if hi < 0 else "(NOT significant)"}',
              flush=True)


def scores_of(d):
    return d['sim'] if 'sim' in d else d['t'] @ d['g'].t()


def load_aptm(aptm_dir, split):
    tag = '_val' if split == 'val' else ''
    meta = torch.load(op.join(aptm_dir, f'aptm_meta{tag}.pt'), weights_only=False)
    sim = torch.load(op.join(aptm_dir, f'sim_aptm_final{tag}.pt'), weights_only=False).float().cuda()
    return {'sim': sim, 'tp': meta['q_pids'].long().cuda(), 'gp': meta['g_pids'].long().cuda(),
            'src': meta['src'].long().cuda(), 'cam': meta['cams'].long().cuda(),
            'names': [op.basename(n) for n in meta['images']]}


def annos_names(root_dir, split):
    from datasets.build import __factory as DATASETS
    ds = DATASETS['RSTPReid'](root=root_dir, verbose=False)
    return [op.basename(x['img_path']) for x in (ds.val_annos if split == 'val' else ds.test_annos)]


def run(d, S, settings, extra=8):
    match, keep, protos = protocols(d)
    sim = scores_of(d)
    S2 = S.clone()
    S2.fill_diagonal_(-2)
    L = S2.topk(4 + extra, 1).indices
    res = {}
    for st in settings:
        row = []
        for pn, v in protos.items():
            s = sim if st[0] == 'plain' else pile_scores(sim, v, S, L, *st)
            row.append(evaluate(s[keep], match[keep], v[keep]))
        res[st] = row
    return res


def show(res, title):
    b = res[('plain', 0, 0, 0)]
    for key, row in res.items():
        name = 'plain matcher' if key[0] == 'plain' else f'{key[0]} k={key[1]} a={key[2]} p={key[3]}'
        print(f'  {title} {name:30s} ' + '  '.join(
            f'R1 {r[0]:5.2f} ({r[0]-bb[0]:+.2f}) mAP {r[1]:5.2f} ({r[1]-bb[1]:+.2f})' for r, bb in zip(row, b)),
            flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', default='', help='base-model folder with val/test_features.pt (RDE, IRRA)')
    p.add_argument('--aptm_dir', default='', help='APTM folder with sim_aptm_final(_val).pt and aptm_meta(_val).pt')
    p.add_argument('--head', default='')
    p.add_argument('--emb_dir', default='')
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args()

    if a.aptm_dir:
        va, te = load_aptm(a.aptm_dir, 'val'), load_aptm(a.aptm_dir, 'test')
    else:
        va, te = load(a.model_dir, 'val', a.root_dir), load(a.model_dir, 'test', a.root_dir)
    if a.aptm_dir and not a.emb_dir:
        raise SystemExit('APTM needs --emb_dir (the full re-ID sorter)')
    if a.head:
        h = Sorter(va['g'].shape[1], torch.load(a.head, weights_only=False)['cls.weight'].shape[0]).cuda()
        h.load_state_dict(torch.load(a.head, weights_only=False))
        ev, et = h.embed(va['g']), h.embed(te['g'])
        src = 'small sorter head'
    elif a.emb_dir:
        ev = F.normalize(torch.load(op.join(a.emb_dir, 'val_sorter_emb.pt'), weights_only=False).float().cuda(), dim=1)
        et = F.normalize(torch.load(op.join(a.emb_dir, 'test_sorter_emb.pt'), weights_only=False).float().cuda(), dim=1)
        src = 'full re-ID sorter'
        if a.aptm_dir:                       # put identity-encoder embeddings in APTM's photo order (match by file name)
            for d, split in ((va, 'val'), (te, 'test')):
                pos = {n: i for i, n in enumerate(annos_names(a.root_dir, split))}
                miss = [n for n in d['names'] if n not in pos]
                if miss or len(pos) != len(d['names']):
                    raise SystemExit(f'{split}: APTM photos and RSTPReid photos do not match '
                                     f'({len(miss)} APTM names not found, e.g. {miss[:3]})')
                perm = torch.tensor([pos[n] for n in d['names']], device='cuda')
                if split == 'val':
                    ev = ev[perm]
                else:
                    et = et[perm]
            print('  sorter embeddings re-ordered to APTM photo order (matched by file name)')
    else:
        ev, et = va['g'], te['g']
        src = 'raw matcher photo features'
    Sv, St = ev @ ev.t(), et @ et.t()
    # thresholds as quantiles of each photo's nearest-neighbour similarity on VAL (scale-free)
    nn1 = Sv.clone().fill_diagonal_(-2).max(1).values
    taus = [round(nn1.quantile(q).item(), 3) for q in (0.25, 0.5, 0.75)]
    print(f'photo similarity from: {src};  thr values tried (25/50/75% of nearest-neighbour sim): {taus}')

    settings = [('plain', 0, 0, 0)]
    settings += [('mean', k, al, 0) for k, al in itertools.product((2, 3, 4), (0.3, 0.5, 0.7))]
    settings += [('thr', k, al, t) for k, al, t in itertools.product((2, 4), (0.5, 0.7, 1.0), taus)]
    settings += [('wmean', 4, al, T) for al, T in itertools.product((0.5, 0.7, 1.0), (0.02, 0.05, 0.1))]
    rv = run(va, Sv, settings)
    if a.verbose:
        show(rv, 'val ')
    score = lambda row: row[0][0] + row[1][0] + row[2][0] + 0.5 * (row[0][1] + row[1][1] + row[2][1])
    print('\nbest per rule on VAL:  columns standard | source removed | source CAMERA removed')
    best = {}
    for rule in ('mean', 'thr', 'wmean'):
        keys = [k for k in rv if k[0] == rule]
        bk = max(keys, key=lambda k: score(rv[k]))
        best[rule] = bk
        show({('plain', 0, 0, 0): rv[('plain', 0, 0, 0)], bk: rv[bk]}, 'val ')
    overall = max(best.values(), key=lambda k: score(rv[k]))
    print(f'\n=========== FINAL on TEST (rules and settings chosen on VAL; overall best = {overall}) ===========')
    rt = run(te, St, [('plain', 0, 0, 0)] + list(best.values()))
    show(rt, 'test')
    print(f'\n=========== IS IT REAL? (test, overall best rule {overall} vs plain matcher) ===========')
    significance(te, St, overall)


if __name__ == '__main__':
    main()
