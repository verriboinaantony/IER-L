"""Fixed-weight identity evidence re-ranking on ICFG-PEDES with settings carried over from RSTPReid.

ICFG-PEDES has no validation split, so nothing is tuned on it: settings_from() reads the RSTPReid settings written by
ierl/fixed_ier.py, and scores() evaluates the 19,848 x 19,848 gallery in chunks of descriptions.

Run from the repository root: python -m ierl.icfg_fixed --matchers IRRA=$IERL_ROOT/irra_icfg_model RDE=$IERL_ROOT/rde_models/rde_icfg
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import ast
import math
import os.path as op
import re

import torch
import torch.nn.functional as F

from ierl.baselines import qe_scores
from ierl.scoring import per_query, pile_scores, sign_test_p

DEV = 'cuda'
LABEL = {'plain': 'plain matcher', 'ours': '+ photo side only', 'qe': '+ description side only',
         'both': '+ both (OURS + QE)'}
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def settings_from(path):
    """base model -> chosen settings of the FIRST identity encoder in an RSTPReid final_tables.txt"""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r'#+ (\S+) #+', line.strip())
        if m:
            cur = m.group(1)
        elif cur and cur not in out and 'settings chosen on VAL' in line:
            got = {}
            for key in ('ours', 'qe', 'both'):
                mm = re.search(key + r'=(\([^)]*\))', line)
                got[key] = ast.literal_eval(mm.group(1))
            out[cur] = got
    return out


def scores(name, st, sim, v, S, L):
    if name == 'plain':
        return sim
    if name == 'ours':
        return pile_scores(sim, v, S, L, *st)
    if name == 'qe':
        return qe_scores(sim, v, S, *st)
    k, al, T, kq, be, Tq = st
    return pile_scores(sim, v, S, L, 'wmean', k, al, T) + (qe_scores(sim, v, S, kq, be, Tq) - sim)


@torch.no_grad()
def run(mname, model_dir, sorter_dir, st, chunk):
    f = torch.load(op.join(model_dir, 'test_features.pt'), weights_only=False)
    t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
    g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
    tp, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
    src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
    e = F.normalize(torch.load(op.join(sorter_dir, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
    G, Q = g.shape[0], t.shape[0]
    assert e.shape[0] == G, f'sorter has {e.shape[0]} photos, matcher has {G}: different photo lists'
    S = e @ e.t()                                                   # photo-photo similarity (diagonal = 1)
    L = torch.empty(G, 12, dtype=torch.long, device=DEV)            # 4 look-alikes + 8 spare, self excluded
    for r in range(0, G, 2048):
        s = S[r:r + 2048].clone()
        s[torch.arange(s.shape[0]), torch.arange(r, r + s.shape[0])] = -2
        L[r:r + 2048] = s.topk(12, 1).indices
    say(f'\n######## {mname} on ICFG-PEDES: {Q} descriptions x {G} photos; cameras known for '
        f'{(cam >= 0).float().mean().item() * 100:.0f}% of photos')
    say('  settings (chosen on RSTPReid val, NOT tuned on ICFG): ' + '  '.join(f'{k}={v}' for k, v in st.items()))
    res = {(k, p): ([], []) for k in LABEL for p in ('standard', 'source removed', 'source CAMERA removed')}
    keep_all = []
    for b in range(0, Q, chunk):
        sim = t[b:b + chunk] @ g.t()
        n = sim.shape[0]
        match = tp[b:b + chunk].view(-1, 1) == gp.view(1, -1)
        is_src = torch.zeros_like(match)
        is_src[torch.arange(n), src[b:b + chunk]] = True
        same_cam = cam.view(1, -1) == cam[src[b:b + chunk]].view(-1, 1)
        keep_all.append((match & ~same_cam).any(1))
        protos = {'standard': torch.ones_like(match), 'source removed': ~is_src,
                  'source CAMERA removed': ~(match & same_cam)}
        for pn, v in protos.items():
            for k in LABEL:
                h, ap = per_query(scores(k, st.get(k), sim, v, S, L), match, v)
                res[(k, pn)][0].append(h)
                res[(k, pn)][1].append(ap)
        if (b // chunk) % 10 == 0:
            print(f'  {min(b + chunk, Q)}/{Q} descriptions done', flush=True)
    keep = torch.cat(keep_all)
    cat = {key: (torch.cat(h), torch.cat(a)) for key, (h, a) in res.items()}
    for k in LABEL:
        h, a = cat[(k, 'standard')]
        say(f'    TEST official  {LABEL[k]:26s} R1 {h.mean().item() * 100:6.2f}  mAP {a.mean().item() * 100:6.2f}')
    (h0, a0), (h1, a1) = cat[('plain', 'standard')], cat[('both', 'standard')]
    fixed, broken = int(((h1 == 1) & (h0 == 0)).sum()), int(((h1 == 0) & (h0 == 1)).sum())
    pv = sign_test_p(fixed, broken)
    gen = torch.Generator(device=DEV).manual_seed(0)
    diff = a1 - a0
    boots = torch.stack([diff[torch.randint(0, len(diff), (len(diff),), generator=gen, device=DEV)].mean()
                         for _ in range(2000)]) * 100
    say(f'    both vs plain: Rank-1 {fixed} fixed / {broken} broken, sign-test p={pv:.3f} '
        f'{"(significant)" if pv < 0.05 else "(n.s.)"} | mAP gain 95% [{boots.quantile(0.025).item():+.2f}, '
        f'{boots.quantile(0.975).item():+.2f}]')
    if keep.sum() > 0:
        txt = []
        for pn in ('source removed', 'source CAMERA removed'):
            pr = [cat[(k, pn)] for k in ('plain', 'both')]
            txt.append(f'{pn}: plain {pr[0][0][keep].mean().item() * 100:.2f}/{pr[0][1][keep].mean().item() * 100:.2f}'
                       f' -> both {pr[1][0][keep].mean().item() * 100:.2f}/{pr[1][1][keep].mean().item() * 100:.2f}')
        hs, _ = cat[('plain', 'standard')]
        say(f'    extra analysis (n={int(keep.sum())} descriptions with another-camera photo; standard on them: '
            f'R1 {hs[keep].mean().item() * 100:.2f}) | ' + ' | '.join(txt))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[('IRRA=' + ROOT + '/irra_icfg_model'),
                                                      ('RDE=' + ROOT + '/rde_models/rde_icfg')])
    p.add_argument('--sorter', default=(ROOT + '/runs/ICFG-PEDES/reid_sorter'))
    p.add_argument('--settings', default=(ROOT + '/runs/RSTPReid/final_tables.txt'))
    p.add_argument('--chunk', type=int, default=500)
    p.add_argument('--out', default=(ROOT + '/runs/ICFG-PEDES/icfg_results.txt'))
    a = p.parse_args()
    sets = settings_from(a.settings)
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        if mname not in sets:
            raise SystemExit(f'no RSTPReid settings for {mname} in {a.settings}')
        run(mname, path, a.sorter, sets[mname], a.chunk)
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'\nsaved to {a.out}')


if __name__ == '__main__':
    main()
