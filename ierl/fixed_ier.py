"""Identity evidence re-ranking with FIXED (hand-set) weights, i.e. the "fixed weights" row of the ablation.

For every base model and identity-encoder seed, the weights of the photo-side and description-side terms are chosen
on the validation split (official protocol, rule Rank-1 + 0.5 mAP) from the grids in GRIDS, then evaluated once on
the test split. The chosen settings are written to <runs>/RSTPReid/final_tables.txt, which ierl/icfg_fixed.py and
ierl/icfg_transfer.py read to transfer them unchanged to ICFG-PEDES.

Run from the repository root:
  python -m ierl.fixed_ier                                     (RSTPReid: IRRA, RDE, APTM; three identity-encoder seeds)
  python -m ierl.fixed_ier --dataset CUHK-PEDES --no_extra --matchers IRRA=DIR RDE=DIR --sorters DIR [DIR ...]
                           --out FILE                          (other datasets, official protocol only)
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats

import torch

from ierl.baselines import method_scores, photo_sims
from ierl.scoring import load_aptm, per_query, sign_test_p
from ierl.common import evaluate, load, protocols

RUNS = (ROOT + '/runs/RSTPReid')
GRIDS = {
    'ours': [('wmean', 4, al, T) for al, T in itertools.product((0.5, 0.7, 1.0), (0.02, 0.05, 0.1))],
    'qe': [(k, al, T) for k, al, T in itertools.product((2, 4, 8), (0.1, 0.3, 0.5, 1.0), (0.02, 0.05, 0.1))],
    'both': [(4, al, T, kq, be, Tq) for al, T, kq, be, Tq in
             itertools.product((0.5, 0.7, 1.0), (0.05, 0.1), (2, 4), (0.3, 0.5, 1.0), (0.02, 0.1))],
}
LABEL = {'plain': 'plain matcher', 'ours': '+ photo side only', 'qe': '+ description side only',
         'both': '+ both (OURS + QE)'}
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def official(d, sc):
    match, keep, protos = protocols(d)
    return evaluate(sc['standard'], match, protos['standard'])        # all descriptions, full gallery


def choose_official(name, va, Sv):
    best, bs = None, -1e9
    for st in GRIDS[name]:
        r = official(va, method_scores(name, va, Sv, st))
        if r[0] + 0.5 * r[1] > bs:
            best, bs = st, r[0] + 0.5 * r[1]
    return best


def significance(d, base, mine, n_boot=2000):
    match, keep, protos = protocols(d)
    v = protos['standard']
    h0, a0 = per_query(base['standard'], match, v)
    h1, a1 = per_query(mine['standard'], match, v)
    fixed, broken = int(((h1 == 1) & (h0 == 0)).sum()), int(((h1 == 0) & (h0 == 1)).sum())
    g = torch.Generator(device=a0.device).manual_seed(0)
    diff = a1 - a0
    boots = diff[torch.randint(0, len(diff), (n_boot, len(diff)), generator=g, device=diff.device)].mean(1) * 100
    return fixed, broken, sign_test_p(fixed, broken), boots.quantile(0.025).item(), boots.quantile(0.975).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[
        ('IRRA=' + ROOT + '/irra_rstp_model'),
        'RDE=' + RDE_RSTP_OURS,
        ('APTM=' + ROOT + '/aptm_models/ft_rstp')], help='NAME=folder ; a name starting with APTM = APTM scores')
    p.add_argument('--dataset', default='RSTPReid')
    p.add_argument('--no_extra', action='store_true', help='skip the source-removed / camera-removed analysis')
    p.add_argument('--sorters', nargs='+',
                   default=[RUNS + '/reid_sorter', RUNS + '/reid_sorter_seed1', RUNS + '/reid_sorter_seed2'])
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--out', default=RUNS + '/final_tables.txt')
    a = p.parse_args()
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'sorter seeds found: {len(sorters)}  ({", ".join(op.basename(s) for s in sorters)})')
    summary = {}
    say(f'dataset: {a.dataset}')
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        if mname.startswith('APTM'):
            va, te = load_aptm(path, 'val'), load_aptm(path, 'test')
        else:
            va, te = load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)
        say(f'\n######## {mname} ########')
        per_seed = {k: [] for k in LABEL}
        for s in sorters:
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if mname.startswith('APTM') else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            chosen = {'plain': ('-',)}
            for name in ('ours', 'qe', 'both'):
                chosen[name] = choose_official(name, va, Sv)
            say(f'  sorter {op.basename(s)}: settings chosen on VAL (official protocol): '
                + '  '.join(f'{k}={v}' for k, v in chosen.items() if k != 'plain'))
            sc = {k: method_scores(k, te, St, chosen[k]) for k in LABEL}
            for k in LABEL:
                r = official(te, sc[k])
                per_seed[k].append(r)
                say(f'    TEST official  {LABEL[k]:26s} R1 {r[0]:6.2f}  mAP {r[1]:6.2f}')
            fx, br, pv, lo, hi = significance(te, sc['plain'], sc['both'])
            say(f'    both vs plain: Rank-1 {fx} fixed / {br} broken, sign-test p={pv:.3f} '
                f'{"(significant)" if pv < 0.05 else "(n.s.)"} | mAP gain 95% [{lo:+.2f}, {hi:+.2f}]')
            if a.no_extra:
                continue
            match, keep, protos = protocols(te)
            ex = [evaluate(sc[k][pn][keep], match[keep], v[keep]) for k in ('plain', 'both')
                  for pn, v in protos.items() if pn != 'standard']
            say(f'    extra analysis (same settings): source removed  plain {ex[0][0]:.2f}/{ex[0][1]:.2f} -> both '
                f'{ex[2][0]:.2f}/{ex[2][1]:.2f} | source camera removed  plain {ex[1][0]:.2f}/{ex[1][1]:.2f} -> '
                f'both {ex[3][0]:.2f}/{ex[3][1]:.2f}')
        summary[mname] = per_seed

    say(f'\n================ MAIN TABLE: official {a.dataset} test, mean +- std over sorter seeds ================')
    say(f'  {"matcher":6s} {"method":26s} {"Rank-1":>16s} {"mAP":>16s}')
    for mname, per_seed in summary.items():
        for k in LABEL:
            r1 = [r[0] for r in per_seed[k]]
            mp = [r[1] for r in per_seed[k]]
            sd = (lambda x: stats.stdev(x) if len(x) > 1 else 0.0)
            say(f'  {mname:6s} {LABEL[k]:26s} {stats.mean(r1):8.2f} +- {sd(r1):4.2f} '
                f'{stats.mean(mp):8.2f} +- {sd(mp):4.2f}')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'\nsaved to {a.out}')


if __name__ == '__main__':
    main()
