"""Sensitivity of IER-L (mAP mode) to the two neighbourhood sizes on RSTPReid (supplementary table).

  K_NB  = look-alikes per image (photo side), paper value 8
  K_TOP = top matches of the description (description side), paper value 8
Configurations (K_NB, K_TOP): (8,8) [paper], (4,8), (16,8), (8,4), (8,16). Every configuration is trained exactly as in
ierl.model (validation only, source dropout chosen by 5-fold person-disjoint cross-validation) and tested once.
SELF-CHECK: the (8,8) rows must reproduce the paper's IER-L-dagger rows.

Run from the repository root: python -m ierl.neighbourhood_sweep        Output: <runs>/RSTPReid/k_sweep.txt
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import os.path as op
import statistics as st
import time

import torch

import ierl.model as L
from ierl.baselines import photo_sims
from ierl.scoring import load_aptm, scores_of
from ierl.common import load

RSTP = (ROOT + '/runs/RSTPReid')
MATCHERS = [('IRRA', (ROOT + '/irra_rstp_model')),
            ('RDE', (ROOT + '/rde_models/rde_rstp')),
            ('APTM', (ROOT + '/aptm_models/ft_rstp'))]
SEEDS = ['reid_sorter', 'reid_sorter_seed1', 'reid_sorter_seed2']
CONFIGS = [(8, 8), (4, 8), (16, 8), (8, 4), (8, 16)]
PAPER = {'IRRA': (59.28, 62.28, 68.82, 62.70), 'RDE': (65.70, 69.35, 75.93, 67.02), 'APTM': (68.18, 70.77, 77.42, 69.07)}

p = argparse.ArgumentParser()
p.add_argument('--root_dir', default=(ROOT + '/data'))
p.add_argument('--steps', type=int, default=400)
p.add_argument('--bs', type=int, default=64)
p.add_argument('--lr', type=float, default=3e-3)
p.add_argument('--tau', type=float, default=0.5)
p.add_argument('--hidden', type=int, default=16)
p.add_argument('--folds', type=int, default=5)
p.add_argument('--out', default=RSTP + '/k_sweep.txt')
a = p.parse_args()
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


@torch.no_grad()
def r125map(sim, match):
    """Rank-1, Rank-2, Rank-5, mAP (%) on the full gallery (official protocol)."""
    order = sim.argsort(1, descending=True)
    m = torch.gather(match, 1, order).float()
    pos = m.sum(1)
    ok = pos > 0
    hits = m.cumsum(1)
    prec = hits / torch.arange(1, m.shape[1] + 1, device=m.device)
    ap = (prec * m).sum(1) / pos.clamp(min=1)
    rk = lambda k: 100 * (hits[:, k - 1] > 0)[ok].float().mean().item()
    return rk(1), rk(2), rk(5), 100 * ap[ok].mean().item()


def main():
    t0 = time.time()
    res = {}
    for mname, path in MATCHERS:
        is_aptm = mname == 'APTM'
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        sim_t = scores_of(te)
        match_t = te['tp'].view(-1, 1) == te['gp'].view(1, -1)
        full_t = torch.ones_like(match_t)
        say(f'\n######## {mname}  ({path})')
        say(f'  matcher alone  R1/R2/R5/mAP ' + ' / '.join(f'{x:.2f}' for x in r125map(sim_t, match_t)))
        for sname in SEEDS:
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '',
                                    emb_dir=op.join(RSTP, sname), root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            for kn, kt in CONFIGS:
                L.K_NB, L.K_TOP = kn, kt                     # read at call time by features() / lookalikes()
                Lv, Lt = L.lookalikes(Sv), L.lookalikes(St)
                cv = {d: L.cross_validate(va, Sv, Lv, d, a) for d in (0.0, 0.5)}
                drop = max(cv, key=lambda d: L.sel(cv[d]))
                model = L.train(va, Sv, Lv, torch.arange(len(va['tp']), device=va['tp'].device), drop, a, seed=0)
                r = r125map(L.learned_scores(model, sim_t, full_t, St, Lt), match_t)
                res.setdefault((mname, kn, kt), []).append(r)
                say(f'  {sname:18s} K_NB={kn:2d} K_TOP={kt:2d} dropout={drop:.1f}  '
                    f'R1 {r[0]:6.2f}  R2 {r[1]:6.2f}  R5 {r[2]:6.2f}  mAP {r[3]:6.2f}   ({(time.time() - t0) / 60:.1f} min)')
    L.K_NB, L.K_TOP = 8, 8
    say('\n################ SUMMARY: IER-L (mAP mode), RSTPReid test, official protocol, mean over 3 seeds ################')
    say(f'{"matcher":6s} {"K_NB":>4s} {"K_TOP":>5s}   {"R1":>6s} {"R2":>6s} {"R5":>6s} {"mAP":>6s}   (std of mAP)')
    for mname, _ in MATCHERS:
        for kn, kt in CONFIGS:
            rs = res[(mname, kn, kt)]
            mean = [st.mean(x[i] for x in rs) for i in range(4)]
            sd = st.stdev([x[3] for x in rs]) if len(rs) > 1 else 0.0
            tag = '  <- paper setting' if (kn, kt) == (8, 8) else ''
            say(f'{mname:6s} {kn:4d} {kt:5d}   ' + ' '.join(f'{v:6.2f}' for v in mean) + f'   ({sd:.2f}){tag}')
        say('')
    say('SELF-CHECK (paper setting K=8/8 against the paper tables, tolerance 0.05):')
    for mname, _ in MATCHERS:
        rs = res[(mname, 8, 8)]
        mean = [st.mean(x[i] for x in rs) for i in range(4)]
        diff = max(abs(u - v) for u, v in zip(mean, PAPER[mname]))
        say(f'  {mname:6s} ours ' + ' / '.join(f'{v:.2f}' for v in mean) + '   paper ' +
            ' / '.join(f'{v:.2f}' for v in PAPER[mname]) + f'   {"OK" if diff <= 0.05 else "DIFFERENT (max diff %.2f)" % diff}')
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
