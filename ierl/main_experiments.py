"""Main experiments in one report (RSTPReid and ICFG-PEDES).

E1  official protocol and the realistic protocol (source photo removed) for plain, QE, k-reciprocal, BCF,
    fixed-weight IER, IER-L (mAP mode, IER-L-dagger in the paper) and IER-L balanced mode
    (score z + w * Delta and the identity-diverse head, chosen on validation with 5-fold cross-validated scores by the
    mean of Rank-1, Rank-5, Rank-10 and mAP)
E2  the source-photo test of Table 1: Rank-1 / mAP with (a) all images, (b) the source photo removed, (c) one random
    other image of the same person removed (mean of three draws); descriptions whose person has at least two other
    images; gap = drop(b) - drop(c)
E3  ICFG-PEDES with the second identity-encoder seed
E4  online re-ranking time per query for every method (Table 2 "Time" column, supplementary cost table)

Run from the repository root: python -m ierl.main_experiments        Output: <runs>/final_all.txt
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats
import time

import torch
import torch.nn.functional as F

from ierl.compare import (KMAX, bcf_scores, choose_bcf, choose_fixed, choose_kr, choose_qe, kr_test, r2_chunk,
                           r2_top)
from ierl.baselines import kr_scores, photo_sims, qe_scores
from ierl.diverse_head import cv_scores, diverse, sign_k, taus_of
from ierl.icfg_fixed import scores as fixed_scores
from ierl.icfg_transfer import per_query4
from ierl.model import DEV, IERL, K_NB, SPARE, fmt, learned_scores, lookalikes, metrics, significance, zscore
from ierl.scoring import load_aptm, scores_of, sign_test_p
from ierl.common import load, protocols

RUNS = (ROOT + '/runs')
RSTP = RUNS + '/RSTPReid'
LINES = []
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
THETAS = (None, 0.5, 1.0, 2.0)                      # None = no diverse head
METHODS = ('plain', 'QE', 'k-reciprocal', 'BCF', 'fixed IER', 'IER-L', 'IER-L balanced')
FAIR = ('source removed', 'source CAMERA removed')
CTRL = ('plain', 'BCF', 'IER-L', 'IER-L balanced')
N_DRAW = 3


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def sync():
    if str(DEV).startswith('cuda'):
        torch.cuda.synchronize()


def timed(fn, reps=3):
    best, out = 1e9, None
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        best = min(best, time.perf_counter() - t)
    return out, best


def ms(sec, n):
    return 1000 * sec / max(n, 1)


def load_model(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = IERL(ck['hidden']).to(DEV)
    m.load_state_dict(ck['state'])
    m.eval()
    return m, ck


def balanced_from(ierl, sim, v, S, w, th, tau):
    z = zscore(sim, v)
    s = z + w * (ierl - z)
    return s if th is None else diverse(s, v, S, 5, tau, th)


def bal_name(wt):
    w, th = wt
    return f'strength {w:.1f}' + ('' if th is None else f' + diverse head if unsure < {th}')


def choose_balanced(va, Sv, Lv, ck, a):
    vm, _, vp = protocols(va)
    v = vp['standard']
    sim = scores_of(va)
    cv = cv_scores(va, Sv, Lv, ck['drop'], a)                       # each description scored by a module that never saw its person
    tau = taus_of(Sv)[0]
    best = None
    for w, th in itertools.product(W_GRID, THETAS):
        r = metrics(balanced_from(cv, sim, v, Sv, w, th, tau), vm, v)
        if best is None or sum(r) / 4 > best[0]:
            best = (sum(r) / 4, (w, th), r)
    return best[1], best[2], tau


def random_masks(match, src, n_draw, seed):
    """one random OTHER photo of the same person per description (n_draw independent draws)."""
    Q = match.shape[0]
    ar = torch.arange(Q, device=match.device)
    others = match.clone()
    others[ar, src] = False
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_draw):
        noise = torch.rand(match.shape, generator=g).to(match.device)
        r = noise.masked_fill(~others, -1.0).argmax(1)
        m = torch.zeros_like(match)
        m[ar, r] = True
        out.append(m)
    return out, others.sum(1) >= 2


def mean_sd(xs):
    return (stats.mean(xs), stats.stdev(xs) if len(xs) > 1 else 0.0)


def row4(rs):
    cols = []
    for i, nm in enumerate(('R1', 'R5', 'R10', 'mAP')):
        m, s = mean_sd([r[i] for r in rs])
        cols.append(f'{nm} {m:6.2f} +- {s:4.2f}')
    return '   '.join(cols)


# ================================================================================================ RSTPReid
def rstp(a):
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'RSTPReid; sorter seeds: {", ".join(op.basename(s) for s in sorters)}')
    settings, summary, fair_sum, ctrl_sum, cost = {}, {}, {}, {}, {}
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        say(f'\n######## {mname} ########')
        per = {k: [] for k in METHODS}
        fair = {(k, pn): [] for k in METHODS for pn in FAIR}
        ctrl = {}
        for si, s in enumerate(sorters):
            sname = op.basename(op.normpath(s))
            model, ck = load_model(op.join(a.ierl_dir, f'{mname}_{sname}.pt'))
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            st = {'QE': choose_qe(va, Sv), 'k-reciprocal': choose_kr(va, Sv), 'BCF': choose_bcf(va, Lv),
                  'fixed IER': choose_fixed(va, Sv)}
            wt, rv, tau = choose_balanced(va, Sv, Lv, ck, a)
            st['IER-L balanced'] = wt
            settings[(mname, si)] = st
            say(f'  --- sorter {sname}: settings chosen on VAL: ' + '  '.join(f'{k}={v}' for k, v in st.items()))
            say(f'      balanced mode on VAL (cross-validated): {bal_name(wt)}   VAL {fmt(rv)}')
            tm, tkeep, tp = protocols(te)
            simt = scores_of(te)
            Q = simt.shape[0]
            R2 = r2_chunk(r2_top(simt), 0, Q)
            sc = {}
            for pn, v in tp.items():
                ierl = learned_scores(model, simt, v, St, Lt)
                sc[pn] = {'plain': simt, 'QE': qe_scores(simt, v, St, *st['QE']),
                          'BCF': bcf_scores(simt, v, Lt, R2, *st['BCF']),
                          'fixed IER': fixed_scores('both', st['fixed IER'], simt, v, St, Lt[:, :12]),
                          'IER-L': ierl, 'IER-L balanced': balanced_from(ierl, simt, v, St, *wt, tau)}
            sc['standard']['k-reciprocal'] = kr_test(te, St, st['k-reciprocal'], False)['standard']
            std = tp['standard']
            for k in METHODS:
                r = metrics(sc['standard'][k], tm, std)
                per[k].append(r)
                say(f'    TEST official  {k:15s} {fmt(r)}')
                for pn in FAIR:
                    if k in sc[pn]:
                        v = tp[pn]
                        fair[(k, pn)].append(metrics(sc[pn][k][tkeep], tm[tkeep], v[tkeep]))
            for mine, base in (('IER-L balanced', 'plain'), ('IER-L balanced', 'BCF'), ('IER-L', 'plain'),
                               ('IER-L', 'BCF')):
                fx, br, pv, lo, hi = significance(tm, std, sc['standard'][base], sc['standard'][mine])
                f5, b5, p5 = sign_k(tm, std, sc['standard'][base], sc['standard'][mine], 5)
                say(f'    {mine:15s} vs {base:6s}: R1 +{fx}/-{br} p={pv:.3f} | R5 +{f5}/-{b5} p={p5:.3f} | '
                    f'mAP diff 95% [{lo:+.2f}, {hi:+.2f}]')
            # ---- E2: source vs random removal (descriptions whose person keeps >= 1 other photo)
            rnd, ok = random_masks(tm, te['src'], N_DRAW, seed=si)
            src_v = tp['source removed']
            for k in CTRL:
                full = metrics(sc['standard'][k][ok], tm[ok], std[ok])
                srm = metrics(sc['source removed'][k][ok], tm[ok], src_v[ok])
                rr = []
                for m in rnd:
                    v = ~m
                    if k == 'plain':
                        s_ = simt
                    elif k == 'BCF':
                        s_ = bcf_scores(simt, v, Lt, R2, *st['BCF'])
                    else:
                        ierl = learned_scores(model, simt, v, St, Lt)
                        s_ = ierl if k == 'IER-L' else balanced_from(ierl, simt, v, St, *wt, tau)
                    rr.append(metrics(s_[ok], tm[ok], v[ok]))
                rmean = tuple(stats.mean(x[i] for x in rr) for i in range(4))
                ctrl.setdefault(k, []).append((full, srm, rmean))
            # ---- E4: cost (first identity encoder only)
            if si == 0:
                tc = {}
                if not is_aptm:
                    _, tc['plain (matcher scores)'] = timed(lambda: te['t'] @ te['g'].t())
                _, tc['gallery prep: photo-photo sims + look-alikes (once per gallery)'] = timed(lambda: lookalikes(St))
                _, tc['QE'] = timed(lambda: qe_scores(simt, std, St, *st['QE']))
                _, tc['k-reciprocal'] = timed(lambda: kr_scores(simt, std, St, st['k-reciprocal'][0],
                                                                st['k-reciprocal'][1], [st['k-reciprocal'][2]]), reps=1)
                _, tc['BCF (incl. reverse ranks)'] = timed(
                    lambda: bcf_scores(simt, std, Lt, r2_chunk(r2_top(simt), 0, Q), *st['BCF']))
                _, tc['fixed IER'] = timed(lambda: fixed_scores('both', st['fixed IER'], simt, std, St, Lt[:, :12]))
                _, tc['IER-L'] = timed(lambda: learned_scores(model, simt, std, St, Lt))
                _, tc['IER-L balanced'] = timed(
                    lambda: balanced_from(learned_scores(model, simt, std, St, Lt), simt, std, St, *wt, tau))
                cost[mname] = (tc, Q, simt.shape[1], sum(p.numel() for p in model.parameters()))
        summary[mname] = per
        fair_sum[mname] = fair
        ctrl_sum[mname] = ctrl
    return settings, summary, fair_sum, ctrl_sum, cost


# ================================================================================================ ICFG-PEDES
@torch.no_grad()
def icfg_one(a, mname, ipath, sorter_dir, rstp_sname, st, control, timing):
    model, _ = load_model(op.join(a.ierl_dir, f'{mname}_{rstp_sname}.pt'))
    f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
    t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
    g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
    tpid, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
    src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
    e = F.normalize(torch.load(op.join(sorter_dir, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
    G, Q = g.shape[0], t.shape[0]
    assert e.shape[0] == G, f'sorter has {e.shape[0]} photos, matcher has {G}'
    sync()
    t0 = time.perf_counter()
    S = e @ e.t()
    K = K_NB + SPARE
    L = torch.empty(G, K, dtype=torch.long, device=DEV)
    nn4 = torch.empty(G, device=DEV)
    for r in range(0, G, 2048):
        s_ = S[r:r + 2048].clone()
        s_[torch.arange(s_.shape[0]), torch.arange(r, r + s_.shape[0])] = -2
        top = s_.topk(K, 1)
        L[r:r + 2048] = top.indices
        nn4[r:r + 2048] = top.values[:, 3]
    sync()
    t_prep = time.perf_counter() - t0
    tau = torch.quantile(nn4.float(), 0.25).item()                  # from the gallery itself, no labels
    t0 = time.perf_counter()
    top_idx = torch.empty(KMAX, G, dtype=torch.long, device=DEV)
    for r in range(0, G, 2048):
        top_idx[:, r:r + 2048] = (t @ g[r:r + 2048].t()).topk(KMAX, dim=0).indices
    sync()
    t_r2 = time.perf_counter() - t0
    wt = st['IER-L balanced']
    meths = ('plain', 'QE', 'BCF', 'fixed IER', 'IER-L', 'IER-L balanced')
    H, A, keep_all, ok_all = {}, {}, [], []
    tsum = {k: 0.0 for k in meths}
    for b in range(0, Q, a.chunk):
        sim = t[b:b + a.chunk] @ g.t()
        n = sim.shape[0]
        sb = src[b:b + a.chunk]
        match = tpid[b:b + a.chunk].view(-1, 1) == gp.view(1, -1)
        is_src = torch.zeros_like(match)
        is_src[torch.arange(n), sb] = True
        same_cam = cam.view(1, -1) == cam[sb].view(-1, 1)
        keep_all.append((match & ~same_cam).any(1))
        R2 = r2_chunk(top_idx, b, n)
        protos = {'standard': torch.ones_like(match), 'source removed': ~is_src,
                  'source CAMERA removed': ~(match & same_cam)}
        for pn, v in protos.items():
            sc, tt = {}, {}
            for k in meths:
                sync()
                t1 = time.perf_counter()
                if k == 'plain':
                    sc[k] = sim
                elif k == 'QE':
                    sc[k] = qe_scores(sim, v, S, *st['QE'])
                elif k == 'BCF':
                    sc[k] = bcf_scores(sim, v, L, R2, *st['BCF'])
                elif k == 'fixed IER':
                    sc[k] = fixed_scores('both', st['fixed IER'], sim, v, S, L[:, :12])
                elif k == 'IER-L':
                    sc[k] = learned_scores(model, sim, v, S, L, bs=a.inner)
                else:
                    sc[k] = balanced_from(sc['IER-L'], sim, v, S, *wt, tau)
                sync()
                tt[k] = time.perf_counter() - t1
            if pn == 'standard':
                for k in meths:
                    tsum[k] += tt[k]
                tsum['IER-L balanced'] += tt['IER-L']                 # balanced needs the IER-L scores first
            for k in meths:
                h, ap = per_query4(sc[k], match, v)
                H.setdefault((k, pn), []).append(h)
                A.setdefault((k, pn), []).append(ap)
        if control:
            rnd, ok = random_masks(match, sb, N_DRAW, seed=1000 + b)
            ok_all.append(ok)
            for di, m in enumerate(rnd):
                v = ~m
                ierl = learned_scores(model, sim, v, S, L, bs=a.inner)
                sc = {'plain': sim, 'BCF': bcf_scores(sim, v, L, R2, *st['BCF']), 'IER-L': ierl,
                      'IER-L balanced': balanced_from(ierl, sim, v, S, *wt, tau)}
                for k in CTRL:
                    h, ap = per_query4(sc[k], match, v)
                    H.setdefault((k, f'random {di}'), []).append(h)
                    A.setdefault((k, f'random {di}'), []).append(ap)
        if (b // a.chunk) % 20 == 0:
            print(f'  {min(b + a.chunk, Q)}/{Q} descriptions done', flush=True)
    H = {key: torch.cat(v) for key, v in H.items()}
    A = {key: torch.cat(v) for key, v in A.items()}
    keep = torch.cat(keep_all)
    r4 = lambda k, pn, sel=None: tuple(
        100 * (x if sel is None else x[sel]).float().mean().item()
        for x in (H[(k, pn)][:, 0], H[(k, pn)][:, 1], H[(k, pn)][:, 2], A[(k, pn)]))
    res = {k: r4(k, 'standard') for k in meths}
    for k in meths:
        say(f'    TEST official  {k:15s} {fmt(res[k])}')
    gen = torch.Generator(device=DEV).manual_seed(0)
    for mine, base in (('IER-L balanced', 'plain'), ('IER-L balanced', 'BCF'), ('IER-L', 'plain'), ('IER-L', 'BCF')):
        h1, a1 = H[(mine, 'standard')], A[(mine, 'standard')]
        h0, a0 = H[(base, 'standard')], A[(base, 'standard')]
        parts = []
        for i, kk in enumerate((1, 5)):
            fx = int(((h1[:, i] == 1) & (h0[:, i] == 0)).sum())
            br = int(((h1[:, i] == 0) & (h0[:, i] == 1)).sum())
            parts.append(f'R{kk} +{fx}/-{br} p={sign_test_p(fx, br):.3f}')
        diff = a1 - a0
        boots = torch.stack([diff[torch.randint(0, len(diff), (len(diff),), generator=gen, device=DEV)].mean()
                             for _ in range(1000)]) * 100
        say(f'    {mine:15s} vs {base:6s}: ' + ' | '.join(parts) +
            f' | mAP diff 95% [{boots.quantile(0.025).item():+.2f}, {boots.quantile(0.975).item():+.2f}]')
    fair = {}
    for pn in FAIR:
        fair[pn] = {k: r4(k, pn, keep) for k in meths}
        say(f'    fair test, {pn:21s} R1/R5/mAP: ' +
            '  '.join(f'{k} {r[0]:.1f}/{r[1]:.1f}/{r[3]:.1f}' for k, r in fair[pn].items()))
    ctrl = None
    if control:
        ok = torch.cat(ok_all)
        ctrl = {}
        for k in CTRL:
            full, srm = r4(k, 'standard', ok), r4(k, 'source removed', ok)
            rr = [r4(k, f'random {di}', ok) for di in range(N_DRAW)]
            ctrl[k] = [(full, srm, tuple(stats.mean(x[i] for x in rr) for i in range(4)))]
    tc = None
    if timing:
        tc = {'plain (matcher scores)': None, 'gallery prep: photo-photo sims + look-alikes (once per gallery)': t_prep,
              'BCF reverse-rank table (once per query set)': t_r2}
        tc.update({k: v for k, v in tsum.items() if k != 'plain'})
    return res, fair, ctrl, (tc, Q, G)


# ================================================================================================ report helpers
def report_ctrl(title, ctrl):
    say(f'\n  {title}')
    say('    method           R1: all / source removed / random other removed (drop src, drop rnd, GAP) | '
        'mAP: all / src / rnd (GAP)')
    for k, rows in ctrl.items():
        full = tuple(stats.mean(r[0][i] for r in rows) for i in range(4))
        srm = tuple(stats.mean(r[1][i] for r in rows) for i in range(4))
        rnd = tuple(stats.mean(r[2][i] for r in rows) for i in range(4))
        d1s, d1r = full[0] - srm[0], full[0] - rnd[0]
        dms, dmr = full[3] - srm[3], full[3] - rnd[3]
        say(f'    {k:15s}  R1 {full[0]:5.1f} / {srm[0]:5.1f} / {rnd[0]:5.1f}  (-{d1s:4.1f}, -{d1r:4.1f}, GAP {d1s - d1r:4.1f})'
            f' | mAP {full[3]:5.1f} / {srm[3]:5.1f} / {rnd[3]:5.1f}  (GAP {dms - dmr:4.1f})')


def report_cost(title, tc, Q, G, nparam=None):
    say(f'\n  {title} ({Q} descriptions x {G} photos)')
    for k, v in tc.items():
        if v is None:
            continue
        if 'once' in k:
            say(f'    {k:66s} {1000 * v:9.1f} ms in total')
        else:
            say(f'    {k:66s} {ms(v, Q):9.3f} ms per description')
    if nparam is not None:
        say(f'    IER-L learned parameters: {nparam}  (plus the identity encoder = CLIP ViT-B/16 image encoder, run once '
            f'per gallery photo, offline)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[
        ('IRRA=' + ROOT + '/irra_rstp_model'),
        'RDE=' + RDE_RSTP_OURS,
        ('APTM=' + ROOT + '/aptm_models/ft_rstp')])
    p.add_argument('--sorters', nargs='+',
                   default=[RSTP + '/reid_sorter', RSTP + '/reid_sorter_seed1', RSTP + '/reid_sorter_seed2'])
    p.add_argument('--icfg', nargs='+', default=[('IRRA=' + ROOT + '/irra_icfg_model'),
                                                  ('RDE=' + ROOT + '/rde_models/rde_icfg')])
    p.add_argument('--icfg_sorters', nargs='+', default=[RUNS + '/ICFG-PEDES/reid_sorter',
                                                         RUNS + '/ICFG-PEDES/reid_sorter_seed1'])
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--ierl_dir', default=RSTP + '/learned_ier')
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--inner', type=int, default=25)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--skip_icfg', type=int, default=0)
    p.add_argument('--out', default=RUNS + '/final_all.txt')
    a = p.parse_args()
    t0 = time.time()
    say('================ E1 + E2 + E4 on RSTPReid ================')
    settings, summary, fair_sum, ctrl_sum, cost = rstp(a)

    icfg_res, icfg_fair, icfg_ctrl, icfg_cost = {}, {}, {}, None
    if not a.skip_icfg:
        rstp_sorters = [op.basename(op.normpath(s)) for s in a.sorters]
        isorters = [s for s in a.icfg_sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))]
        missing = [s for s in a.icfg_sorters if s not in isorters]
        say(f'\n================ E1 + E2 + E3 + E4 on ICFG-PEDES ================')
        say(f'ICFG sorter seeds found: {", ".join(op.basename(s) for s in isorters)}'
            + (f'   (missing: {", ".join(missing)})' if missing else ''))
        for k, isorter in enumerate(isorters):
            for spec in a.icfg:
                mname, ipath = spec.split('=', 1)
                if (mname, k) not in settings:
                    say(f'\n{mname}: no RSTPReid settings for sorter seed {k}; skipped')
                    continue
                st = settings[(mname, k)]
                say(f'\n######## {mname} on ICFG-PEDES, ICFG sorter {op.basename(isorter)} + RSTPReid module/settings '
                    f'{rstp_sorters[k]} ########')
                say('  ' + '  '.join(f'{kk}={v}' for kk, v in st.items() if kk != 'k-reciprocal')
                    + '  (k-reciprocal left out: too large)')
                res, fair, ctrl, tc = icfg_one(a, mname, ipath, isorter, rstp_sorters[k], st, control=(k == 0),
                                               timing=(k == 0 and mname == a.icfg[0].split('=')[0]))
                icfg_res.setdefault(mname, {}).setdefault('runs', []).append(res)
                icfg_fair.setdefault(mname, []).append(fair)
                if ctrl:
                    icfg_ctrl[mname] = ctrl
                if tc[0]:
                    icfg_cost = tc

    # ============================================================================================ FINAL REPORT
    say('\n\n######################################## FINAL REPORT ########################################')
    say('\nE1  MAIN TABLE -- RSTPReid TEST, official protocol, mean +- std over sorter seeds')
    for mname, per in summary.items():
        for k in METHODS:
            say(f'  {mname:6s} {k:15s} {row4(per[k])}')
        say('')
    say('E1  balanced mode chosen on VAL (per sorter seed): ' + '; '.join(
        f'{m} s{s}: {bal_name(st["IER-L balanced"])}' for (m, s), st in settings.items()))
    say('\nE1  fair tests on RSTPReid (descriptions whose person has a photo from another camera), mean over seeds')
    for mname, fair in fair_sum.items():
        for pn in FAIR:
            txt = []
            for k in METHODS:
                if fair[(k, pn)]:
                    r = tuple(stats.mean(x[i] for x in fair[(k, pn)]) for i in range(4))
                    txt.append(f'{k} {r[0]:.1f}/{r[1]:.1f}/{r[3]:.1f}')
            say(f'  {mname:6s} {pn:21s} R1/R5/mAP: ' + '  '.join(txt))
    if icfg_res:
        say('\nE1 + E3  MAIN TABLE -- ICFG-PEDES TEST, official protocol, mean +- std over ICFG sorter seeds '
            '(no tuning on ICFG)')
        for mname, d in icfg_res.items():
            n = len(d['runs'])
            for k in d['runs'][0]:
                say(f'  {mname:6s} {k:15s} {row4([r[k] for r in d["runs"]])}   (seeds: {n})')
            say('')
        say('E1  fair tests on ICFG-PEDES, mean over ICFG sorter seeds')
        for mname, runs in icfg_fair.items():
            for pn in FAIR:
                txt = []
                for k in runs[0][pn]:
                    r = tuple(stats.mean(x[pn][k][i] for x in runs) for i in range(4))
                    txt.append(f'{k} {r[0]:.1f}/{r[1]:.1f}/{r[3]:.1f}')
                say(f'  {mname:6s} {pn:21s} R1/R5/mAP: ' + '  '.join(txt))
    say('\nE2  SHORTCUT CONTROL: source photo removed vs one random OTHER photo of the same person removed '
        f'(mean of {N_DRAW} random draws). GAP = extra loss when the SOURCE photo is the one removed.')
    for mname, ctrl in ctrl_sum.items():
        report_ctrl(f'{mname} on RSTPReid (mean over sorter seeds)', ctrl)
    for mname, ctrl in icfg_ctrl.items():
        report_ctrl(f'{mname} on ICFG-PEDES (first sorter seed)', ctrl)
    say('\nE4  COST (GPU time for scoring/re-ranking only; best of 3 runs; matcher features are computed the same way '
        'for every method)')
    for mname, (tc, Q, G, npar) in cost.items():
        report_cost(f'{mname} on RSTPReid', tc, Q, G, npar)
    if icfg_cost:
        report_cost('ICFG-PEDES (chunked, summed over chunks)', *icfg_cost)
    say(f'\n(total time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
