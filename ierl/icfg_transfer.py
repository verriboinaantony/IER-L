"""Transfer to ICFG-PEDES: the 330-parameter module and every setting come from RSTPReid; nothing is tuned on ICFG-PEDES.

Only the ICFG-PEDES gallery itself is used at test time (its own identity encoder; the same-identity threshold of the
diverse head is the 25% quantile of each image's 4th-nearest-neighbour similarity, computed without labels).
per_query4() and rstp_side() are imported by the main experiments.

Run from the repository root: python -m ierl.icfg_transfer
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import time

import torch
import torch.nn.functional as F

from ierl.baselines import photo_sims
from ierl.diverse_head import cv_scores, taus_of
from ierl.gated_head import CAPS, HS, THS, auc, fit_lr, gate_features, head, pick
from ierl.icfg_fixed import scores as fixed_scores, settings_from
from ierl.model import DEV, IERL, K_NB, SPARE, fmt, learned_scores, lookalikes, metrics, person_folds
from ierl.scoring import scores_of, sign_test_p
from ierl.common import load, protocols

RSTP = (ROOT + '/runs/RSTPReid')
LINES = []
ROWS = ('plain', 'fixed IER', 'IER-L', 'IER-L + gate strict', 'IER-L + gate near')
PROTOS = ('standard', 'source removed', 'source CAMERA removed')


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def per_query4(sc, match, valid):
    s = sc.masked_fill(~valid, -1e9)
    order = s.argsort(1, descending=True)
    m = torch.gather(match & valid, 1, order).float()
    pos = m.sum(1)
    hits = m.cumsum(1)
    prec = hits / torch.arange(1, m.shape[1] + 1, device=m.device)
    ap = (prec * m).sum(1) / pos.clamp(min=1)
    return torch.stack([hits[:, 0] > 0, hits[:, 4] > 0, hits[:, 9] > 0], 1).float(), ap


def rstp_side(mname, rpath, a):
    """IER-L module, gate and operating points, all from RSTPReid (first identity encoder)."""
    va, te = load(rpath, 'val', a.root_dir), load(rpath, 'test', a.root_dir)
    mod_path = op.join(a.ierl_dir, f'{mname}_{op.basename(op.normpath(a.rstp_sorter))}.pt')
    ck = torch.load(mod_path, map_location=DEV, weights_only=False)
    model = IERL(ck['hidden']).to(DEV)
    model.load_state_dict(ck['state'])
    model.eval()
    ns = argparse.Namespace(photo_sim='sorter', aptm_dir='', emb_dir=a.rstp_sorter, root_dir=a.root_dir)
    Sv, _ = photo_sims(ns, va, te)
    Lv = lookalikes(Sv)
    tau_r = taus_of(Sv)[0]
    vm, _, vp = protocols(va)
    fv = vp['standard']
    plain_v = scores_of(va)
    base_v = cv_scores(va, Sv, Lv, ck['drop'], a)
    Xv, top_v = gate_features(base_v, plain_v, fv, Sv, tau_r)
    yv = vm[torch.arange(len(top_v), device=DEV), top_v]
    fo = person_folds(va, a.folds)
    pv = torch.empty(len(yv), device=DEV)
    for k in range(a.folds):
        g, _ = fit_lr(Xv[fo != k], yv[fo != k])
        pv[fo == k] = g(Xv[fo == k])
    gate, _ = fit_lr(Xv, yv)
    pr_v = metrics(plain_v, vm, fv)
    rows = [((H, cap, th), metrics(head(base_v, fv, Sv, H, tau_r, cap, pv < th), vm, fv))
            for H, cap, th in itertools.product(HS, CAPS, THS)]
    (st_s, r_s), _ = pick(rows, pr_v, 0.0)
    (st_n, r_n), _ = pick(rows, pr_v, 1.0)
    say(f'  from RSTPReid VAL: IER-L module {op.basename(mod_path)}; gate AUC (cross-val) {auc(pv, yv):.3f}')
    say(f'  operating points chosen on RSTPReid VAL: strict (H, cap, threshold) = {st_s}  {fmt(r_s)}')
    say(f'                                            near   (H, cap, threshold) = {st_n}  {fmt(r_n)}')
    return model, gate, st_s, st_n


@torch.no_grad()
def icfg_side(mname, ipath, model, gate, st_s, st_n, fixed_st, a):
    f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
    t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
    g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
    tp, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
    src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
    e = F.normalize(torch.load(op.join(a.icfg_sorter, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
    G, Q = g.shape[0], t.shape[0]
    assert e.shape[0] == G, f'sorter has {e.shape[0]} photos, matcher has {G}: different photo lists'
    S = e @ e.t()
    K = K_NB + SPARE
    L = torch.empty(G, K, dtype=torch.long, device=DEV)
    nn4 = torch.empty(G, device=DEV)
    for r in range(0, G, 2048):
        s = S[r:r + 2048].clone()
        s[torch.arange(s.shape[0]), torch.arange(r, r + s.shape[0])] = -2
        top = s.topk(K, 1)
        L[r:r + 2048] = top.indices
        nn4[r:r + 2048] = top.values[:, 3]
    tau_i = torch.quantile(nn4, 0.25).item()
    say(f'  ICFG-PEDES: {Q} descriptions x {G} photos; same-person threshold from the gallery (no labels) {tau_i:.3f}')
    hits = {(k, p): [] for k in ROWS for p in PROTOS}
    aps = {(k, p): [] for k in ROWS for p in PROTOS}
    keep_all = []
    t0 = time.time()
    for b in range(0, Q, a.chunk):
        sim = t[b:b + a.chunk] @ g.t()
        n = sim.shape[0]
        match = tp[b:b + a.chunk].view(-1, 1) == gp.view(1, -1)
        is_src = torch.zeros_like(match)
        is_src[torch.arange(n), src[b:b + a.chunk]] = True
        same_cam = cam.view(1, -1) == cam[src[b:b + a.chunk]].view(-1, 1)
        keep_all.append((match & ~same_cam).any(1))
        protos = {'standard': torch.ones_like(match), 'source removed': ~is_src,
                  'source CAMERA removed': ~(match & same_cam)}
        for pn, v in protos.items():
            ierl = learned_scores(model, sim, v, S, L, bs=a.inner)
            Xg, _ = gate_features(ierl, sim, v, S, tau_i)
            p = gate(Xg)
            sc = {'plain': sim,
                  'fixed IER': fixed_scores('both', fixed_st, sim, v, S, L[:, :12]),
                  'IER-L': ierl,
                  'IER-L + gate strict': head(ierl, v, S, st_s[0], tau_i, st_s[1], p < st_s[2]),
                  'IER-L + gate near': head(ierl, v, S, st_n[0], tau_i, st_n[1], p < st_n[2])}
            for k in ROWS:
                h, ap = per_query4(sc[k], match, v)
                hits[(k, pn)].append(h)
                aps[(k, pn)].append(ap)
        if (b // a.chunk) % 10 == 0:
            done = min(b + a.chunk, Q)
            print(f'  {done}/{Q} descriptions done ({(time.time() - t0) / 60:.1f} min)', flush=True)
    keep = torch.cat(keep_all)
    H = {key: torch.cat(v) for key, v in hits.items()}
    A = {key: torch.cat(v) for key, v in aps.items()}
    for k in ROWS:
        h, ap = H[(k, 'standard')], A[(k, 'standard')]
        r = (100 * h[:, 0].mean().item(), 100 * h[:, 1].mean().item(), 100 * h[:, 2].mean().item(),
             100 * ap.mean().item())
        say(f'    TEST official  {k:22s} {fmt(r)}')
    h0, a0 = H[('plain', 'standard')], A[('plain', 'standard')]
    gen = torch.Generator(device=DEV).manual_seed(0)
    for k in ('fixed IER', 'IER-L', 'IER-L + gate strict', 'IER-L + gate near'):
        h1, a1 = H[(k, 'standard')], A[(k, 'standard')]
        parts = []
        for i, kk in enumerate((1, 5, 10)):
            fx, br = int(((h1[:, i] == 1) & (h0[:, i] == 0)).sum()), int(((h1[:, i] == 0) & (h0[:, i] == 1)).sum())
            parts.append(f'R{kk} +{fx}/-{br} p={sign_test_p(fx, br):.3f}')
        diff = a1 - a0
        boots = torch.stack([diff[torch.randint(0, len(diff), (len(diff),), generator=gen, device=DEV)].mean()
                             for _ in range(2000)]) * 100
        say(f'    {k:22s} vs plain: ' + ' | '.join(parts) +
            f' | mAP 95% [{boots.quantile(0.025).item():+.2f}, {boots.quantile(0.975).item():+.2f}]')
    if keep.sum() > 0:
        for pn in ('source removed', 'source CAMERA removed'):
            txt = []
            for k in ROWS:
                h, ap = H[(k, pn)][keep], A[(k, pn)][keep]
                txt.append(f'{k} {100 * h[:, 0].mean().item():.1f}/{100 * h[:, 1].mean().item():.1f}/'
                           f'{100 * ap.mean().item():.1f}')
            say(f'    extra analysis, {pn:22s} R1/R5/mAP (n={int(keep.sum())}): ' + '  '.join(txt))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--icfg', nargs='+', default=[('IRRA=' + ROOT + '/irra_icfg_model'),
                                                  ('RDE=' + ROOT + '/rde_models/rde_icfg')])
    p.add_argument('--rstp', nargs='+', default=[('IRRA=' + ROOT + '/irra_rstp_model'),
                                                  'RDE=' + RDE_RSTP_OURS])
    p.add_argument('--rstp_sorter', default=RSTP + '/reid_sorter')
    p.add_argument('--icfg_sorter', default=(ROOT + '/runs/ICFG-PEDES/reid_sorter'))
    p.add_argument('--ierl_dir', default=RSTP + '/learned_ier')
    p.add_argument('--settings', default=RSTP + '/final_tables.txt')
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--inner', type=int, default=25, help='descriptions per IER-L pass (lower it if GPU memory runs out)')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--out', default=(ROOT + '/runs/ICFG-PEDES/icfg_final.txt'))
    a = p.parse_args()
    t0 = time.time()
    sets = settings_from(a.settings)
    rstp = dict(s.split('=', 1) for s in a.rstp)
    for spec in a.icfg:
        mname, ipath = spec.split('=', 1)
        if mname not in sets or mname not in rstp:
            raise SystemExit(f'{mname}: missing RSTPReid settings or RSTPReid model folder')
        say(f'\n######## {mname} ########')
        model, gate, st_s, st_n = rstp_side(mname, rstp[mname], a)
        icfg_side(mname, ipath, model, gate, st_s, st_n, sets[mname]['both'], a)
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
