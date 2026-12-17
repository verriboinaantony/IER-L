"""Ablation of IER-L (Table 5) and analyses of the source-photo shortcut.

PART A  every variant is retrained on validation exactly like IER-L (same steps, seed and source dropout) and tested
        once: full | photo side only | description side only | uniform weights instead of attention | without /
        with source dropout | look-alikes from the base model's own image features instead of the identity encoder.
        RSTPReid: three base models x three identity-encoder seeds; ICFG-PEDES: IRRA and RDE, first seed.
PART G  how strongly the base models prefer the source photo: share of descriptions whose source photo is the
        person's top-ranked image, score gap between the source and the person's other images, and the gap as a
        function of how similar the other image is to the source.

Run from the repository root: python -m ierl.ablation        Output: <runs>/evidence.txt
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import os.path as op
import statistics as stats
import time

import torch
import torch.nn.functional as F

from ierl.baselines import photo_sims
from ierl.main_experiments import FAIR, load_model, random_masks, row4
from ierl.icfg_transfer import per_query4
from ierl.model import (DEV, IERL, K_NB, SPARE, features, fmt, learned_scores, lookalikes, loss_fn, metrics,
                         significance, zscore)
from ierl.scoring import annos_names, load_aptm, scores_of
from ierl.common import load, protocols

RUNS = (ROOT + '/runs')
RSTP = RUNS + '/RSTPReid'
LINES = []
BINS = ((0.0, 0.10, 'most similar 10% (near-duplicates)'), (0.10, 0.25, 'next 15%'), (0.25, 0.50, 'next 25%'),
        (0.50, 1.00, 'least similar 50%'))


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


# ================================================================================================ PART G
class GapAcc:
    """accumulates the gap statistics over blocks of descriptions (whole RSTPReid test or ICFG chunks)."""

    def __init__(self):
        self.win, self.chance, self.gap = [], [], []
        self.pw, self.pv, self.pc = [], [], []          # pair wins, pair visual similarity, pair same-camera

    @torch.no_grad()
    def add(self, sim, match, src, vis_src, same_cam):
        n = sim.shape[0]
        ar = torch.arange(n, device=sim.device)
        is_src = torch.zeros_like(match)
        is_src[ar, src] = True
        oth = match & ~is_src
        has = oth.any(1)
        z = zscore(sim, torch.ones_like(match))
        zs = z[ar, src]
        best_oth = z.masked_fill(~oth, -1e9).max(1).values
        self.win.append((zs > best_oth)[has])
        self.chance.append((1.0 / match.sum(1).float())[has])
        self.gap.append((zs - (z * oth).sum(1) / oth.sum(1).clamp(min=1))[has])
        r, c = oth.nonzero(as_tuple=True)
        self.pw.append(zs[r] > z[r, c])
        self.pv.append(vis_src[r, c])
        self.pc.append(same_cam[r, c])

    def report(self, title):
        win, chance, gap = torch.cat(self.win), torch.cat(self.chance), torch.cat(self.gap)
        pw, pv, pc = torch.cat(self.pw), torch.cat(self.pv), torch.cat(self.pc)
        say(f'\n  {title}')
        say(f'    G1 source photo is the top-ranked photo of its person: {100 * win.float().mean():5.1f}% of descriptions '
            f'(chance {100 * chance.mean():4.1f}%;  n={len(win)})')
        say(f'    G2 score gap, source minus the person\'s other photos (standardised): {gap.mean():+.3f}  '
            f'(source higher in {100 * (gap > 0).float().mean():.1f}% of descriptions)')
        say(f'    G3 source beats ANOTHER photo of the same person (chance 50%), by visual similarity of that photo '
            f'to the source ({len(pw)} pairs):')
        order = pv.argsort(descending=True)
        n = len(order)
        for lo, hi, name in BINS:
            idx = order[int(lo * n):int(hi * n)]
            say(f'       {name:36s} (similarity {pv[idx].min():.2f}-{pv[idx].max():.2f}): source wins '
                f'{100 * pw[idx].float().mean():5.1f}%   [same camera {100 * pc[idx].float().mean():4.1f}% of these]')
        for cname, m in (('same camera as the source', pc), ('another camera', ~pc)):
            if m.any():
                say(f'       {cname:36s}: source wins {100 * pw[m].float().mean():5.1f}%  ({int(m.sum())} pairs)')


def control(sim, match, src, seed):
    full = torch.ones_like(match)
    ar = torch.arange(sim.shape[0], device=sim.device)
    is_src = torch.zeros_like(match)
    is_src[ar, src] = True
    rnd, ok = random_masks(match, src, 3, seed)
    a = metrics(sim[ok], match[ok], full[ok])
    s = metrics(sim[ok], match[ok], (~is_src)[ok])
    r = [metrics(sim[ok], match[ok], (~m)[ok]) for m in rnd]
    rm = tuple(stats.mean(x[i] for x in r) for i in range(4))
    say(f'    G4 control (n={int(ok.sum())}): Rank-1 all {a[0]:.1f} | source removed {s[0]:.1f} ({s[0] - a[0]:+.1f}) | '
        f'random other photo removed {rm[0]:.1f} ({rm[0] - a[0]:+.1f});  mAP {a[3]:.1f} | {s[3]:.1f} | {rm[3]:.1f}')


# ================================================================================================ PART A
class IERLVariant(IERL):
    def __init__(self, h=16, photo=True, desc=True, attn=True):
        super().__init__(h)
        self.photo, self.desc, self.attn = photo, desc, attn

    def forward(self, z, zn, sn, pm, zt, sj):
        z0 = z[..., None].expand_as(zn)
        if self.attn:
            a = self.att_photo(torch.stack([zn, sn, z0, zn - z0], -1)).squeeze(-1)
        else:
            a = torch.zeros_like(zn)                                    # plain average of the present look-alikes
        w = a.masked_fill(~pm, -1e4).softmax(-1)
        has = pm.any(-1)
        m1 = torch.where(has, (w * zn).sum(-1), z)
        s1 = torch.where(has, (w * sn).sum(-1), torch.zeros_like(z))
        ztt = zt[:, None, :].expand_as(sj)
        rk = torch.linspace(0, 1, zt.shape[1], device=z.device).view(1, 1, -1).expand_as(sj)
        if self.attn:
            u = self.att_desc(torch.stack([ztt, sj, rk, ztt * sj], -1)).squeeze(-1).softmax(-1)
        else:
            u = torch.full_like(sj, 1.0 / sj.shape[-1])
        m2, t2 = (u * sj).sum(-1), (u * ztt).sum(-1)
        if not self.photo:
            m1, s1 = z, torch.zeros_like(z)
        if not self.desc:
            m2, t2 = torch.zeros_like(z), torch.zeros_like(z)
        f = torch.stack([z, m1, s1, m2, t2, m1 - z], -1)
        return z + self.mix_lin(f).squeeze(-1) + self.mix_mlp(f).squeeze(-1)


def train_variant(d, S, L, drop, a, seed=0, **flags):
    torch.manual_seed(seed)
    sim = scores_of(d)
    match = d['tp'].view(-1, 1) == d['gp'].view(1, -1)
    q_idx = torch.arange(len(d['tp']), device=sim.device)
    model = IERLVariant(a.hidden, **flags).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for _ in range(a.steps):
        model.train()
        q = q_idx[torch.randint(len(q_idx), (a.bs,), device=q_idx.device)]
        v = torch.ones(len(q), sim.shape[1], dtype=torch.bool, device=sim.device)
        if drop > 0:
            rows = (torch.rand(len(q), device=sim.device) < drop).nonzero().view(-1)
            v[rows, d['src'][q][rows]] = False
        loss = loss_fn(model(*features(sim[q], v, S, L)), match[q], v, a.tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    model.eval()
    return model


def variants_of(drop, has_feats):
    other_drop = 0.5 if drop == 0 else 0.0
    v = [('full IER-L', dict(), drop, 'enc'),
         ('photo side only', dict(desc=False), drop, 'enc'),
         ('description side only', dict(photo=False), drop, 'enc'),
         ('no learned attention (averages)', dict(attn=False), drop, 'enc'),
         (f'source dropout {other_drop:.1f} instead of {drop:.1f}', dict(), other_drop, 'enc')]
    if has_feats:
        v.append(('matcher image features, not our encoder', dict(), drop, 'feat'))
    return v


# ================================================================================================ RSTPReid
def rstp(a):
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    trained = {}
    abl = {}
    say('================ PART G: IS THE GAP REAL? (RSTPReid test, plain matchers) ================')
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        tm, tkeep, tp = protocols(te)
        simt = scores_of(te)
        if is_aptm:                                                   # visual similarity from the identity encoder
            e = F.normalize(torch.load(op.join(sorters[0], 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
            pos = {n: i for i, n in enumerate(annos_names(a.root_dir, 'test'))}
            e = e[torch.tensor([pos[n] for n in te['names']], device=DEV)]
            vis, vname = e @ e.t(), 'identity encoder (APTM has no separate image features)'
        else:
            vis, vname = te['g'] @ te['g'].t(), 'matcher image features'
        same_cam = te['cam'].view(1, -1) == te['cam'][te['src']].view(-1, 1)
        acc = GapAcc()
        acc.add(simt, tm, te['src'], vis[te['src']], same_cam)
        acc.report(f'{mname} on RSTPReid (visual similarity: {vname})')
        control(simt, tm, te['src'], seed=0)

        for si, s in enumerate(sorters):
            sname = op.basename(op.normpath(s))
            _, ck = load_model(op.join(a.ierl_dir, f'{mname}_{sname}.pt'))
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            src_sets = {'enc': (Sv, St)}
            if not is_aptm:
                src_sets['feat'] = (va['g'] @ va['g'].t(), te['g'] @ te['g'].t())
            Ls = {k: (lookalikes(v[0]), lookalikes(v[1])) for k, v in src_sets.items()}
            for name, flags, drop, srcn in variants_of(ck['drop'], not is_aptm):
                Sv_, St_ = src_sets[srcn]
                Lv_, Lt_ = Ls[srcn]
                model = train_variant(va, Sv_, Lv_, drop, a, **flags)
                if si == 0:
                    trained[(mname, name)] = (model, srcn)
                sc_std = learned_scores(model, simt, tp['standard'], St_, Lt_)
                v_c = tp['source CAMERA removed']
                sc_cam = learned_scores(model, simt, v_c, St_, Lt_)
                r = metrics(sc_std, tm, tp['standard'])
                rc = metrics(sc_cam[tkeep], tm[tkeep], v_c[tkeep])
                if name == 'full IER-L':
                    full_sc, sig = sc_std, None
                else:
                    sig = significance(tm, tp['standard'], sc_std, full_sc)
                abl.setdefault(mname, {}).setdefault(name, []).append((r, rc, sig))
            print(f'  {mname} {sname}: ablation done', flush=True)
        abl[mname]['plain'] = [(metrics(simt, tm, tp['standard']),
                                metrics(simt[tkeep], tm[tkeep], tp['source CAMERA removed'][tkeep]), None)]
    say('\n================ PART A: ABLATION OF IER-L (RSTPReid test, mean +- std over sorter seeds) ================')
    for mname, d in abl.items():
        say(f'\n  {mname}')
        for name in ['plain'] + [k for k in d if k != 'plain']:
            rows = d[name]
            cam = tuple(stats.mean(x[1][i] for x in rows) for i in range(4))
            sig = ''
            if name not in ('plain', 'full IER-L'):
                ss = [x[2] for x in rows]
                sig = ('   full vs this: mAP diff 95% ' + ', '.join(f'[{x[3]:+.2f},{x[4]:+.2f}]' for x in ss) +
                       ' | R1 p ' + ','.join(f'{x[2]:.3f}' for x in ss))
            say(f'    {name:42s} official {row4([x[0] for x in rows])}')
            say(f'    {"":42s} camera-removed test: R1 {cam[0]:.2f}  mAP {cam[3]:.2f}{sig}')
    return trained


# ================================================================================================ ICFG-PEDES
@torch.no_grad()
def icfg(a, trained):
    say('\n================ ICFG-PEDES (gap evidence + ablation; modules trained on RSTPReid VAL, first seed) ================')
    for spec in a.icfg:
        mname, ipath = spec.split('=', 1)
        f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
        t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
        g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
        tpid, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
        src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
        e = F.normalize(torch.load(op.join(a.icfg_sorter, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
        G, Q = g.shape[0], t.shape[0]
        K = K_NB + SPARE
        Ss, Ls = {}, {}
        for nm, emb in (('enc', e), ('feat', g)):
            if not any(k[0] == mname and v[1] == nm for k, v in trained.items()):
                continue
            S = emb @ emb.t()
            L = torch.empty(G, K, dtype=torch.long, device=DEV)
            for r in range(0, G, 2048):
                s_ = S[r:r + 2048].clone()
                s_[torch.arange(s_.shape[0]), torch.arange(r, r + s_.shape[0])] = -2
                L[r:r + 2048] = s_.topk(K, 1).indices
            Ss[nm], Ls[nm] = S, L
        acc = GapAcc()
        H, A, keep_all, ctrl = {}, {}, [], {'all': [], 'src': [], 'rnd': []}
        models = {name: mv for (m, name), mv in trained.items() if m == mname}
        for b in range(0, Q, a.chunk):
            sim = t[b:b + a.chunk] @ g.t()
            n = sim.shape[0]
            sb = src[b:b + a.chunk]
            match = tpid[b:b + a.chunk].view(-1, 1) == gp.view(1, -1)
            same_cam = cam.view(1, -1) == cam[sb].view(-1, 1)
            acc.add(sim, match, sb, g[sb] @ g.t(), same_cam)
            keep_all.append((match & ~same_cam).any(1))
            is_src = torch.zeros_like(match)
            is_src[torch.arange(n), sb] = True
            rnd, ok = random_masks(match, sb, 1, seed=2000 + b)
            for key, v in (('all', torch.ones_like(match)), ('src', ~is_src), ('rnd', ~rnd[0])):
                h, ap = per_query4(sim, match, v)
                ctrl[key].append((h[ok], ap[ok]))
            protos = {'standard': torch.ones_like(match), 'source CAMERA removed': ~(match & same_cam)}
            for pn, v in protos.items():
                sc = {'plain': sim}
                for name, (model, srcn) in models.items():
                    sc[name] = learned_scores(model, sim, v, Ss[srcn], Ls[srcn], bs=a.inner)
                for k, s_ in sc.items():
                    h, ap = per_query4(s_, match, v)
                    H.setdefault((k, pn), []).append(h)
                    A.setdefault((k, pn), []).append(ap)
            if (b // a.chunk) % 20 == 0:
                print(f'  {min(b + a.chunk, Q)}/{Q} descriptions done', flush=True)
        acc.report(f'{mname} on ICFG-PEDES (visual similarity: matcher image features)')
        cc = {k: (torch.cat([x[0] for x in v]), torch.cat([x[1] for x in v])) for k, v in ctrl.items()}
        r1 = {k: 100 * v[0][:, 0].mean().item() for k, v in cc.items()}
        mp = {k: 100 * v[1].mean().item() for k, v in cc.items()}
        say(f'    G4 control (n={len(cc["all"][1])}): Rank-1 all {r1["all"]:.1f} | source removed {r1["src"]:.1f} '
            f'({r1["src"] - r1["all"]:+.1f}) | random other photo removed {r1["rnd"]:.1f} ({r1["rnd"] - r1["all"]:+.1f});'
            f'  mAP {mp["all"]:.1f} | {mp["src"]:.1f} | {mp["rnd"]:.1f}')
        H = {key: torch.cat(v) for key, v in H.items()}
        A = {key: torch.cat(v) for key, v in A.items()}
        keep = torch.cat(keep_all)
        say(f'    ablation on ICFG-PEDES (R1 / R5 / R10 / mAP official | R1 / mAP camera-removed test):')
        for k in ['plain'] + list(models):
            h, ap = H[(k, 'standard')], A[(k, 'standard')]
            hc, apc = H[(k, 'source CAMERA removed')][keep], A[(k, 'source CAMERA removed')][keep]
            say(f'      {k:42s} {100 * h[:, 0].mean():6.2f} / {100 * h[:, 1].mean():6.2f} / {100 * h[:, 2].mean():6.2f} / '
                f'{100 * ap.mean():6.2f}  |  {100 * hc[:, 0].mean():6.2f} / {100 * apc.mean():6.2f}')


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
    p.add_argument('--icfg_sorter', default=RUNS + '/ICFG-PEDES/reid_sorter')
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--ierl_dir', default=RSTP + '/learned_ier')
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--inner', type=int, default=25)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--skip_icfg', type=int, default=0)
    p.add_argument('--out', default=RUNS + '/evidence.txt')
    a = p.parse_args()
    t0 = time.time()
    trained = rstp(a)
    if not a.skip_icfg:
        icfg(a, trained)
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
