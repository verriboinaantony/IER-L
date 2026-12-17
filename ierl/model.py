"""IER-L: the learned identity evidence re-ranker (330 trainable parameters) and its training.

  features()       per (description t, image g): photo-side tokens over g's 8 look-alikes N_8(g) and description-side
                   tokens over the description's top-8 images T_8(t)
  IERL             two attention branches (perceptrons 4 -> 16 -> 1, GELU) and a mixer (linear + 6 -> 16 -> 1);
                   the last layers start at zero, so the module initially reproduces the base model's ranking
  loss_fn()        every correct image must outrank all wrong images of the validation gallery (softplus of
                   log-sum-exp over negatives minus the positive score, temperature tau = 0.5), averaged over all
                   positive pairs
  train()          AdamW (lr 3e-3, weight decay 1e-4, cosine schedule), 400 steps of 64 validation descriptions,
                   source dropout d (the source photo is hidden from positives, negatives and neighbour lists)
  cross_validate() 5-fold cross-validation within the validation split, folds split by person; chooses d in {0, 0.5}
  learned_scores(), lookalikes(), zscore()
                   inference helpers used by every evaluation script

The module is trained on the VALIDATION split only (the base model's scores on its own training pairs are
over-confident); the test split is used once. Trained modules are saved as <save_dir>/<BASE>_<seed>.pt.

Run from the repository root:
  python -m ierl.model                                                    (RSTPReid: IRRA, our RDE run, APTM)
  python -m ierl.model --matchers RDE=$IERL_ROOT/rde_models/rde_rstp
         --out $IERL_ROOT/runs/RSTPReid/learned_ier_released.txt --save_dir $IERL_ROOT/runs/RSTPReid/learned_ier_released
  python -m ierl.model --matchers IRRA=$IERL_ROOT/irra_cuhk_model RDE=$IERL_ROOT/rde_models/rde_cuhk
         --sorters $IERL_ROOT/runs/CUHK-PEDES/reid_sorter $IERL_ROOT/runs/CUHK-PEDES/reid_sorter_seed1
                   $IERL_ROOT/runs/CUHK-PEDES/reid_sorter_seed2
         --out $IERL_ROOT/runs/CUHK-PEDES/learned_ier.txt --save_dir $IERL_ROOT/runs/CUHK-PEDES/learned_ier
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import os
import os.path as op
import statistics as stats
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ierl.baselines import method_scores, photo_sims
from ierl.fixed_ier import choose_official
from ierl.scoring import load_aptm, per_query, scores_of, sign_test_p
from ierl.common import load, protocols

DEV = os.environ.get('IER_DEV', 'cuda')
RUNS = (ROOT + '/runs/RSTPReid')
K_NB, K_TOP, SPARE = 8, 8, 16          # look-alikes per photo, top photos per description, spare candidates
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


# ------------------------------------------------------------------------------------------------ metrics
def metrics(sim, match, valid):
    """Rank-1, Rank-5, Rank-10, mAP (%) over descriptions that still have a correct photo."""
    s = sim.masked_fill(~valid, -1e9)
    order = s.argsort(1, descending=True)
    m = torch.gather(match & valid, 1, order).float()
    pos = m.sum(1)
    ok = pos > 0
    hits = m.cumsum(1)
    prec = hits / torch.arange(1, m.shape[1] + 1, device=m.device)
    ap = (prec * m).sum(1) / pos.clamp(min=1)
    rk = lambda k: 100 * (hits[:, min(k, m.shape[1]) - 1] > 0)[ok].float().mean().item()
    return rk(1), rk(5), rk(10), 100 * ap[ok].mean().item()


def sel(r):
    return r[0] + 0.5 * r[3]                                       # same selection score as before: R1 + 0.5 mAP


def fmt(r):
    return f'R1 {r[0]:6.2f}  R5 {r[1]:6.2f}  R10 {r[2]:6.2f}  mAP {r[3]:6.2f}'


def significance(match, valid, base, mine, n_boot=2000):
    h0, a0 = per_query(base, match, valid)
    h1, a1 = per_query(mine, match, valid)
    fixed, broken = int(((h1 == 1) & (h0 == 0)).sum()), int(((h1 == 0) & (h0 == 1)).sum())
    g = torch.Generator(device=a0.device).manual_seed(0)
    diff = a1 - a0
    boots = diff[torch.randint(0, len(diff), (n_boot, len(diff)), generator=g, device=diff.device)].mean(1) * 100
    return fixed, broken, sign_test_p(fixed, broken), boots.quantile(0.025).item(), boots.quantile(0.975).item()


# ------------------------------------------------------------------------------------------------ evidence
def lookalikes(S):
    S2 = S.clone()
    S2.fill_diagonal_(-2)
    return S2.topk(K_NB + SPARE, 1).indices                         # [G, K_NB+SPARE], self excluded


def zscore(sim, valid):
    m = valid.float()
    n = m.sum(1, keepdim=True).clamp(min=1)
    mu = (sim * m).sum(1, keepdim=True) / n
    sd = ((((sim - mu) ** 2) * m).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-6)
    return (sim - mu) / sd


def features(sim, valid, S, L):
    """Leak-free: look-alikes and top matches are taken only among the photos PRESENT for each description.
    Scores are standardised per description (z-scores), so the module does not depend on a base model's scale."""
    B, G = sim.shape
    z = zscore(sim, valid)
    pres = valid[:, L]                                              # [B,G,K+SPARE]
    take = pres & (pres.long().cumsum(-1) <= K_NB)
    order = torch.argsort((~take).float(), dim=-1, stable=True)[..., :K_NB]
    nb = torch.gather(L.expand(B, -1, -1), 2, order)                # [B,G,K]  look-alikes
    pm = torch.gather(take, 2, order)                               # False = slot not filled by a present photo
    zn = torch.gather(z[:, None, :].expand(-1, G, -1), 2, nb)       # look-alikes' scores for this description
    rows = torch.arange(G, device=sim.device).view(1, -1, 1).expand(B, -1, K_NB)
    sn = S[rows, nb]                                                # how alike photo and look-alike are
    zt, jt = z.masked_fill(~valid, -1e4).topk(K_TOP, 1)             # description's top photos (present only)
    sj = S[jt].transpose(1, 2)                                      # [B,G,K]  likeness of each photo to them
    return z, zn, sn, pm, zt, sj


class IERL(nn.Module):
    """IER with learned weights; starts exactly as the plain base model (mixing layers are zero at the start)."""

    def __init__(self, h=16):
        super().__init__()
        self.att_photo = nn.Sequential(nn.Linear(4, h), nn.GELU(), nn.Linear(h, 1))
        self.att_desc = nn.Sequential(nn.Linear(4, h), nn.GELU(), nn.Linear(h, 1))
        self.mix_lin = nn.Linear(6, 1)
        self.mix_mlp = nn.Sequential(nn.Linear(6, h), nn.GELU(), nn.Linear(h, 1))
        for layer in (self.mix_lin, self.mix_mlp[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z, zn, sn, pm, zt, sj):
        z0 = z[..., None].expand_as(zn)
        a = self.att_photo(torch.stack([zn, sn, z0, zn - z0], -1)).squeeze(-1).masked_fill(~pm, -1e4)
        w = a.softmax(-1)
        has = pm.any(-1)
        m1 = torch.where(has, (w * zn).sum(-1), z)                  # photo side: trusted look-alikes' scores
        s1 = torch.where(has, (w * sn).sum(-1), torch.zeros_like(z))
        ztt = zt[:, None, :].expand_as(sj)
        rk = torch.linspace(0, 1, zt.shape[1], device=z.device).view(1, 1, -1).expand_as(sj)
        u = self.att_desc(torch.stack([ztt, sj, rk, ztt * sj], -1)).squeeze(-1).softmax(-1)
        m2, t2 = (u * sj).sum(-1), (u * ztt).sum(-1)                # description side: likeness to the top matches
        f = torch.stack([z, m1, s1, m2, t2, m1 - z], -1)
        return z + self.mix_lin(f).squeeze(-1) + self.mix_mlp(f).squeeze(-1)


def loss_fn(f, match, valid, tau):
    """every correct photo on its own must beat all wrong photos (softplus of log-sum-exp)."""
    pos, neg = match & valid, ~match & valid
    lse = (f / tau).masked_fill(~neg, -1e4).logsumexp(1, keepdim=True)
    per = F.softplus(lse - f / tau)
    return (per * pos).sum() / pos.sum().clamp(min=1)


def train(d, S, L, q_idx, drop, a, seed):
    torch.manual_seed(seed)
    sim = scores_of(d)
    match = d['tp'].view(-1, 1) == d['gp'].view(1, -1)
    model = IERL(a.hidden).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for _ in range(a.steps):
        model.train()
        q = q_idx[torch.randint(len(q_idx), (a.bs,), device=q_idx.device)]
        v = torch.ones(len(q), sim.shape[1], dtype=torch.bool, device=sim.device)
        if drop > 0:                                                # source dropout
            rows = (torch.rand(len(q), device=sim.device) < drop).nonzero().view(-1)
            v[rows, d['src'][q][rows]] = False
        f = model(*features(sim[q], v, S, L))
        loss = loss_fn(f, match[q], v, a.tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    model.eval()
    return model


@torch.no_grad()
def learned_scores(model, sim, valid, S, L, bs=100):
    out = torch.empty_like(sim)
    for b in range(0, sim.shape[0], bs):
        out[b:b + bs] = model(*features(sim[b:b + bs], valid[b:b + bs], S, L))
    return out


def person_folds(d, n):
    ids = d['tp'].unique().cpu()
    perm = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))].tolist()
    fold = {p: i % n for i, p in enumerate(perm)}
    return torch.tensor([fold[p] for p in d['tp'].cpu().tolist()], device=d['tp'].device)


def cross_validate(d, S, L, drop, a):
    """each description is scored by a module that never saw that description's PERSON."""
    sim = scores_of(d)
    match = d['tp'].view(-1, 1) == d['gp'].view(1, -1)
    fo = person_folds(d, a.folds)
    out = torch.empty_like(sim)
    full = torch.ones_like(match)
    for k in range(a.folds):
        tr_q, ho_q = (fo != k).nonzero().view(-1), (fo == k).nonzero().view(-1)
        m = train(d, S, L, tr_q, drop, a, seed=k)
        out[ho_q] = learned_scores(m, sim[ho_q], full[ho_q], S, L)
    return metrics(out, match, full)


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[
        ('IRRA=' + ROOT + '/irra_rstp_model'),
        'RDE=' + RDE_RSTP_OURS,
        ('APTM=' + ROOT + '/aptm_models/ft_rstp')], help='NAME=folder ; a name starting with APTM = APTM scores')
    p.add_argument('--sorters', nargs='+',
                   default=[RUNS + '/reid_sorter', RUNS + '/reid_sorter_seed1', RUNS + '/reid_sorter_seed2'])
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--out', default=RUNS + '/learned_ier.txt')
    p.add_argument('--save_dir', default=RUNS + '/learned_ier')
    a = p.parse_args()
    t0 = time.time()
    os.makedirs(a.save_dir, exist_ok=True)
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'sorter seeds found: {len(sorters)} ({", ".join(op.basename(s) for s in sorters)})')
    say(f'IER-L: {K_NB} look-alikes, top-{K_TOP} matches, hidden {a.hidden}, {a.steps} steps, '
        f'batch {a.bs}, lr {a.lr}, tau {a.tau}, {a.folds}-fold cross-validation by person on VAL')
    labels = ('plain', 'fixed IER', 'IER-L')
    summary, decision = {}, {}
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        say(f'\n######## {mname} ########')
        per_seed = {k: [] for k in labels}
        gaps = []
        for s in sorters:
            sname = op.basename(op.normpath(s))
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            st = choose_official('both', va, Sv)
            vm = va['tp'].view(-1, 1) == va['gp'].view(1, -1)
            full_v = torch.ones_like(vm)
            r_fix_v = metrics(method_scores('both', va, Sv, st)['standard'], vm, full_v)
            r_plain_v = metrics(scores_of(va), vm, full_v)
            say(f'  sorter {sname}: fixed IER settings chosen on VAL = {st}')
            say(f'    VAL  plain                      {fmt(r_plain_v)}')
            say(f'    VAL  fixed IER (tuned on all VAL) {fmt(r_fix_v)}')
            cv = {}
            for drop in (0.0, 0.5):
                cv[drop] = cross_validate(va, Sv, Lv, drop, a)
                say(f'    VAL  IER-L cross-val, source dropout {drop:.1f}  {fmt(cv[drop])}')
            drop = max(cv, key=lambda k: sel(cv[k]))
            gaps.append(sel(cv[drop]) - sel(r_fix_v))
            say(f'    chosen on VAL: source dropout {drop:.1f}; IER-L minus fixed IER (R1 + 0.5 mAP) = {gaps[-1]:+.2f}')

            model = train(va, Sv, Lv, torch.arange(len(va['tp']), device=va['tp'].device), drop, a, seed=0)
            torch.save({'state': model.state_dict(), 'drop': drop, 'hidden': a.hidden},
                       op.join(a.save_dir, f'{mname}_{sname}.pt'))
            match, keep, protos = protocols(te)
            sim = scores_of(te)
            sc = {'plain': {pn: sim for pn in protos},
                  'fixed IER': method_scores('both', te, St, st),
                  'IER-L': {pn: learned_scores(model, sim, v, St, Lt) for pn, v in protos.items()}}
            for k in labels:
                r = metrics(sc[k]['standard'], match, protos['standard'])
                per_seed[k].append(r)
                say(f'    TEST official  {k:10s} {fmt(r)}')
            for base in ('plain', 'fixed IER'):
                fx, br, pv, lo, hi = significance(match, protos['standard'], sc[base]['standard'], sc['IER-L']['standard'])
                say(f'    IER-L vs {base:9s}: Rank-1 {fx} fixed / {br} broken, p={pv:.3f} '
                    f'{"(significant)" if pv < 0.05 else "(n.s.)"} | mAP diff 95% [{lo:+.2f}, {hi:+.2f}]')
            for pn in ('source removed', 'source CAMERA removed'):
                v = protos[pn]
                rr = {k: metrics(sc[k][pn][keep], match[keep], v[keep]) for k in labels}
                ex = '  '.join(f'{k} {rr[k][0]:.2f}/{rr[k][3]:.2f}' for k in labels)
                say(f'    extra analysis, {pn:22s} R1/mAP: {ex}')
        summary[mname] = per_seed
        decision[mname] = stats.mean(gaps)

    say('\n================ TEST, official RSTPReid protocol, mean +- std over sorter seeds ================')
    sd = (lambda x: stats.stdev(x) if len(x) > 1 else 0.0)
    for mname, per_seed in summary.items():
        for k in labels:
            cols = []
            for i, nm in enumerate(('R1', 'R5', 'R10', 'mAP')):
                xs = [r[i] for r in per_seed[k]]
                cols.append(f'{nm} {stats.mean(xs):6.2f} +- {sd(xs):4.2f}')
            say(f'  {mname:6s} {k:10s} ' + '   '.join(cols))
    wins = [m for m, g in decision.items() if g >= 0.3]
    say('\n================ PRE-DECLARED DECISION (cross-validation on VAL only) ================')
    for m, g in decision.items():
        say(f'  {m:6s} IER-L minus fixed IER on VAL (R1 + 0.5 mAP, mean over seeds): {g:+.2f}  '
            f'{"-> IER-L better" if g >= 0.3 else "-> not better"}')
    need = 2 if len(decision) >= 3 else len(decision)
    say(f'  VERDICT: {"IER-L becomes the main method" if len(wins) >= need else "keep fixed IER as the main method; report IER-L as a variant"}'
        f' ({len(wins)} of {len(decision)} matchers better, needed {need})')
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
