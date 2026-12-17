"""Qualitative figures and their supporting statistics (released RDE on the RSTPReid test split).

  fig_ranking.png    base-model top-10 vs IER-L top-10 (green: described person; red: others); three typical successes
                     and the largest AP drop, selected automatically
  fig_attention.png  photo-side weights over the 8 look-alikes and description-side weights over the top-8 images (Fig. 3)
  fig_tsne.png       t-SNE of the same images in the base model's image features and in the identity encoder
  stats.json         attention share on same-identity images (vs. uniform weights) and neighbour purity in both spaces

Run from the repository root: python -m ierl.qualitative       Output: <runs>/qualitative/
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import json
import os
import os.path as op
import random
import textwrap

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ierl.baselines import photo_sims
from ierl.main_experiments import load_model
from ierl.model import K_NB, K_TOP, learned_scores, lookalikes, zscore
from ierl.scoring import scores_of
from ierl.common import load, protocols

RSTP = (ROOT + '/runs/RSTPReid')
p = argparse.ArgumentParser()
p.add_argument('--model_dir', default=(ROOT + '/rde_models/rde_rstp'))
p.add_argument('--module', default=RSTP + '/learned_ier_released/RDE_reid_sorter.pt')
p.add_argument('--sorter', default=RSTP + '/reid_sorter')
p.add_argument('--root_dir', default=(ROOT + '/data'))
p.add_argument('--out', default=(ROOT + '/runs/qualitative'))
p.add_argument('--blur', type=int, default=0)
p.add_argument('--topn', type=int, default=10)
p.add_argument('--tsne_ids', type=int, default=20)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
TW, TH = 96, 192                                    # photo tile size in the figures (1:2, like the crops)
GREEN, RED, INK = (46, 139, 87), (200, 60, 50), (38, 38, 38)


def font(sz, bold=False):
    for f in (('arialbd.ttf' if bold else 'arial.ttf'), 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def tile(path, border):
    im = Image.open(path).convert('RGB').resize((TW, TH), Image.LANCZOS)
    if a.blur:
        box = (0, 0, TW, int(0.24 * TH))
        im.paste(im.crop(box).filter(ImageFilter.GaussianBlur(5)), box)
    out = Image.new('RGB', (TW + 8, TH + 8), border)
    out.paste(im, (4, 4))
    return out


def avg_prec(order, pos):
    hits, s = 0, 0.0
    for r, g in enumerate(order, 1):
        if g in pos:
            hits += 1
            s += hits / r
    return s / max(len(pos), 1)


@torch.no_grad()
def attention(model, sim, valid, S, L):
    """the module's own attention weights. Returns per description: look-alike ids [B,G,8] with weights,
    and the description's top-8 ids [B,8] with weights [B,G,8] (same computation as IERL.forward)."""
    B, G = sim.shape
    z = zscore(sim, valid)
    pres = valid[:, L]
    take = pres & (pres.long().cumsum(-1) <= K_NB)
    order = torch.argsort((~take).float(), dim=-1, stable=True)[..., :K_NB]
    nb = torch.gather(L.expand(B, -1, -1), 2, order)
    pm = torch.gather(take, 2, order)
    zn = torch.gather(z[:, None, :].expand(-1, G, -1), 2, nb)
    rows = torch.arange(G, device=sim.device).view(1, -1, 1).expand(B, -1, K_NB)
    sn = S[rows, nb]
    z0 = z[..., None].expand_as(zn)
    zt, jt = z.masked_fill(~valid, -1e4).topk(K_TOP, 1)
    from ierl.model import features
    f_z, f_zn, f_sn, f_pm, f_zt, f_sj = features(sim, valid, S, L)
    assert torch.equal(f_zn, zn) and torch.equal(f_sj, S[jt].transpose(1, 2)), 'attention inputs differ from the model'
    w = model.att_photo(torch.stack([zn, sn, z0, zn - z0], -1)).squeeze(-1).masked_fill(~pm, -1e4).softmax(-1)
    sj = S[jt].transpose(1, 2)
    ztt = zt[:, None, :].expand_as(sj)
    rk = torch.linspace(0, 1, K_TOP, device=sim.device).view(1, 1, -1).expand_as(sj)
    u = model.att_desc(torch.stack([ztt, sj, rk, ztt * sj], -1)).squeeze(-1).softmax(-1)
    return nb, w, pm, jt, u


def main():
    from datasets.build import __factory as DATASETS
    ds = DATASETS['RSTPReid'](root=a.root_dir, verbose=False)
    if isinstance(getattr(ds, 'test', None), dict) and 'img_paths' in ds.test:     # already full paths, feature order
        paths, caps = list(ds.test['img_paths']), list(ds.test['captions'])
    else:
        paths = [op.join(ds.img_dir, an.get('img_path', an.get('file_path'))) for an in ds.test_annos]
        caps = [c for an in ds.test_annos for c in an['captions']]
    print('first photo:', paths[0])

    va, te = load(a.model_dir, 'val', a.root_dir), load(a.model_dir, 'test', a.root_dir)
    model, _ = load_model(a.module)
    model.eval()
    ns = argparse.Namespace(photo_sim='sorter', aptm_dir='', emb_dir=a.sorter, root_dir=a.root_dir)
    _, S = photo_sims(ns, va, te)
    L = lookalikes(S)
    sim = scores_of(te)
    match, _, tp = protocols(te)
    v = tp['standard']
    gp = te['gp']
    with torch.no_grad():
        new = learned_scores(model, sim, v, S, L)
    Q, G = sim.shape
    assert len(paths) == G and len(caps) == Q, 'dataset order does not match the features'
    print(f'{Q} descriptions x {G} photos')
    stats = {}

    # ------------------------------------------------------------------ 1. ranking examples
    cands, fails = [], []
    for q in range(Q):
        pos = set(match[q].nonzero().flatten().tolist())
        if len(pos) < 4:
            continue
        o_old = sim[q].argsort(descending=True).tolist()
        o_new = new[q].argsort(descending=True).tolist()
        gain = avg_prec(o_new, pos) - avg_prec(o_old, pos)
        old5, new5 = sum(g in pos for g in o_old[:5]), sum(g in pos for g in o_new[:5])
        if o_old[0] in pos and o_new[0] in pos and old5 <= 2 and new5 >= 4:
            cands.append((gain, q, o_old, o_new, pos))
        if gain < 0:
            fails.append((gain, q, o_old, o_new, pos))
    if len(cands) < 3:                                   # too few strict examples: allow any top-5 gain with top-1 kept
        print(f'only {len(cands)} strict examples; using the relaxed rule (more correct photos in the top 5)')
        cands = []
        for q in range(Q):
            pos = set(match[q].nonzero().flatten().tolist())
            if len(pos) < 3:
                continue
            o_old = sim[q].argsort(descending=True).tolist()
            o_new = new[q].argsort(descending=True).tolist()
            if o_old[0] in pos and o_new[0] in pos and sum(g in pos for g in o_new[:5]) > sum(g in pos for g in o_old[:5]):
                cands.append((avg_prec(o_new, pos) - avg_prec(o_old, pos), q, o_old, o_new, pos))
        stats['relaxed_rule'] = True
    cands.sort(key=lambda c: -c[0])
    fails.sort(key=lambda c: c[0])
    # typical (not only the single best): take the 1st, the middle and the last third of the qualifying searches
    pick = [cands[i] for i in sorted({0, len(cands) // 3, (2 * len(cands)) // 3})] if cands else []
    pick = pick[:3] + fails[:1]
    stats['ranking'] = {'qualifying_successes': len(cands), 'searches_with_lower_AP': len(fails),
                        'searches_with_4_or_more_photos': sum(1 for q in range(Q) if int(match[q].sum()) >= 4)}
    n = a.topn
    lw, gap, cap_h, row_h = 150, 4, 46, TH + 8 + 22
    Wfig = lw + n * (TW + 8 + gap) + 10
    fig = Image.new('RGB', (Wfig, len(pick) * (cap_h + 2 * row_h + 18) + 10), 'white')
    dr = ImageDraw.Draw(fig)
    y = 8
    info = []
    for k, (gain, q, o_old, o_new, pos) in enumerate(pick):
        kind = 'failure case' if k == len(pick) - 1 and gain < 0 else 'success'
        txt = textwrap.shorten(caps[q], 230)
        head = f'({chr(97 + k)}) ' + ('Failure case. ' if kind == 'failure case' else '')
        dr.text((8, y), head + '"' + textwrap.fill(txt, 160) + '"', fill=INK, font=font(13))
        y += cap_h
        rank_old = {g: r + 1 for r, g in enumerate(o_old)}
        for row, (lab, order) in enumerate((('Matcher (RDE)', o_old), ('+ IER-L (ours)', o_new))):
            dr.text((8, y + TH // 2), lab, fill=INK, font=font(14, bold=(row == 1)))
            for i, g in enumerate(order[:n]):
                x0 = lw + i * (TW + 8 + gap)
                fig.paste(tile(paths[g], GREEN if g in pos else RED), (x0, y))
                tag = f'{i + 1}' if row == 0 else (f'{i + 1}  (was {rank_old[g]})' if rank_old[g] != i + 1 else f'{i + 1}')
                dr.text((x0 + 2, y + TH + 10), tag, fill=INK, font=font(12))
            y += row_h
        y += 18
        info.append({'panel': chr(97 + k), 'kind': kind, 'query': q, 'caption': caps[q], 'ap_change': round(gain, 4),
                     'matcher_top10_correct': sum(g in pos for g in o_old[:n]),
                     'ierl_top10_correct': sum(g in pos for g in o_new[:n]), 'person_photos': len(pos)})
    fig.save(op.join(a.out, 'fig_ranking.png'), dpi=(300, 300))
    stats['ranking']['panels'] = info
    print('saved fig_ranking.png')

    # ------------------------------------------------------------------ 2. attention: one example + whole test set
    nb_all, w_all, pm_all, jt_all, u_all = [], [], [], [], []
    share_att, share_uni, dshare_att, dshare_uni = [], [], [], []
    for b in range(0, Q, 100):
        s_ = sim[b:b + 100]
        v_ = v[b:b + 100]
        nb, w, pm, jt, u = attention(model, s_, v_, S, L)
        topc = s_.topk(50, 1).indices                                    # candidates that matter: base model top-50
        mask = torch.zeros_like(v_)
        mask.scatter_(1, topc, True)
        same = gp[nb] == gp.view(1, -1, 1)                               # look-alike is the same person as the photo
        ok = mask & pm.all(-1) & same.any(-1) & (~same).any(-1)          # mixed neighbourhoods only
        share_att.append((w * same).sum(-1)[ok])
        share_uni.append(same.float().mean(-1)[ok])
        dsame = gp[jt][:, None, :] == gp.view(1, -1, 1)                  # top photo is the same person as the photo
        dok = mask & dsame.any(-1) & (~dsame).any(-1)
        dshare_att.append((u * dsame).sum(-1)[dok])
        dshare_uni.append(dsame.float().mean(-1)[dok])
        if b == 0 or (pick and b <= pick[0][1] < b + 100):
            nb_all.append((b, nb, w, jt, u))
    sa, su = torch.cat(share_att), torch.cat(share_uni)
    da, du = torch.cat(dshare_att), torch.cat(dshare_uni)
    stats['attention'] = {
        'photo_side': {'pairs': int(sa.numel()), 'weight_on_same_person_lookalikes_attention': round(100 * sa.mean().item(), 1),
                       'weight_on_same_person_lookalikes_plain_average': round(100 * su.mean().item(), 1)},
        'description_side': {'pairs': int(da.numel()), 'weight_on_same_person_top_photos_attention': round(100 * da.mean().item(), 1),
                             'weight_on_same_person_top_photos_plain_average': round(100 * du.mean().item(), 1)}}
    print('attention:', json.dumps(stats['attention']))
    if pick:
        gain, q, o_old, o_new, pos = pick[0]
        rank_old = {g: r + 1 for r, g in enumerate(o_old)}
        mover = max((g for g in o_new[:n] if g in pos), key=lambda g: rank_old[g] - o_new.index(g))
        b, nb, w, jt, u = next(x for x in nb_all if x[0] <= q < x[0] + 100)
        qi = q - b
        lk = nb[qi, mover].tolist()
        wl = w[qi, mover].tolist()
        tj = jt[qi].tolist()
        wj = u[qi, mover].tolist()
        bar_h = 70
        Wa = 180 + 8 * (TW + 8 + gap) + 10
        fa = Image.new('RGB', (Wa, 2 * (TH + 8 + bar_h + 58) + 40), 'white')
        d2 = ImageDraw.Draw(fa)
        fa.paste(tile(paths[mover], GREEN), (20, 40))
        d2.text((14, 40 + TH + 14), f'photo g\nrank {rank_old[mover]} -> {o_new.index(mover) + 1}', fill=INK, font=font(13, True))
        for row, (title, ids, ws, col) in enumerate((('Photo side: look-alikes of photo g, attention α', lk, wl, (232, 149, 74)),
                                                     ('Description side: the description\'s top-8 photos, attention β', tj, wj, (107, 149, 201)))):
            y0 = 10 + row * (TH + 8 + bar_h + 58)
            d2.text((180, y0), title, fill=INK, font=font(14, True))
            mx = max(ws) if ws else 1
            for i, (g2, wt) in enumerate(zip(ids, ws)):
                x0 = 180 + i * (TW + 8 + gap)
                same_g = int(gp[g2]) == int(gp[mover])
                fa.paste(tile(paths[g2], GREEN if same_g else RED), (x0, y0 + 24))
                hh = int(bar_h * wt / mx)
                yb = y0 + 24 + TH + 8 + 8 + bar_h
                d2.rectangle([x0 + 20, yb - hh, x0 + TW - 12, yb], fill=col)
                d2.text((x0 + 22, yb + 4), f'{wt:.2f}', fill=INK, font=font(12))
        fa.save(op.join(a.out, 'fig_attention.png'), dpi=(300, 300))
        stats['attention']['example'] = {'query': q, 'photo': mover, 'rank_before': rank_old[mover], 'rank_after': o_new.index(mover) + 1,
                                         'lookalike_same_person': [int(gp[x]) == int(gp[mover]) for x in lk],
                                         'lookalike_weights': [round(x, 3) for x in wl],
                                         'top8_same_person': [int(gp[x]) == int(gp[mover]) for x in tj],
                                         'top8_weights': [round(x, 3) for x in wj]}
        print('saved fig_attention.png')

    json.dump(stats, open(op.join(a.out, 'stats.json'), 'w'), indent=1)
    # ------------------------------------------------------------------ 3. t-SNE + neighbour purity, two spaces
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError as e:
        print(f'\n!! {e}. Install once with:   pip install matplotlib scikit-learn   and run this script again.')
        return
    E_match = te['g'].float()
    E_id = torch.nn.functional.normalize(torch.load(op.join(a.sorter, 'test_sorter_emb.pt'), weights_only=False).float().to(E_match.device), dim=1)
    cam = te['cam']

    def purity(E):
        Sm = E @ E.t()
        Sm.fill_diagonal_(-2)
        nn4 = Sm.topk(4, 1).indices
        return round(100 * (gp[nn4] == gp.view(-1, 1)).float().mean().item(), 1)

    def xcam_r1(E):                                                       # nearest photo from ANOTHER camera
        Sm = E @ E.t()
        Sm[cam.view(-1, 1) == cam.view(1, -1)] = -2
        has = ((gp.view(-1, 1) == gp.view(1, -1)) & (cam.view(-1, 1) != cam.view(1, -1))).any(1)
        nn1 = Sm.argmax(1)
        return round(100 * (gp[nn1] == gp)[has].float().mean().item(), 1)

    stats['identity'] = {'matcher_image_features': {'same_person_in_4_nearest_%': purity(E_match), 'cross_camera_rank1_%': xcam_r1(E_match)},
                         'identity_encoder': {'same_person_in_4_nearest_%': purity(E_id), 'cross_camera_rank1_%': xcam_r1(E_id)}}
    print('identity:', json.dumps(stats['identity']))
    ids = sorted({int(x) for x in gp.tolist() if len({int(c) for c in cam[gp == x].tolist()}) >= 3})
    random.Random(0).shuffle(ids)
    ids = ids[:a.tsne_ids]
    sel = torch.tensor([i for i in range(G) if int(gp[i]) in ids], device=gp.device)
    cmap = plt.get_cmap('tab20')
    marks = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<', '>']
    camids = sorted({int(c) for c in cam[sel].tolist()})
    fig2, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, (title, E) in zip(axes, (('Matcher image features', E_match), ('Identity encoder', E_id))):
        X = E[sel].cpu().numpy()
        Y = TSNE(n_components=2, perplexity=10, init='pca', random_state=0).fit_transform(X)
        for j, i in enumerate(sel.tolist()):
            c = cmap(ids.index(int(gp[i])) % 20)
            ax.scatter(Y[j, 0], Y[j, 1], s=22, color=c, marker=marks[camids.index(int(cam[i])) % len(marks)],
                       edgecolors='white', linewidths=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
    fig2.tight_layout()
    fig2.savefig(op.join(a.out, 'fig_tsne.png'), dpi=300)
    fig2.savefig(op.join(a.out, 'fig_tsne.pdf'))
    stats['tsne'] = {'identities': ids, 'photos': int(sel.numel()), 'cameras': camids}
    print('saved fig_tsne.png / .pdf')

    json.dump(stats, open(op.join(a.out, 'stats.json'), 'w'), indent=1)
    print('\n#################### SUMMARY ####################')
    print(json.dumps(stats, indent=1)[:4000])
    print('saved to', a.out)


if __name__ == '__main__':
    main()
