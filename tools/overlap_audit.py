"""Two data checks for ICFG-PEDES (ICFG-PEDES and RSTPReid are both built from MSMT17 images).

PART A  which checkpoint the ICFG-PEDES identity encoder started from: relative weight distance
        ||W_encoder - W_candidate|| / ||W_candidate|| over all image-encoder weights, for every candidate checkpoint
PART B  near-duplicate images between the ICFG-PEDES test split and the RSTPReid train / validation / test splits:
        64-bit difference hash, Hamming distance <= 4; counts images and identities and saves example pairs

Only reads files. Run from the repository root:
  python tools/overlap_audit.py       Output: $IERL_ROOT/runs/ICFG-PEDES/overlap_audit.txt and overlap_examples.png
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import os
import os.path as op
import time

import numpy as np
import torch
from PIL import Image

RUNS = (ROOT + '/runs')
p = argparse.ArgumentParser()
p.add_argument('--root_dir', default=(ROOT + '/data'), help='folder that holds RSTPReid/ and ICFG-PEDES/')
p.add_argument('--icfg_root', default='', help='only if ICFG-PEDES/ is in a different folder')
p.add_argument('--encoders', default=RUNS + '/ICFG-PEDES/reid_sorter,' + RUNS + '/ICFG-PEDES/reid_sorter_seed1')
p.add_argument('--candidates', default=','.join([
    (ROOT + '/rde_models/rde_icfg'),
    (ROOT + '/rde_models/rde_rstp'),
    (ROOT + '/rde_models/rde_cuhk'),
    RDE_RSTP_OURS]))
p.add_argument('--max_dist', type=int, default=4)
p.add_argument('--out', default=RUNS + '/ICFG-PEDES/overlap_audit.txt')
a = p.parse_args()
LINES = []
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


# ----------------------------------------------------------------------------------------------- PART A
def visual_weights(path, prefix):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    out = {}
    for k, v in sd.items():
        k2 = k[7:] if k.startswith('module.') else k
        if k2.startswith(prefix) and torch.is_tensor(v) and v.is_floating_point():
            out[k2[len(prefix):]] = v.float()
    return out


def part_a():
    say('================ PART A: starting checkpoint of the ICFG-PEDES identity encoder ================')
    cands = {}
    for c in a.candidates.split(','):
        f = op.join(c, 'best.pth')
        if op.exists(f):
            cands[c] = visual_weights(f, 'base_model.visual.')
            say(f'  candidate {c}  ({len(cands[c])} image-encoder tensors)')
        else:
            say(f'  candidate {c}  NOT FOUND (skipped)')
    for e in a.encoders.split(','):
        f = op.join(e, 'reid_sorter_head_and_visual.pt')
        if not op.exists(f):
            say(f'\n  encoder {e}: file not found')
            continue
        enc = visual_weights(f, 'backbone.visual.')
        say(f'\n  encoder {e}  ({len(enc)} image-encoder tensors)')
        dists = {}
        for c, w in cands.items():
            keys = [k for k in enc if k in w and enc[k].shape == w[k].shape]
            num = sum(((enc[k] - w[k]) ** 2).sum().item() for k in keys) ** 0.5
            den = sum((w[k] ** 2).sum().item() for k in keys) ** 0.5
            dists[c] = (num / max(den, 1e-12), len(keys))
        for c, (d, n) in sorted(dists.items(), key=lambda x: x[1][0]):
            say(f'     relative distance {d:.6f}   ({n} tensors compared)   {c}')
        if dists:
            best = min(dists, key=lambda c: dists[c][0])
            say(f'  -> STARTED FROM: {best}')


# ----------------------------------------------------------------------------------------------- PART B
def dhash(path):
    im = Image.open(path).convert('L').resize((9, 8), Image.BILINEAR)
    x = np.asarray(im, dtype=np.int16)
    bits = (x[:, 1:] > x[:, :-1]).flatten()
    return np.packbits(bits)                       # 8 bytes


def hashes(paths, tag):
    t = time.time()
    out = np.zeros((len(paths), 8), dtype=np.uint8)
    for i, pth in enumerate(paths):
        out[i] = dhash(pth)
        if (i + 1) % 5000 == 0:
            print(f'    {tag}: {i + 1}/{len(paths)} images hashed ({time.time() - t:.0f} s)', flush=True)
    return out


def ann_paths(ds, annos):
    return [op.join(ds.img_dir, an.get('img_path', an.get('file_path'))) for an in annos]


def part_b():
    say('\n================ PART B: RSTPReid images inside the ICFG-PEDES test set ================')
    from datasets.build import __factory as DATASETS
    rs = DATASETS['RSTPReid'](root=a.root_dir, verbose=False)
    ic = DATASETS['ICFG-PEDES'](root=a.icfg_root or a.root_dir, verbose=False)
    ic_paths = ann_paths(ic, ic.test_annos)
    ic_pids = np.array([int(an['id']) for an in ic.test_annos])
    say(f'  ICFG-PEDES test: {len(ic_paths)} images, {len(set(ic_pids))} identities')
    H_ic = torch.from_numpy(hashes(ic_paths, 'ICFG test')).to(DEV)
    table = torch.tensor([bin(i).count('1') for i in range(256)], dtype=torch.uint8, device=DEV)
    pairs_all = {}
    for split, annos in (('train', rs.train_annos), ('val', rs.val_annos), ('test', rs.test_annos)):
        r_paths = ann_paths(rs, annos)
        H_r = torch.from_numpy(hashes(r_paths, f'RSTP {split}')).to(DEV)
        best_d = torch.full((len(ic_paths),), 99, dtype=torch.int32, device=DEV)
        best_j = torch.zeros(len(ic_paths), dtype=torch.long, device=DEV)
        for i in range(0, len(ic_paths), 256):
            x = H_ic[i:i + 256, None, :] ^ H_r[None, :, :]               # [b, R, 8] bytes
            d = table[x.long()].sum(-1, dtype=torch.int32)               # Hamming distance [b, R]
            v, j = d.min(1)
            best_d[i:i + 256], best_j[i:i + 256] = v, j
        hit = (best_d <= a.max_dist).cpu().numpy()
        exact = (best_d == 0).cpu().numpy()
        ids_hit = len(set(ic_pids[hit]))
        say(f'  RSTPReid {split:5s} ({len(r_paths):5d} images): ICFG test images with a near-duplicate: '
            f'{hit.sum():5d} ({100 * hit.mean():.1f}%), exact hash: {exact.sum():5d};  ICFG test identities affected: '
            f'{ids_hit} of {len(set(ic_pids))}')
        jj = best_j.cpu().numpy()
        pairs_all[split] = [(ic_paths[k], r_paths[jj[k]], int(best_d[k])) for k in np.where(hit)[0][:4]]
    # side-by-side examples for checking by eye
    ex = [pp for s in ('train', 'val', 'test') for pp in pairs_all[s]][:12]
    if ex:
        W, Hh = 64, 128
        canvas = Image.new('RGB', (len(ex) * (2 * W + 12), Hh + 4), 'white')
        for n, (pi, pr, _) in enumerate(ex):
            x0 = n * (2 * W + 12)
            canvas.paste(Image.open(pi).convert('RGB').resize((W, Hh)), (x0, 2))
            canvas.paste(Image.open(pr).convert('RGB').resize((W, Hh)), (x0 + W, 2))
        f = op.join(op.dirname(a.out), 'overlap_examples.png')
        canvas.save(f)
        say(f'  example pairs (left: ICFG test, right: RSTPReid) saved to {f}')
        for pi, pr, d in ex:
            say(f'     d={d}  {op.basename(pi)}  <->  {op.basename(pr)}')


def main():
    os.makedirs(op.dirname(a.out), exist_ok=True)
    part_a()
    part_b()
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'\nsaved to {a.out}')


if __name__ == '__main__':
    main()
