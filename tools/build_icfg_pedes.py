"""Build a complete ICFG-PEDES image folder in $IERL_ROOT/data/ICFG-PEDES from the original downloads (read only).

ICFG-PEDES images come from MSMT17 and keep their MSMT17 file names, so images missing from an ICFG-PEDES download are
taken from MSMT17. A safety check runs first: for 500 images present in both, the files must match for at least 95%,
and every missing image must have exactly one MSMT17 match.

  python tools/build_icfg_pedes.py --check      (only checks and reports)
  python tools/build_icfg_pedes.py              (checks, then copies if the check passes)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RAW_DATA, ROOT  # noqa: E402
import argparse
import collections
import hashlib
import json
import os
import os.path as op
import random
import shutil
import sys

from PIL import Image


def md5(p):
    with open(p, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--icfg', default=(RAW_DATA + '/ICFG-PEDES'))
    p.add_argument('--msmt', default=(RAW_DATA + '/msmt17'))
    p.add_argument('--out', default=(ROOT + '/data/ICFG-PEDES'))
    p.add_argument('--shared_root', default=RAW_DATA)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if op.abspath(a.out).lower().startswith(op.abspath(a.shared_root).lower()):
        sys.exit('refusing: the output folder is inside the shared datasets folder')

    d = json.load(open(op.join(a.icfg, 'ICFG-PEDES.json')))
    src_dir = op.join(a.icfg, 'imgs')
    print(f'ICFG-PEDES annotations: {len(d)} photos', flush=True)

    by_base = collections.defaultdict(list)
    for dp, _, fs in os.walk(a.msmt):
        for f in fs:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                by_base[f].append(op.join(dp, f))
    print(f'MSMT17 photos found: {sum(len(v) for v in by_base.values())}', flush=True)

    def resolve(fp):
        cands = by_base.get(op.basename(fp), [])
        if len(cands) == 1:
            return cands[0], 'unique name'
        if len(cands) > 1:                                   # same name twice: use the person folder as well
            tail = '/'.join(fp.replace('\\', '/').split('/')[-2:]).lower()
            hit = [c for c in cands if c.replace('\\', '/').lower().endswith(tail)]
            return (hit[0], 'name + folder') if len(hit) == 1 else (None, 'ambiguous')
        return None, 'not found'

    present = [x for x in d if op.exists(op.join(src_dir, x['file_path']))]
    missing = [x for x in d if not op.exists(op.join(src_dir, x['file_path']))]
    print(f'in the shared ICFG copy: {len(present)} present, {len(missing)} missing', flush=True)

    # 1) is the name-based mapping right? compare with photos we already have
    chk = collections.Counter()
    for x in random.Random(0).sample(present, min(500, len(present))):
        s, how = resolve(x['file_path'])
        if s is None:
            chk[how] += 1
            continue
        own = op.join(src_dir, x['file_path'])
        if md5(s) == md5(own):
            chk['same bytes'] += 1
        elif Image.open(s).size == Image.open(own).size:
            chk['same picture size (bytes differ)'] += 1
        else:
            chk['DIFFERENT picture'] += 1
    n = sum(chk.values())
    good = chk['same bytes'] + chk['same picture size (bytes differ)']
    print(f'\nmapping check on {n} photos we already have: {dict(chk)}  -> {100 * good / max(n, 1):.1f}% match',
          flush=True)

    # 2) can every missing photo be found?
    res = collections.Counter(resolve(x['file_path'])[1] for x in missing)
    print(f'missing photos found in MSMT17: {dict(res)}', flush=True)
    bad = res['ambiguous'] + res['not found']
    ok = good >= 0.95 * n and bad == 0
    print('\nCHECK PASSED' if ok else '\nCHECK FAILED -> nothing copied; paste this output to Claude', flush=True)
    if a.check or not ok:
        return

    # 3) copy everything into our own folder
    os.makedirs(op.join(a.out, 'imgs'), exist_ok=True)
    stats = collections.Counter()
    for i, x in enumerate(d, 1):
        dst = op.join(a.out, 'imgs', x['file_path'])
        if op.exists(dst):
            stats['already there'] += 1
        else:
            own = op.join(src_dir, x['file_path'])
            s = own if op.exists(own) else resolve(x['file_path'])[0]
            os.makedirs(op.dirname(dst), exist_ok=True)
            shutil.copy2(s, dst)
            stats['from ICFG copy' if s == own else 'from MSMT17'] += 1
        if i % 5000 == 0:
            print(f'  {i}/{len(d)} done', flush=True)
    shutil.copy2(op.join(a.icfg, 'ICFG-PEDES.json'), op.join(a.out, 'ICFG-PEDES.json'))
    still = sum(not op.exists(op.join(a.out, 'imgs', x['file_path'])) for x in d)
    print(f'\ncopied: {dict(stats)}   still missing: {still}', flush=True)
    sp = collections.Counter(x['split'] for x in d)
    print(f'ICFG-PEDES ready in {a.out}  (splits: {dict(sp)})' if still == 0 else 'SOME PHOTOS STILL MISSING', flush=True)


if __name__ == '__main__':
    main()
