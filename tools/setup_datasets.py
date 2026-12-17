"""Arrange CUHK-PEDES and RSTPReid in $IERL_ROOT/data the way the IRRA / RDE data loaders expect.

Before running, put the RSTPReid download (imgs/ and data_captions.json) and the CUHK-PEDES annotation file
reid_raw.json in $IERL_ROOT/data, and the CUHK-PEDES images in $IERL_RAW_DATA/CUHK-PEDES/imgs. The script moves the
RSTPReid files into $IERL_ROOT/data/RSTPReid and writes $IERL_ROOT/data/CUHK-PEDES/reid_raw.json, whose image paths point
to the downloaded CUHK-PEDES images (no large copy is made).

  python tools/setup_datasets.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import RAW_DATA, ROOT  # noqa: E402
import collections
import json
import os
import shutil

HERE = ROOT + '/data'          # the script used to live in this folder
SHARED_CUHK_IMGS = (RAW_DATA + '/CUHK-PEDES/imgs')


def stats(name, annos):
    sp = collections.Counter(a['split'] for a in annos)
    ids = collections.defaultdict(set)
    caps = collections.Counter()
    for a in annos:
        ids[a['split']].add(a['id'])
        caps[a['split']] += len(a['captions'])
    print(f'  {name}: images per split {dict(sp)}')
    print(f'  {name}: identities per split { {k: len(v) for k, v in ids.items()} }')
    print(f'  {name}: captions per split {dict(caps)}')


# ---------------------------------------------------------------- RSTPReid
print('=== RSTPReid ===')
rdir = os.path.join(HERE, 'RSTPReid')
os.makedirs(rdir, exist_ok=True)
for item in ['imgs', 'data_captions.json']:
    src, dst = os.path.join(HERE, item), os.path.join(rdir, item)
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.move(src, dst)
        print('  moved', item, '-> RSTPReid\\')
r = json.load(open(os.path.join(rdir, 'data_captions.json'), encoding='utf-8'))
print('  keys:', list(r[0].keys()))
stats('RSTPReid', r)
miss = [a['img_path'] for a in r if not os.path.exists(os.path.join(rdir, 'imgs', a['img_path']))]
print('  images missing on disk:', len(miss), miss[:3])

# ---------------------------------------------------------------- CUHK-PEDES
print('\n=== CUHK-PEDES ===')
raw = json.load(open(os.path.join(HERE, 'reid_raw.json'), encoding='utf-8'))
print('  keys:', list(raw[0].keys()))
stats('CUHK-PEDES (official)', raw)

# index every image file in the shared folder by (folder, name) and by name only
by_rel, by_name = {}, collections.defaultdict(list)
for dp, _, files in os.walk(SHARED_CUHK_IMGS):
    for f in files:
        full = os.path.join(dp, f)
        rel = os.path.relpath(full, SHARED_CUHK_IMGS).replace('\\', '/')
        by_rel[rel] = full
        by_name[f].append(full)
print('  image files found in shared folder:', len(by_rel))

fixed, missing, ambiguous = [], [], 0
for a in raw:
    fp = a['file_path'].replace('\\', '/')
    if fp in by_rel:
        full = by_rel[fp]
    else:                                   # e.g. cam_a/001_45.bmp stored flat as 001_45.bmp
        cands = by_name.get(os.path.basename(fp), [])
        if len(cands) == 1:
            full = cands[0]
        elif len(cands) > 1:
            ambiguous += 1
            full = None
        else:
            full = None
    if full is None:
        missing.append(fp)
        continue
    b = dict(a)
    b['file_path'] = full.replace('\\', '/')    # absolute path; IRRA's os.path.join keeps it
    fixed.append(b)

print(f'  matched: {len(fixed)}   missing: {len(missing)}   ambiguous names: {ambiguous}')
print('  missing by first folder:', dict(collections.Counter(m.split("/")[0] for m in missing)))
print('  missing examples:', missing[:5])

cdir = os.path.join(HERE, 'CUHK-PEDES')
os.makedirs(os.path.join(cdir, 'imgs'), exist_ok=True)   # IRRA checks that this folder exists
json.dump(fixed, open(os.path.join(cdir, 'reid_raw.json'), 'w', encoding='utf-8'))
stats('CUHK-PEDES (usable)', fixed)
print('  written:', os.path.join(cdir, 'reid_raw.json'))
