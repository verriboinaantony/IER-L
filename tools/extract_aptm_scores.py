"""Score the RSTPReid test (or validation) split with the released APTM model and save the scores for ierl.

Same evaluation as APTM's own reTools.evaluation on one GPU: stage 1 (ITC) cosine similarity for every pair; stage 2
(ITM) each description's top-128 images re-scored by the cross-encoder; final = ITM + 0.002 * ITC. Saves
sim_aptm_itc.pt, sim_aptm_final.pt and aptm_meta.pt (person ids, source index, cameras) in --out_dir, and prints the
official / source-removed / random-removed results.

Needs the official APTM code (IERL_APTM_CODE) and the packages of requirements_aptm.txt; tools/rasa_compat.py
lets that code run with a newer transformers.
Run from inside the APTM code folder:
  python <IER-L>/tools/extract_aptm_scores.py --checkpoint <APTM RSTPReid checkpoint> --test_json <APTM rstp_test.json>
         --image_root $IERL_ROOT/data/RSTPReid --out_dir $IERL_ROOT/aptm_models/ft_rstp
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
from ierl.paths import APTM_CODE  # noqa: E402
_sys.path.insert(0, APTM_CODE)  # third-party base-model code (see README)
import argparse
import json
import os
import os.path as op
import re

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import rasa_compat  # noqa: F401  (must come before importing APTM's models)
from models.model_retrieval import APTM_Retrieval
from transformers import BertTokenizer as HFBertTokenizer


class CLSOnlyTokenizer(HFBertTokenizer):
    """APTM/X-VLM tokenizer = BERT tokenizer with [CLS] in front but NO [SEP] after a single sentence."""

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [self.cls_token_id] + token_ids_0
        return [self.cls_token_id] + token_ids_0 + [self.sep_token_id] + token_ids_1 + [self.sep_token_id]

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if already_has_special_tokens:
            return [1 if x in [self.sep_token_id, self.cls_token_id] else 0 for x in token_ids_0]
        if token_ids_1 is None:
            return [1] + [0] * len(token_ids_0)
        return [1] + [0] * len(token_ids_0) + [1] + [0] * len(token_ids_1) + [1]


def pre_caption(caption, max_words):          # APTM's pre_caption with icfg_rstp=True, no augmentation
    caption = ' '.join(re.sub(r'[^0-9a-z]+', ' ', caption.lower()).split())
    words = caption.split()
    return ' '.join(words[:max_words])


def find_image(root, name):
    for p in [op.join(root, name), op.join(root, 'imgs', name), op.join(root, 'imgs', op.basename(name)),
              op.join(root, op.basename(name))]:
        if op.exists(p):
            return p
    raise FileNotFoundError(f'image {name} not found under {root}')


def evaluate(sim, match, valid):
    aps, r1s = [], []
    for i in range(sim.shape[0]):
        s, m = sim[i][valid[i]], match[i][valid[i]]
        if m.sum() == 0:
            continue
        mm = m[torch.argsort(s, descending=True)].float()
        prec = mm.cumsum(0) / torch.arange(1, len(mm) + 1, device=mm.device)
        aps.append(((prec * mm).sum() / mm.sum()).item())
        r1s.append(mm[0].item())
    return 100 * sum(r1s) / len(r1s), 100 * sum(aps) / len(aps), len(r1s)


def protocols(name, sim, qp, gp, src, cams):
    Q, G = sim.shape
    dev = sim.device
    match = qp.view(-1, 1) == gp.view(1, -1)
    is_src = torch.zeros(Q, G, dtype=torch.bool, device=dev)
    is_src[torch.arange(Q), src] = True
    others = match & ~is_src
    allv = torch.ones(Q, G, dtype=torch.bool, device=dev)
    g = torch.Generator().manual_seed(0)

    # source-photo protocol (descriptions whose person has >=2 other photos, so the control is fair)
    ok = others.sum(1).ge(2)
    rnd = torch.zeros(Q, G, dtype=torch.bool, device=dev)
    for i in range(Q):
        c = torch.nonzero(others[i]).view(-1).cpu()
        if len(c):
            rnd[i, c[torch.randint(len(c), (1,), generator=g)].item()] = True
    A = evaluate(sim[ok], match[ok], allv[ok])
    B = evaluate(sim[ok], match[ok], (~is_src)[ok])
    Cn = evaluate(sim[ok], match[ok], (~rnd)[ok])

    # cross-camera protocol
    same_cam = cams.view(1, -1) == cams[src].view(-1, 1)
    srccam = match & same_cam
    keep = (match & ~same_cam).any(1)
    n_rm = srccam.sum(1)
    rnd2 = torch.zeros(Q, G, dtype=torch.bool, device=dev)
    okD = keep.clone()
    for i in range(Q):
        c = torch.nonzero(others[i]).view(-1).cpu()
        k = int(n_rm[i])
        if k > len(c):
            okD[i] = False; continue
        rnd2[i, c[torch.randperm(len(c), generator=g)[:k]].to(dev)] = True
    A2 = evaluate(sim[okD], match[okD], allv[okD])
    C2 = evaluate(sim[okD], match[okD], (~srccam)[okD])
    D2 = evaluate(sim[okD], match[okD], (~rnd2)[okD])

    s_src = sim[torch.arange(Q), src]
    s_oth = (sim * others).sum(1) / others.sum(1).clamp(min=1)
    h = others.any(1)
    pref = 100 * (s_src > s_oth)[h].float().mean().item()

    F_ = evaluate(sim, match, allv)
    print(f'\n=== APTM {name}')
    print(f'  standard, ALL {F_[2]} descriptions : R1 {F_[0]:.2f}  mAP {F_[1]:.2f}')
    print(f'  own photo scored higher than other photos of the person: {pref:.1f}% of descriptions')
    print(f'  [source-photo protocol, n={A[2]}]')
    print(f'    standard                  : R1 {A[0]:.2f}  mAP {A[1]:.2f}')
    print(f'    source photo removed      : R1 {B[0]:.2f}  mAP {B[1]:.2f}   drop R1 {B[0]-A[0]:+.2f}')
    print(f'    control, random other rm  : R1 {Cn[0]:.2f}  mAP {Cn[1]:.2f}   drop R1 {Cn[0]-A[0]:+.2f}')
    print(f'  [cross-camera protocol, n={A2[2]}]')
    print(f'    standard                  : R1 {A2[0]:.2f}  mAP {A2[1]:.2f}')
    print(f'    source CAMERA removed     : R1 {C2[0]:.2f}  mAP {C2[1]:.2f}   drop R1 {C2[0]-A2[0]:+.2f}')
    print(f'    control, same number rand : R1 {D2[0]:.2f}  mAP {D2[1]:.2f}   drop R1 {D2[0]-A2[0]:+.2f}')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test_json', required=True)
    p.add_argument('--image_root', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--config', default='configs/Retrieval_rstp.yaml')
    p.add_argument('--bert', default='bert-base-uncased', help='local folder or HF name of bert-base-uncased')
    p.add_argument('--k_test', type=int, default=128)
    p.add_argument('--tag', default='', help="file-name suffix, e.g. _val when --test_json is rstp_val.json")
    a = p.parse_args()
    dev = torch.device('cuda')

    config = yaml.safe_load(open(a.config, 'r'))
    config['text_encoder'] = a.bert
    model = APTM_Retrieval(config=config)
    sd = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    sd = sd['model'] if 'model' in sd else sd
    msg = model.load_state_dict(sd, strict=False)
    print('missing keys:', msg.missing_keys[:10], '... total', len(msg.missing_keys))
    print('unexpected keys:', msg.unexpected_keys[:10], '... total', len(msg.unexpected_keys))
    model = model.to(dev).eval()
    tok = CLSOnlyTokenizer.from_pretrained(a.bert)

    ann = json.load(open(a.test_json, 'r'))
    texts, qp, gp, src, cams, names = [], [], [], [], [], []
    for img_idx, x in enumerate(ann):
        gp.append(int(x['image_id']))
        names.append(x['image'])
        mc = re.search(r'_c(\d+)', op.basename(x['image']))
        cams.append(int(mc.group(1)) if mc else -1)
        for c in x['caption']:
            texts.append(pre_caption(c, config['max_words']))
            qp.append(int(x['image_id']))
            src.append(img_idx)
    print(f'descriptions: {len(texts)}   images: {len(names)}   persons: {len(set(gp))}')

    # ---- text
    t_emb, t_att, t_feat = [], [], []
    for i in range(0, len(texts), 256):
        ti = tok(texts[i:i + 256], padding='max_length', truncation=True, max_length=config['max_tokens'],
                 return_tensors='pt').to(dev)
        e = model.get_text_embeds(ti.input_ids, ti.attention_mask)
        t_emb.append(e); t_att.append(ti.attention_mask)
        t_feat.append(F.normalize(model.text_proj(e[:, 0, :]), dim=-1))
    t_emb, t_att, t_feat = torch.cat(t_emb), torch.cat(t_att), torch.cat(t_feat)

    # ---- images (APTM rstp normalisation)
    tf = transforms.Compose([
        transforms.Resize((config['h'], config['w']), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.27722597, 0.26065794, 0.3036557), (0.2609547, 0.2508087, 0.25293276))])
    i_emb, i_feat = [], []
    for i in range(0, len(names), 50):
        batch = torch.stack([tf(Image.open(find_image(a.image_root, n)).convert('RGB'))
                             for n in names[i:i + 50]]).to(dev)
        e, _ = model.get_vision_embeds(batch)
        i_emb.append(e)
        i_feat.append(F.normalize(model.vision_proj(e[:, 0, :]), dim=-1))
    i_emb, i_feat = torch.cat(i_emb), torch.cat(i_feat)

    qp, gp = torch.tensor(qp, device=dev), torch.tensor(gp, device=dev)
    src, cams = torch.tensor(src, device=dev), torch.tensor(cams, device=dev)

    # ---- stage 1 and stage 2, exactly as APTM reTools.evaluation
    sims = t_feat @ i_feat.t()
    itc = sims.clone()
    score = torch.full_like(sims, 1000.0)
    sim_k = sims.clone()
    k = a.k_test
    for i in range(sims.shape[0]):
        topv, topi = sims[i].topk(k=k)
        out = model.get_cross_embeds(i_emb[topi], torch.ones(i_emb[topi].shape[:-1], dtype=torch.long, device=dev),
                                     text_embeds=t_emb[i].repeat(k, 1, 1), text_atts=t_att[i].repeat(k, 1))[:, 0, :]
        score[i, topi] = model.itm_head(out)[:, 1]
        sim_k[i, topi] = topv
        if (i + 1) % 500 == 0:
            print(f'  re-ranked {i + 1}/{sims.shape[0]}')
    mn = score.min(1, keepdim=True).values.expand_as(score)
    score[score == 1000.0] = mn[score == 1000.0]
    sim_k = (sim_k - sim_k.min()) / (sim_k.max() - sim_k.min())
    score = (score - score.min()) / (score.max() - score.min())
    final = score + 0.002 * sim_k

    os.makedirs(a.out_dir, exist_ok=True)
    torch.save(itc.cpu(), op.join(a.out_dir, f'sim_aptm_itc{a.tag}.pt'))
    torch.save(final.cpu(), op.join(a.out_dir, f'sim_aptm_final{a.tag}.pt'))
    torch.save({'q_pids': qp.cpu(), 'g_pids': gp.cpu(), 'src': src.cpu(), 'cams': cams.cpu(),
                'images': names, 'texts': texts}, op.join(a.out_dir, f'aptm_meta{a.tag}.pt'))

    if (cams < 0).any():
        print('WARNING: camera id missing in some file names; cross-camera numbers are not valid')
    protocols('stage 1 (ITC only)', itc, qp, gp, src, cams)
    protocols('FINAL (ITC + ITM re-rank)  <- compare with paper: R1 67.50', final, qp, gp, src, cams)


if __name__ == '__main__':
    main()
