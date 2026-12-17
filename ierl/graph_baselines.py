"""k-reciprocal encoding (Zhong et al., CVPR 2017, reference algorithm) and graph-convolution re-ranking (GCR,
Zhang et al., ICASSP 2022, global graph), both on a graph of each description and its top-100 candidates.

Edges: description-image = base-model score; image-image = identity-encoder similarity. Images outside the top-100
keep the base model's order below the shortlist. Imported by ierl/evaluate.py; ierl/graph_eval.py runs the same code
as a stand-alone experiment.
"""
import itertools

import torch

TOPK = 100
KR_GRID = list(itertools.product((10, 20), (3, 6), (0.3, 0.5, 0.7)))          # k1, k2, lambda
GCR_GRID = list(itertools.product((5, 10, 20), (0.02, 0.05, 0.1), (1, 2)))   # k, beta, layers


def graphs(sim, valid, S, K=TOPK):
    """per description: top-K present photos and the (K+1)x(K+1) similarity matrix, node 0 = the description."""
    s = sim.masked_fill(~valid, -1e9)
    K = min(K, int(valid.sum(1).min().item()))
    top = s.topk(K, 1).indices                                          # [B,K]
    st = torch.gather(sim, 1, top)
    if st.abs().max() > 1.01:                                           # base model scores not cosines (APTM): rescale to [-1,1]
        st = st / st.abs().amax(1, keepdim=True).clamp(min=1e-6)
    B = sim.shape[0]
    M = torch.empty(B, K + 1, K + 1, device=sim.device)
    M[:, 0, 0] = 1.0
    M[:, 0, 1:] = st
    M[:, 1:, 0] = st
    M[:, 1:, 1:] = S[top.unsqueeze(2), top.unsqueeze(1)]
    return top, M


def kreciprocal(M, k1, k2, lam):
    """reference k-reciprocal re-ranking (Zhong et al. 2017) for a batch of graphs; returns distances node 0 -> others."""
    B, N, _ = M.shape
    d = (2 - 2 * M).clamp(min=0)                                        # squared distance of unit vectors
    d = d / d.amax(2, keepdim=True).clamp(min=1e-12)                    # normalised as in the reference code
    rank = d.argsort(2)
    bi = torch.arange(B, device=M.device)[:, None, None]
    ii = torch.arange(N, device=M.device)[None, :, None, None]

    def recip(k):
        fwd = rank[:, :, :k + 1]
        back = rank[bi, fwd, :k + 1]                                    # [B,N,k+1,k+1]
        ok = (back == ii).any(-1)
        R = torch.zeros(B, N, N, dtype=torch.bool, device=M.device)
        R.scatter_(2, fwd, ok)
        return R

    R = recip(k1)
    H = recip(int(round(k1 / 2.0)))
    Rf, Hf = R.float(), H.float()
    inter = Rf @ Hf.transpose(1, 2)                                     # |R(i) & H(c)|
    cond = R & (inter > (2.0 / 3.0) * Hf.sum(2)[:, None, :])
    E = R | ((cond.float() @ Hf) > 0)                                   # 1/2-expansion
    V = E.float() * torch.exp(-d)
    V = V / V.sum(2, keepdim=True).clamp(min=1e-12)
    if k2 != 1:
        V = V[bi, rank[:, :, :k2]].mean(2)                              # local query expansion
    tm = torch.minimum(V[:, :1, :], V).sum(2)                           # [B,N]
    jac = 1 - tm / (2 - tm)
    return (jac * (1 - lam) + d[:, 0, :] * lam)[:, 1:]


def gcr(M, k, beta, layers):
    """graph-convolution re-ranking (Zhang et al. 2022), global graph, in similarity form."""
    X = M
    for _ in range(layers):
        top = X.topk(min(k + 1, X.shape[2]), dim=2)
        W = torch.zeros_like(X).scatter_(2, top.indices, torch.softmax(top.values / beta, dim=2))
        X = W @ X @ W.transpose(1, 2)
        dg = X.diagonal(dim1=1, dim2=2).clamp(min=1e-12).sqrt()
        X = X / dg[:, :, None] / dg[:, None, :]
    return X[:, 0, 1:]


def rerank(method, st, sim, valid, S):
    """full score matrix: the re-ranked shortlist on top, all other photos below in the base model's order."""
    top, M = graphs(sim, valid, S)
    sc = -kreciprocal(M, *st) if method == 'k-reciprocal' else gcr(M, *st)
    G = sim.shape[1]
    order = sim.masked_fill(~valid, -1e9).argsort(1, descending=True)
    pos = torch.empty_like(order)
    pos.scatter_(1, order, torch.arange(G, device=sim.device).expand_as(order))
    out = -pos.float() / G                                              # in (-1, 0]: base model order
    out.scatter_(1, top, 10.0 + sc)                                     # shortlist above everything else
    return out


def chunked(method, st, sim, valid, S, chunk=100):
    out = torch.empty_like(sim)
    for b in range(0, sim.shape[0], chunk):
        out[b:b + chunk] = rerank(method, st, sim[b:b + chunk], valid[b:b + chunk], S)
    return out


def choose(method, va, Sv, protocols, scores_of, metrics, sel):
    """settings on VAL, same rule as all baselines (Rank-1 + 0.5 mAP)."""
    vm, _, vp = protocols(va)
    v, sim = vp['standard'], scores_of(va)
    best = None
    for st in (KR_GRID if method == 'k-reciprocal' else GCR_GRID):
        r = metrics(chunked(method, st, sim, v, Sv), vm, v)
        if best is None or sel(r) > best[0]:
            best = (sel(r), st)
    return best[1]
