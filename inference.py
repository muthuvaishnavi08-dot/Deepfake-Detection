
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
import io

@dataclass
class WebConfig:
    EFF_NAME: str = "efficientnet_b0"
    VIT_NAME: str = "vit_small_patch16_224"
    IMG_SIZE: int = 224
    EMB_DIM: int = 256
    DROPOUT: float = 0.3
    GAT_HEADS: int = 4
    GAT_LAYERS: int = 2
    FREQ_MODE: str = "fft"
    CF_VIEW_STRENGTH: float = 0.15
    CF_PHOTOMETRIC_JITTER: bool = True

CFG = WebConfig()


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
def grad_reverse(x, lam=1.0): return GradReverse.apply(x, lam)

class IdentityInvariantModule(nn.Module):
    def __init__(self, d, n_identities, n_gen_classes, hidden=256, drop=0.3):
        super().__init__()
        mlp = lambda o: nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, o))
        self.manip_head = mlp(n_gen_classes)                              # manipulation classification head
        self.id_head = mlp(n_identities) if n_identities > 0 else None    # identity head (behind GRL)
        self.n_identities = n_identities
    def forward(self, z, lam=1.0):
        return dict(gen_logits=self.manip_head(z),
                    id_logits=self.id_head(grad_reverse(z, lam)) if self.id_head is not None else None)

class EfficientNetBranch(nn.Module):
    def __init__(self, name, pretrained, d, drop=0.2):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        c = self.backbone.num_features
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(c, d), nn.LayerNorm(d), nn.GELU())
        self.out_channels = c
    def forward(self, x):
        fmap = self.backbone.forward_features(x)                  # (B,C,h,w)
        return self.proj(fmap.mean((2, 3))), fmap

class ViTBranch(nn.Module):
    def __init__(self, name, pretrained, d, img_size, drop=0.2):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(self.backbone.num_features, d), nn.LayerNorm(d), nn.GELU())
    def forward(self, x): return self.proj(self.backbone(x))      # pooled CLS embedding

class DenseGATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al.) with a dense boolean adjacency mask."""
    def __init__(self, din, dout, heads=4, drop=0.1, concat=True):
        super().__init__()
        self.h, self.do, self.concat = heads, dout, concat
        self.W = nn.Linear(din, heads * dout, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, 1, heads, dout)); self.a_dst = nn.Parameter(torch.empty(1, 1, heads, dout))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(drop)
    def forward(self, x, adj):                                   # x (B,N,din), adj (N,N) bool
        B, N, _ = x.shape
        h = self.W(x).view(B, N, self.h, self.do)
        e = F.leaky_relu((h * self.a_src).sum(-1).unsqueeze(2) + (h * self.a_dst).sum(-1).unsqueeze(1), 0.2)  # (B,N_i,N_j,H)
        e = e.masked_fill(~adj[None, :, :, None], torch.finfo(e.dtype).min)
        a = self.drop(torch.softmax(e, dim=2))
        out = torch.einsum("bijh,bjhd->bihd", a, h)
        return out.reshape(B, N, self.h * self.do) if self.concat else out.mean(2)

def grid_adjacency(h, w, device):
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    p = torch.stack([ys.flatten(), xs.flatten()], 1)
    dist = (p[:, None, :] - p[None, :, :]).abs().max(-1).values   # Chebyshev distance -> 8-neighbourhood incl. self
    return (dist <= 1).to(device)

class GATBranch(nn.Module):
    def __init__(self, in_ch, d, heads=4, layers=2, drop=0.1, max_nodes=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_ch, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, max_nodes, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        per_head = d // heads
        self.layers = nn.ModuleList([DenseGATLayer(d, per_head, heads, drop) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.att_pool = nn.Linear(d, 1); self._adj = {}
    def forward(self, fmap):
        B, C, h, w = fmap.shape
        if (h, w) not in self._adj or self._adj[(h, w)].device != fmap.device: self._adj[(h, w)] = grid_adjacency(h, w, fmap.device)
        x = self.inp(fmap.flatten(2).transpose(1, 2)) + self.pos[:, :h * w]
        for gat, ln in zip(self.layers, self.norms): x = ln(x + F.elu(gat(x, self._adj[(h, w)])))
        a = torch.softmax(self.att_pool(x), dim=1)               # attention read-out over nodes
        return (a * x).sum(1)

class AdaptiveFusion(nn.Module):
    """Sample-wise softmax gating over K branch embeddings; returns fused embedding and gate weights."""
    def __init__(self, k, d, drop=0.2):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(k)])
        self.gate = nn.Sequential(nn.Linear(k * d, d), nn.GELU(), nn.Linear(d, k))
        self.out = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
    def forward(self, embs):
        embs = [n(e) for n, e in zip(self.norms, embs)]
        g = torch.softmax(self.gate(torch.cat(embs, 1)), dim=1)  # (B,K)
        return self.out((torch.stack(embs, 1) * g.unsqueeze(-1)).sum(1)), g

def counterfactual_forensic_view(x, strength=None, training=False):
    """Controlled label-preserving view: mild low-pass blend + small train-only photometric jitter.
    Inputs are normalized tensors. The transformation is deliberately conservative.
    """
    strength = CFG.CF_VIEW_STRENGTH if strength is None else strength
    low = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    view = (1.0 - strength) * x + strength * low
    if training and CFG.CF_PHOTOMETRIC_JITTER:
        gain = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(0.97, 1.03)
        bias = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(-0.015, 0.015)
        view = view * gain + bias
    return view


class StabilityAwareFusion(nn.Module):
    """Learned branch gating corrected by cross-view representation stability."""
    def __init__(self, k, d, drop=0.2):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(k)])
        self.gate = nn.Sequential(nn.Linear(k * d, d), nn.GELU(), nn.Linear(d, k))
        self.out = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.stability_scale = nn.Parameter(torch.tensor(2.0))
    def forward(self, original, counterfactual):
        a = [n(e) for n, e in zip(self.norms, original)]
        b = [n(e) for n, e in zip(self.norms, counterfactual)]
        sims = torch.stack([F.cosine_similarity(x, y, dim=1) for x, y in zip(a, b)], dim=1).clamp(-1, 1)
        base_logits = self.gate(torch.cat(a, dim=1))
        # Stability is evidence reliability, not a replacement for learned feature importance.
        reliability = torch.sigmoid(self.stability_scale * (sims - 0.5))
        weights = torch.softmax(base_logits + torch.log(reliability.clamp_min(1e-4)), dim=1)
        fused = self.out((torch.stack(a, dim=1) * weights.unsqueeze(-1)).sum(1))
        return fused, weights, sims


class DeepfakeNet(nn.Module):
    def __init__(self, d=256, pretrained=True, iim=None, freq=None, drop=0.3, stability=False):
        super().__init__()
        self.eff = EfficientNetBranch(CFG.EFF_NAME, pretrained, d)
        self.vit = ViTBranch(CFG.VIT_NAME, pretrained, d, CFG.IMG_SIZE)
        self.gat = GATBranch(self.eff.out_channels, d, CFG.GAT_HEADS, CFG.GAT_LAYERS)
        self.freq, self.iim = freq, iim
        self.stability = bool(stability)
        k = 3 + (freq is not None)
        self.fusion = StabilityAwareFusion(k, d) if self.stability else AdaptiveFusion(k, d)
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 1))
        self.branch_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(k)]) if self.stability else None

    def encode_branches(self, x):
        e_eff, fmap = self.eff(x)
        embs = [e_eff, self.vit(x), self.gat(fmap)]
        if self.freq is not None: embs.append(self.freq(x))
        return embs

    def forward(self, x, grl_lambda: float = 1.0):
        embs = self.encode_branches(x)
        out = {}
        if self.stability:
            x_cf = counterfactual_forensic_view(x, training=self.training)
            cf_embs = self.encode_branches(x_cf)
            z, gates, sims = self.fusion(embs, cf_embs)
            # Optimise stable forensic representations without requiring all branches to be identical.
            out["stability_loss"] = (1.0 - sims).mean()
            branch_logits = torch.stack([head(e).squeeze(1) for head, e in zip(self.branch_heads, embs)], dim=1)
            out["branch_logits"] = branch_logits
            out["agreement_loss"] = torch.sigmoid(branch_logits).var(dim=1, unbiased=False).mean()
            out["branch_stability"] = sims.detach()
        else:
            z, gates = self.fusion(embs)
        out.update(logit=self.cls(z).squeeze(1), embedding=z, gates=gates)
        if self.iim is not None: out.update(self.iim(z, grl_lambda))
        return out

def haar_dwt2(x):
    a, b, c, d = x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat([(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2], 1)   # LL, LH, HL, HH

class FrequencyBranch(nn.Module):
    def __init__(self, d, mode="fft", base=32, drop=0.2):
        super().__init__()
        self.mode = mode; in_ch = 1 if mode == "fft" else 4
        self.bn_in = nn.BatchNorm2d(in_ch)
        blk = lambda i, o, k, s: nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.cnn = nn.Sequential(blk(in_ch, base, 5, 2), blk(base, base * 2, 3, 2), blk(base * 2, base * 4, 3, 2), blk(base * 4, base * 8, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(base * 8, d), nn.LayerNorm(d), nn.GELU())
    @staticmethod
    def spectrum(x):                                              # x: (B,3,H,W) -> (B,1,H,W) log-magnitude spectrum
        g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        g = g - g.mean((-2, -1), keepdim=True)
        Fm = torch.fft.fftshift(torch.fft.fft2(g, norm="ortho"), dim=(-2, -1))
        return torch.log1p(Fm.abs())
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            if self.mode == "fft": f = self.spectrum(x)
            else:
                g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1); w = haar_dwt2(g)
                f = torch.cat([w[:, :1], torch.sign(w[:, 1:]) * torch.log1p(w[:, 1:].abs())], 1)
            f = self.bn_in(f)
        return self.proj(self.cnn(f))


def build_m6_model(architecture: dict, n_gen_classes: int, n_identities: int):
    CFG.EFF_NAME = architecture.get("eff_name", "efficientnet_b0")
    CFG.VIT_NAME = architecture.get("vit_name", "vit_small_patch16_224")
    CFG.IMG_SIZE = int(architecture.get("img_size", 224))
    CFG.EMB_DIM = int(architecture.get("emb_dim", 256))
    CFG.DROPOUT = float(architecture.get("dropout", 0.3))
    CFG.GAT_HEADS = int(architecture.get("gat_heads", 4))
    CFG.GAT_LAYERS = int(architecture.get("gat_layers", 2))
    CFG.FREQ_MODE = architecture.get("freq_mode", "fft")
    iim = IdentityInvariantModule(CFG.EMB_DIM, n_identities, n_gen_classes)
    freq = FrequencyBranch(CFG.EMB_DIM, CFG.FREQ_MODE)
    return DeepfakeNet(CFG.EMB_DIM, pretrained=False, iim=iim, freq=freq,
                       drop=CFG.DROPOUT, stability=bool(architecture.get("stability_module", True)))

def image_to_tensor(image: Image.Image) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((CFG.IMG_SIZE, CFG.IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return ((x - mean) / std).unsqueeze(0)
