import torch, torch.nn as nn, torch.nn.functional as F
import timm
from transformers import AutoModel

BANGLA = "csebuetnlp/banglabert_small"
XLMR   = "FacebookAI/xlm-roberta-base"

class TextOnly(nn.Module):
    def __init__(self, name=BANGLA):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)
    def forward(self, b):
        h = self.enc(input_ids=b["input_ids"],
                     attention_mask=b["attention_mask"]).last_hidden_state[:, 0]
        return self.head(h)

class ImageOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
        self.head = nn.Linear(self.enc.num_features, 2)
    def forward(self, b):
        return self.head(self.enc(b["pixel_values"]))

class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = AutoModel.from_pretrained(BANGLA)
        self.img  = timm.create_model("resnet50", pretrained=True, num_classes=0)
        d = self.text.config.hidden_size + self.img.num_features
        self.head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(256, 2))
    def forward(self, b):
        t = self.text(input_ids=b["input_ids"],
                      attention_mask=b["attention_mask"]).last_hidden_state[:, 0]
        v = self.img(b["pixel_values"])
        return self.head(torch.cat([t, v], dim=-1))

class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = AutoModel.from_pretrained(BANGLA)
        self.img  = timm.create_model("vit_base_patch16_224",
                                      pretrained=True, num_classes=0)
        d = self.text.config.hidden_size
        vit_dim = self.img.num_features
        self.proj = nn.Linear(vit_dim, d) if vit_dim != d else nn.Identity()
        self.attn = nn.MultiheadAttention(d, num_heads=8, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2*d, 256), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(256, 2))
    def forward(self, b, return_feats=False):
        t = self.text(input_ids=b["input_ids"],
                      attention_mask=b["attention_mask"]).last_hidden_state
        v = self.proj(self.img.forward_features(b["pixel_values"]))
        ta, _ = self.attn(t, v, v)
        tc, vc = ta[:, 0], v[:, 0]
        if return_feats:
            return tc, vc
        return self.head(torch.cat([tc, vc], dim=-1))

class Proposed(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = CrossAttention()
        self.gate = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
        self.head = self.base.head
    def forward(self, b, use_gate=True):
        tc, vc = self.base(b, return_feats=True)
        if use_gate:
            sim = F.cosine_similarity(tc, vc, dim=-1, eps=1e-8).unsqueeze(-1)
            g = torch.sigmoid(self.gate(sim))
        else:
            g = torch.ones(tc.size(0), 1, device=tc.device)
        fused = torch.cat([tc * (1 - g), vc * g], dim=-1)
        return self.head(fused)

def build(name):
    if name == "banglabert":       return TextOnly(BANGLA), "text"
    if name == "xlmr":             return TextOnly(XLMR), "text"
    if name == "efficientnet":     return ImageOnly(), "image"
    if name == "feature_fusion":   return FeatureFusion(), "text+image"
    if name == "cross_attention":  return CrossAttention(), "text+image"
    if name == "proposed":         return Proposed(), "text+image"
    raise ValueError(f"Unknown model: {name}")
