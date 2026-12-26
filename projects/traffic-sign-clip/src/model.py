"""
Shared model code: load CLIP, build captions, class text embeddings, LoRA.

KEY IDEA (plain words):
  CLIP has two encoders that map into the SAME space:
    image encoder:  photo  -> vector (512 numbers)
    text  encoder:  "a red circle sign with a crossed U-turn arrow" -> vector
  If photo and text mean the same thing, their vectors point the same way
  (high cosine similarity). To classify a sign: compare the photo vector with
  one text vector per class, pick the closest. No extra classifier needed.

LoRA (Low-Rank Adaptation):
  Instead of changing a big weight matrix W (768x3072 = 2.3M numbers),
  we learn a small "patch":  W' = W + B @ A   with A: r x in, B: out x r, r = 8
  -> ~1% of the numbers are trained, the original W stays frozen.
  Analogy: sticky notes on a textbook instead of rewriting the book.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LORA_ALPHA, LORA_RANK, MODEL_NAME, PRETRAINED  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ loading
def load_clip(model_name=MODEL_NAME, pretrained=PRETRAINED, device=DEVICE):
    """Returns (model, train_transform, eval_transform, tokenizer)."""
    import open_clip
    model, train_tf, eval_tf = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    return model.to(device).eval(), train_tf, eval_tf, tokenizer


# ------------------------------------------------------------------ captions
TEMPLATES = [
    "a photo of a {name} traffic sign.",
    "a {name} road sign in Cambodia.",
    "a {visual}.",
    "a traffic sign: {visual}.",
    "a {category} sign meaning: {meaning}.",
    "a blurry photo of a {name} sign.",
]


NONE_CAPTIONS = [                 # class "not_a_sign": things the detector wrongly boxes
    "a photo of a shop logo, not a traffic sign.",
    "a round logo on a building.",
    "a street lamp.",
    "a banner or billboard on a building.",
    "a window of a building.",
    "a tree with green leaves.",
    "a wall of a building.",
    "the sky with electric wires.",
    "a car or a motorbike on the street.",
    "a photo with no traffic sign in it.",
]


def captions_for(row):
    """Several captions per sign. More wordings = a more stable text vector."""
    if row["category"] == "none":
        return NONE_CAPTIONS + ["មិនមែនជាផ្លាកសញ្ញាចរាចរណ៍"]
    fields = dict(name=row["name_en"].lower(), visual=row["visual"].split(" (TODO")[0],
                  category=row["category"], meaning=row.get("meaning_draft", "").lower().rstrip("."))
    caps = [t.format(**fields) for t in TEMPLATES]
    # Khmer caption: CLIP was trained mostly on English, so this helps only a little,
    # but it costs nothing and the fine-tuned text encoder can learn from it.
    if row.get("name_km"):
        caps.append(f"ផ្លាកសញ្ញាចរាចរណ៍ {row['name_km']}")
    return caps


@torch.no_grad()
def class_text_embeddings(model, tokenizer, signs, device=DEVICE):
    """One normalised vector per class = average of its caption vectors ("prompt ensembling")."""
    model.eval()
    out = []
    for row in signs:
        tok = tokenizer(captions_for(row)).to(device)
        e = F.normalize(model.encode_text(tok).float(), dim=-1).mean(0)
        out.append(F.normalize(e, dim=-1))
    return torch.stack(out)  # [num_classes, dim]


def text_embeddings_with_grad(model, tokenizer, signs, device=DEVICE, sample_one=True):
    """Same as above but keeps gradients (used while fine-tuning the text side).
    sample_one=True picks ONE random caption per class each step (cheaper + more variety)."""
    caps = []
    for row in signs:
        c = captions_for(row)
        caps.append(c[torch.randint(len(c), (1,)).item()] if sample_one else c[0])
    tok = tokenizer(caps).to(device)
    return F.normalize(model.encode_text(tok).float(), dim=-1)


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """y = W x + b  +  (alpha/r) * B(A(dropout(x)))      W, b frozen; A, B trained."""

    def __init__(self, base: nn.Linear, r=LORA_RANK, alpha=LORA_ALPHA, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # zero -> starts as "no change"
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    # some code reads .weight / .bias directly - expose the base ones
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


def apply_lora(module: nn.Module, r=LORA_RANK, alpha=LORA_ALPHA):
    """Wrap the Linear layers inside transformer blocks with LoRA.
    Targets: MLP (c_fc, c_proj) always; attention out_proj only when the attention
    layer calls it as a module (torch's nn.MultiheadAttention bypasses it)."""
    targets = []
    for name, child in module.named_modules():
        for attr in ("c_fc", "c_proj", "out_proj"):
            sub = getattr(child, attr, None)
            if not isinstance(sub, nn.Linear):
                continue
            if attr == "out_proj" and isinstance(child, nn.MultiheadAttention):
                continue
            targets.append((child, attr))
    for parent, attr in targets:
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r, alpha))
    return len(targets)


def lora_state_dict(model):
    """Only the small LoRA tensors (+ anything else left trainable) - a few MB, easy to share."""
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def count_trainable(model):
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = sum(p.numel() for p in model.parameters())
    return t, a
