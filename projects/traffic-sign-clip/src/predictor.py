"""
One object that answers: "which sign is in this photo, and how sure are you?"
Used by evaluate.py and the demo app, for all three methods.

  Predictor("zeroshot")  - plain CLIP + captions
  Predictor("probe")     - plain CLIP image vectors + logistic regression
  Predictor("finetune")  - CLIP + trained LoRA weights + captions
"""
import os
import pickle
import sys

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from data import eval_transform  # noqa: E402
from model import DEVICE, apply_lora, class_text_embeddings, load_clip  # noqa: E402


class Predictor:
    def __init__(self, method="finetune", model_name=None, pretrained="default"):
        self.method = method
        self.signs = config.load_signs()
        self.tf = eval_transform()
        model_name = model_name or config.MODEL_NAME
        pretrained = config.PRETRAINED if pretrained == "default" else pretrained

        if method == "probe":
            with open(os.path.join(config.OUT, "probe", "probe.pkl"), "rb") as f:
                pk = pickle.load(f)
            self.clf = pk["clf"]
            model_name, pretrained = pk["model"], pk["pretrained"]
        elif method == "finetune":
            ck = torch.load(os.path.join(config.OUT, "finetune", "lora.pt"), map_location="cpu")
            model_name, pretrained = ck["model"], ck["pretrained"]

        self.model, _, _, self.tok = load_clip(model_name, pretrained)
        self.model_name = model_name

        if method == "finetune":
            apply_lora(self.model.visual, ck["rank"], ck["alpha"])
            if not ck.get("image_only"):
                apply_lora(self.model.transformer, ck["rank"], ck["alpha"])
            missing = self.model.load_state_dict(ck["lora"], strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
            self.model.to(DEVICE).eval()
        if method in ("zeroshot", "finetune"):
            self.text = class_text_embeddings(self.model, self.tok, self.signs)
            self.scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def probs(self, images):
        """images: list of PIL images -> tensor [N, num_classes] of probabilities."""
        x = torch.stack([self.tf(im.convert("RGB")) for im in images]).to(DEVICE)
        f = F.normalize(self.model.encode_image(x).float(), dim=-1)
        if self.method == "probe":
            p = self.clf.predict_proba(f.cpu().numpy())
            full = torch.zeros(len(images), len(self.signs))
            full[:, torch.as_tensor(self.clf.classes_)] = torch.tensor(p, dtype=torch.float32)
            return full                    # (classes missing from training get probability 0)
        return (self.scale * f @ self.text.T).softmax(dim=-1).cpu()

    def predict(self, image, k=3):
        """-> list of (sign_row, probability), best first."""
        p = self.probs([image])[0]
        top = p.topk(k)
        return [(self.signs[i], v) for v, i in zip(top.values.tolist(), top.indices.tolist())]

    def predict_path(self, path, k=3):
        return self.predict(Image.open(path), k)
