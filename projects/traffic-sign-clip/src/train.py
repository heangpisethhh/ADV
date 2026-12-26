"""
Step 6 - Train. Two methods (zero-shot needs no training - see evaluate.py).

  --method probe     LINEAR PROBE
      Freeze CLIP. Turn every training image into a vector once, then train a
      small logistic-regression classifier on those vectors.
      Cheap (minutes), but CLIP itself learns nothing new.

  --method finetune  CONTRASTIVE FINE-TUNE WITH LoRA
      Add small LoRA "sticky notes" to BOTH encoders and train them so that
      each photo's vector moves toward ITS sign's caption vector and away from
      the other 44 signs' captions.

      Loss for one photo i with true class y (InfoNCE / CLIP loss):
          L_i = -log( exp(sim(img_i, text_y)/t) / sum_c exp(sim(img_i, text_c)/t) )
      sim = cosine similarity, t = temperature (CLIP learned it; ~0.01).
      Same maths as softmax cross-entropy - the "classifier weights" are the
      caption vectors, so the model stays a CLIP model (can still read new captions).

Run (Colab GPU):
  python src/train.py --method probe
  python src/train.py --method finetune --epochs 8
Smoke test on CPU (random weights, few steps):
  python src/train.py --method finetune --pretrained none --model ViT-B-32 --max-steps 3
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from data import SignDataset, eval_transform, read_split, train_transform  # noqa: E402
from model import (DEVICE, apply_lora, class_text_embeddings, count_trainable,  # noqa: E402
                   load_clip, lora_state_dict, text_embeddings_with_grad)


@torch.no_grad()
def extract_features(model, loader):
    feats, labels = [], []
    for x, y in loader:
        f = model.encode_image(x.to(DEVICE)).float()
        feats.append(F.normalize(f, dim=-1).cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def accuracy(model, tokenizer, signs, loader):
    text = class_text_embeddings(model, tokenizer, signs)
    correct = total = 0
    for x, y in loader:
        f = F.normalize(model.encode_image(x.to(DEVICE)).float(), dim=-1)
        correct += ((f @ text.T).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def loaders(slug_to_idx, batch, workers, limit=None):
    tr = read_split("train")
    va = read_split("val")
    if not va:
        sys.exit("No validation images - generate more data (synth.py --per-class 300) and rerun splits.py")
    if limit:
        tr, va = tr[:limit], va[:max(8, limit // 4)]
    dl_tr = DataLoader(SignDataset(tr, slug_to_idx, train_transform()), batch_size=batch, shuffle=True,
                       num_workers=workers, drop_last=len(tr) > batch, pin_memory=DEVICE == "cuda")
    dl_va = DataLoader(SignDataset(va, slug_to_idx, eval_transform()), batch_size=batch,
                       num_workers=workers)
    return dl_tr, dl_va, len(tr), len(va)


def run_probe(args, signs, slug_to_idx):
    from sklearn.linear_model import LogisticRegression
    model, _, _, _ = load_clip(args.model, args.pretrained)
    out_dir = os.path.join(config.OUT, "probe")
    os.makedirs(out_dir, exist_ok=True)
    tr_rows, va_rows = read_split("train"), read_split("val")
    if not va_rows:
        sys.exit("No validation images - generate more data (synth.py --per-class 300) and rerun splits.py")
    if args.limit:
        tr_rows, va_rows = tr_rows[:args.limit], va_rows[:max(8, args.limit // 4)]
    # features WITHOUT augmentation: the probe learns on clean "fingerprints"
    mk = lambda rows: DataLoader(SignDataset(rows, slug_to_idx, eval_transform()),  # noqa: E731
                                 batch_size=args.batch_size, num_workers=args.workers)
    t0 = time.time()
    Xtr, ytr = extract_features(model, mk(tr_rows))
    Xva, yva = extract_features(model, mk(va_rows))
    print(f"features: train {Xtr.shape}, val {Xva.shape} ({time.time() - t0:.0f}s)")
    best = None
    for C in (0.5, 2.0, 8.0):                       # small search over regularisation strength
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(Xtr, ytr)
        acc = (clf.predict(Xva) == yva).mean()
        print(f"  C={C:<4} val acc {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    with open(os.path.join(out_dir, "probe.pkl"), "wb") as f:
        pickle.dump({"clf": best[2], "model": args.model, "pretrained": args.pretrained,
                     "classes": [s["slug"] for s in signs]}, f)
    json.dump({"val_acc": float(best[0]), "C": best[1]}, open(os.path.join(out_dir, "train_log.json"), "w"), indent=2)
    print(f"best probe: C={best[1]} val acc {best[0]:.3f} -> {out_dir}/probe.pkl")


def run_finetune(args, signs, slug_to_idx):
    torch.manual_seed(config.SEED)
    model, _, _, tok = load_clip(args.model, args.pretrained)
    for p in model.parameters():
        p.requires_grad = False
    n_vis = apply_lora(model.visual, args.rank, args.alpha)
    n_txt = apply_lora(model.transformer, args.rank, args.alpha) if not args.image_only else 0
    model.to(DEVICE)
    t, a = count_trainable(model)
    print(f"LoRA layers: image {n_vis}, text {n_txt} | trainable {t / 1e6:.2f}M of {a / 1e6:.1f}M ({100 * t / a:.2f}%)")

    dl_tr, dl_va, ntr, nva = loaders(slug_to_idx, args.batch_size, args.workers, args.limit)
    print(f"train {ntr} images, val {nva} images, device {DEVICE}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_total = args.max_steps or args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps_total, 1),
                                                pct_start=0.1)
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scale = model.logit_scale.exp().detach()          # keep CLIP's temperature fixed

    out_dir = os.path.join(config.OUT, "finetune")
    os.makedirs(out_dir, exist_ok=True)
    log, best, step = [], -1.0, 0
    acc0 = accuracy(model, tok, signs, dl_va)
    print(f"epoch 0 (= zero-shot) val acc {acc0:.3f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                img = F.normalize(model.encode_image(x).float(), dim=-1)            # [B, d]
                txt = text_embeddings_with_grad(model, tok, signs)                  # [45, d]
                logits = scale * img @ txt.T                                        # [B, 45]
                loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        acc = accuracy(model, tok, signs, dl_va)
        entry = {"epoch": epoch, "loss": run_loss / max(1, len(dl_tr)), "val_acc": acc, "sec": round(time.time() - t0)}
        log.append(entry)
        print(f"epoch {epoch} loss {entry['loss']:.3f} val acc {acc:.3f} ({entry['sec']}s)")
        if acc > best:
            best = acc
            torch.save({"lora": lora_state_dict(model), "model": args.model, "pretrained": args.pretrained,
                        "rank": args.rank, "alpha": args.alpha, "image_only": args.image_only,
                        "classes": [s["slug"] for s in signs]}, os.path.join(out_dir, "lora.pt"))
        if args.max_steps and step >= args.max_steps:
            break
    json.dump({"zero_shot_val_acc": acc0, "epochs": log, "best_val_acc": best},
              open(os.path.join(out_dir, "train_log.json"), "w"), indent=2)
    print(f"best val acc {best:.3f} -> {out_dir}/lora.pt (only the LoRA weights, a few MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["probe", "finetune"], required=True)
    ap.add_argument("--model", default=config.MODEL_NAME)
    ap.add_argument("--pretrained", default=config.PRETRAINED, help="'none' = random weights (smoke test only)")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--rank", type=int, default=config.LORA_RANK)
    ap.add_argument("--alpha", type=int, default=config.LORA_ALPHA)
    ap.add_argument("--image-only", action="store_true", help="LoRA on the image encoder only")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="use only N train images (debug)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps (debug)")
    args = ap.parse_args()
    if args.pretrained == "none":
        args.pretrained = None
    signs = config.load_signs()
    slug_to_idx = {s["slug"]: s["class_id"] for s in signs}
    np.random.seed(config.SEED)
    (run_probe if args.method == "probe" else run_finetune)(args, signs, slug_to_idx)


if __name__ == "__main__":
    main()
