"""
Step 7 - The final exam: score every method on the SAME test photos.

Metrics (what each one answers):
  Top-1 accuracy   - is the best guess right?
  Top-5 accuracy   - is the right sign somewhere in the top 5?
                     (for CLIP this is also Recall@5 of image -> caption retrieval)
  Precision/Recall/F1 per class - which signs are weak?
                     P = of the photos we CALLED "no parking", how many really were?
                     R = of the real "no parking" photos, how many did we find?
                     F1 = 2PR/(P+R), one number balancing both
  Macro-F1         - average F1 over classes (every sign counts equally)
  Confusion matrix - WHICH sign gets mistaken for WHICH (look-alike pairs!)
  Robustness       - accuracy on night / blur / far / faded / rain / occluded subsets
  Safety rule      - of the WRONG answers, how many had confidence < 0.5
                     (= the app would show top-3 instead of a wrong card)

Run:  python src/evaluate.py                        (all methods that are trained)
      python src/evaluate.py --methods zeroshot finetune --split test_synth
Output: outputs/eval/metrics.json, results.md, confusion_<method>.png, per_class_<method>.csv
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from data import read_split  # noqa: E402
from predictor import Predictor  # noqa: E402


def load_tags():
    """Robustness tags per image: synthetic/tags.csv, synthetic_test/tags.csv, test_real/tags.csv
    (for your real photos write lines like: no_parking/IMG_12.jpg,night|far)"""
    tags = {}
    for folder in (config.SYNTH_DIR, os.path.join(config.DATA, "synthetic_test"), config.TEST_DIR):
        p = os.path.join(folder, "tags.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                tags[os.path.normpath(os.path.join(folder, r["file"]))] = [t for t in r["tags"].split("|") if t]
    return tags


def evaluate(method, rows, signs, batch=64, **kw):
    pred = Predictor(method, **kw)
    probs = []
    for i in range(0, len(rows), batch):
        probs.append(pred.probs([Image.open(p) for p, _, _ in rows[i:i + batch]]).numpy())
    return np.concatenate(probs)


def summarize(method, P, y, rows, signs, tags, out_dir):
    names = [s["slug"] for s in signs]
    top1 = P.argmax(1)
    top5 = np.argsort(-P, axis=1)[:, :5]
    conf = P.max(1)
    wrong = top1 != y
    m = {
        "n": int(len(y)),
        "top1": float((top1 == y).mean()),
        "top5": float(np.mean([y[i] in top5[i] for i in range(len(y))])),
        "macro_f1": float(f1_score(y, top1, average="macro", labels=range(len(names)), zero_division=0)),
        "wrong_caught_by_threshold": float((conf[wrong] < config.CONFIDENCE_THRESHOLD).mean()) if wrong.any() else 1.0,
        "correct_but_flagged": float((conf[~wrong] < config.CONFIDENCE_THRESHOLD).mean()) if (~wrong).any() else 0.0,
    }
    # robustness subsets
    by_tag = defaultdict(list)
    for i, (p, _, _) in enumerate(rows):
        t = tags.get(os.path.normpath(p), [])
        for tag in t or ["clean"]:
            by_tag[tag].append(i)
    m["robustness"] = {t: {"n": len(ix), "top1": float((top1[ix] == y[ix]).mean())}
                       for t, ix in sorted(by_tag.items())}

    # per-class table
    pr, rc, f1, sup = precision_recall_fscore_support(y, top1, labels=range(len(names)), zero_division=0)
    with open(os.path.join(out_dir, f"per_class_{method}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sign", "precision", "recall", "f1", "support"])
        for i, n in enumerate(names):
            w.writerow([n, f"{pr[i]:.3f}", f"{rc[i]:.3f}", f"{f1[i]:.3f}", int(sup[i])])

    # confusion matrix + the most confused pairs
    cm = confusion_matrix(y, top1, labels=range(len(names)))
    pairs = [(int(cm[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(len(names))
             if i != j and cm[i, j] > 0]
    m["top_confusions"] = [{"true": a, "predicted": b, "count": c} for c, a, b in sorted(pairs, reverse=True)[:10]]
    plot_confusion(cm, names, os.path.join(out_dir, f"confusion_{method}.png"), method)
    return m


def plot_confusion(cm, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix - {title} (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_markdown(results, split, path):
    lines = [f"# Results on split `{split}`\n",
             "| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |",
             "|---|---|---|---|---|---|"]
    for meth, m in results.items():
        lines.append(f"| {meth} | {m['n']} | {m['top1']:.3f} | {m['top5']:.3f} | {m['macro_f1']:.3f} | "
                     f"{m['wrong_caught_by_threshold']:.2f} |")
    tags = sorted({t for m in results.values() for t in m["robustness"]})
    lines += ["\n## Robustness (Top-1 by condition)\n", "| Condition | " + " | ".join(results) + " |",
              "|---|" + "---|" * len(results)]
    for t in tags:
        cells = [f"{results[mm]['robustness'].get(t, {}).get('top1', float('nan')):.3f}" for mm in results]
        n = next(m["robustness"][t]["n"] for m in results.values() if t in m["robustness"])
        lines.append(f"| {t} (n={n}) | " + " | ".join(cells) + " |")
    for meth, m in results.items():
        lines += [f"\n## Most confused pairs - {meth}\n", "| True sign | Predicted as | Count |", "|---|---|---|"]
        lines += [f"| {c['true']} | {c['predicted']} | {c['count']} |" for c in m["top_confusions"]]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--split", default=None, help="test (real photos) or test_synth")
    ap.add_argument("--model", default=None, help="zero-shot model override (smoke tests)")
    ap.add_argument("--pretrained", default="default")
    a = ap.parse_args()

    split = a.split or ("test" if read_split("test") else "test_synth")
    rows = read_split(split)
    if not rows:
        sys.exit(f"No images in split '{split}'. Run splits.py.")
    signs = config.load_signs()
    idx = {s["slug"]: s["class_id"] for s in signs}
    y = np.array([idx[r[1]] for r in rows])

    methods = a.methods or ["zeroshot"] + [m for m, f in (("probe", "probe/probe.pkl"), ("finetune", "finetune/lora.pt"))
                                           if os.path.exists(os.path.join(config.OUT, f))]
    out_dir = os.path.join(config.OUT, "eval")
    os.makedirs(out_dir, exist_ok=True)
    tags = load_tags()
    results = {}
    for meth in methods:
        print(f"== {meth} on {split} ({len(rows)} images)")
        kw = {}
        if meth == "zeroshot":
            kw = {"model_name": a.model, "pretrained": None if a.pretrained == "none" else a.pretrained}
        P = evaluate(meth, rows, signs, **kw)
        results[meth] = summarize(meth, P, y, rows, signs, tags, out_dir)
        r = results[meth]
        print(f"   top1 {r['top1']:.3f}  top5 {r['top5']:.3f}  macro-F1 {r['macro_f1']:.3f}")
    json.dump({"split": split, "results": results}, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    write_markdown(results, split, os.path.join(out_dir, "results.md"))
    print(f"-> {out_dir}/results.md")
    if split == "test_synth":
        print("NOTE: synthetic test set. Add real photos to data/test_real/<slug>/ for honest numbers.")


if __name__ == "__main__":
    main()
