"""
Step 9b - Train the sign DETECTOR (finds WHERE the signs are).

Plain words: the detector only answers "is there a sign here? draw a box".
It does NOT say which sign - that is still CLIP's job. So the detector has
ONE class ("sign"), which makes it easy to train with little data.

Model: YOLO11n (Ultralytics) - "n" = nano, the smallest/fastest version,
starts from weights already trained on everyday objects (COCO).
single_cls=True folds our 46 class ids into one "sign" class.

Data: data/scenes/train (+ mapillary_train if you scraped scenes)
      validated on data/scenes/val (+ mapillary_val)

Run (Colab GPU, ~20-40 min):   python src/train_detector.py --epochs 60
Smoke test (CPU, from scratch):python src/train_detector.py --epochs 1 --model yolo11n.yaml --imgsz 320
Output: outputs/detector/best.pt
Licence note: Ultralytics YOLO is AGPL-3.0 - fine for a school project.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, OUT  # noqa: E402

SCENE_DIR = os.path.join(DATA, "scenes")


def write_yaml():
    """Ultralytics reads a small YAML that says where images are. Labels are found
    automatically: .../images/x.jpg  ->  .../labels/x.txt"""
    def existing(*names):
        return [f"{n}/images" for n in names if os.path.isdir(os.path.join(SCENE_DIR, n, "images"))]
    train = existing("train", "mapillary_train")
    val = existing("val", "mapillary_val")
    if not train or not val:
        sys.exit("No scenes found - run: python src/synth_scenes.py")
    names = [l.strip() for l in open(os.path.join(SCENE_DIR, "classes.txt")) if l.strip()]
    path = os.path.join(SCENE_DIR, "signs.yaml")
    with open(path, "w") as f:
        f.write(f"path: {SCENE_DIR}\n")
        f.write("train: [" + ", ".join(train) + "]\n")
        f.write("val: [" + ", ".join(val) + "]\n")
        if os.path.isdir(os.path.join(SCENE_DIR, "test", "images")):
            f.write("test: test/images\n")
        f.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    print("train sets:", train, "| val sets:", val)
    return path


def main(a):
    from ultralytics import YOLO
    data = write_yaml()
    model = YOLO(a.model)
    model.train(
        data=data, single_cls=True, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        patience=15, project=os.path.join(OUT, "detector"), name="run", exist_ok=True,
        workers=a.workers, seed=42, plots=True, verbose=False,
        # augmentation: flips are fine here (we only ask "is it a sign?", not "left or right?")
        fliplr=0.5, mosaic=1.0, scale=0.5, hsv_v=0.4,
    )
    best = os.path.join(OUT, "detector", "run", "weights", "best.pt")
    shutil.copy(best, os.path.join(OUT, "detector", "best.pt"))
    metrics = YOLO(best).val(data=data, single_cls=True, imgsz=a.imgsz, split="val",
                             project=os.path.join(OUT, "detector"), name="val", exist_ok=True, verbose=False)
    print(f"val  mAP@0.5 {metrics.box.map50:.3f} | precision {metrics.box.mp:.3f} | recall {metrics.box.mr:.3f}")
    print(f"-> {OUT}/detector/best.pt   (training curves: outputs/detector/run/results.png)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt (pretrained) or yolo11n.yaml (from scratch)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
