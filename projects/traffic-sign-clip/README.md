# 🚦 Traffic Sign Explainer: Fine-tuned CLIP for Cambodian Road Signs

> Point your phone at a street. Every traffic sign gets boxed, named in **English and Khmer**, explained in plain words, and linked to the **fine** for breaking it. Things that only _look_ like signs (shop logos, lamps) are ignored.

|             |                                                                                                                                                                    |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Course**  | ADV, Department of Applied Mathematics and Statistics, Institute of Technology of Cambodia (ITC)                                                                   |
| **Team**    | Heang Piseth, Hang Muykhorng, Chou Kosol, Nang Chettra                                                                                                             |
| **Date**    | December 2026                                                                                                                                                      |
| **Version** | **v5**: 48 traffic signs + 1 "not a traffic sign" class (49 classes)                                                                                               |
| **Status**  | Pipeline run end to end on Google Colab (T4), final run 26 Dec 2026. Final model saved in `outputs_v5/`. Still missing: a test set of our own phone photos (§9.6). |

### Headline results (final model, v5)

| What                                                                     | Result                                                                 |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| Single sign, **real** Mapillary crops (49 signs), fine-tuned CLIP, Top-1 | **100%** (49/49; zero-shot CLIP: 44.9%)                                |
| Single sign, **synthetic** test (1,440), fine-tuned CLIP, Top-1          | **83.8%** (zero-shot: 41.4%)                                           |
| "Not a sign" crops correctly rejected (58 real crops)                    | **93.1%** (54/58)                                                      |
| Many signs, real street photos (78 photos, 98 signs), YOLO11n + CLIP     | per-sign accuracy **56.4%**, false boxes **0.06** per photo (v3: 0.18) |
| Speed, one street photo with 3 signs (T4)                                | **≈ 60 ms**                                                            |

> **Memory hook:** _Spot → Read → Reject → Explain._ The detector **spots**, CLIP **reads**, the "not a sign" class **rejects** look-alikes, and the card **explains**.

---

## Table of contents

1. [Problem](#1-problem)
2. [What the system does](#2-what-the-system-does)
3. [System architecture](#3-system-architecture)
4. [Key ideas (exam-ready)](#4-key-ideas-exam-ready)
5. [Data](#5-data)
6. [Models and training](#6-models-and-training)
7. [How we evaluate](#7-how-we-evaluate)
8. [Results](#8-results)
9. [How to run it (Google Colab)](#9-how-to-run-it-google-colab)
10. [Project structure](#10-project-structure)
11. [Configuration](#11-configuration)
12. [The 49 classes and explanation cards](#12-the-49-classes-and-explanation-cards)
13. [Version history](#13-version-history)
14. [Limitations](#14-limitations)
15. [Future work](#15-future-work)
16. [Ethics, licences and credits](#16-ethics-licences-and-credits)
17. [Troubleshooting](#17-troubleshooting)
18. [References](#18-references)

---

## 1. Problem

Many drivers in Cambodia can't tell what a traffic sign means:

- **Look-alike signs:** _No Parking_ vs _No Stopping_, _Turn right_ (order) vs _Curve right_ (warning).
- **Little formal training:** many riders start driving without ever studying the signs.
- **Hard conditions:** faded paint, dirt, trees in the way, night, rain.
- **Several signs at once:** one pole often carries 2–3 plates, and a junction can show 5 or more.
- **The rules are hidden in legal text:** what a sign means, and the fine for ignoring it, sit in the Road Traffic Law and the fines sub-decree, which few people read.

**Goal:** a phone tool that explains **every** sign in a photo: what it means, what you must do, and what it costs to ignore it.

---

## 2. What the system does

| Mode           | Input                             | Output                                                                                                                    |
| -------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **One sign**   | A close-up photo of a single sign | Sign name (English + Khmer), meaning, fine, legal source. If it isn't a sign: _"This does not look like a traffic sign."_ |
| **Many signs** | A street photo with several signs | Numbered, colour-coded boxes on the photo, one card per sign, and a combined summary                                      |

**Example combined summary (many-signs mode, final model v5, a 2-sign test photo)**

```
2 signs found.
[DON'T]     #2 No right turn - Do not turn right at this point  (fine: Motorbike 100,000 · Car 150,000 · Truck 300,000 riel)
[WATCH OUT] #1 Divided road ahead - The road ahead is split by a median - keep to your side (right), do not cross the median
```

(The round red logo on the building behind, which v4 read as "No motorcycles", is now rejected as "not a sign".)

| Colour     | Group         | Sign categories                                                         |
| ---------- | ------------- | ----------------------------------------------------------------------- |
| 🔴 red     | **DON'T**     | Prohibitory (no entry, no parking, speed limits…)                       |
| 🔵 blue    | **MUST**      | Mandatory + priority (turn left, keep right, stop, give way…)           |
| 🟡 yellow  | **WATCH OUT** | Warning + temporary (curve, school, road works…)                        |
| 🟢 green   | **INFO**      | Information (parking lot, one way)                                      |
| ⚪ grey    | **?**         | The model is not sure (confidence < 0.5), so it shows its top-3 guesses |
| _(hidden)_ | —             | CLIP says "not a traffic sign": the box is dropped                      |

**Safety by design:** the explanation text is **never generated by a model**. It comes from verified cards in `data/signs.csv`, written from the law. The model only decides _which_ sign it is, says "not sure" when it isn't, and says "not a sign" when it's a logo or a lamp.

---

## 3. System architecture

```
TRAINING (offline, Google Colab T4)
 ┌──────────── DATA ──────────────────────────────────────────────────┐
 │ signs.csv (49 classes) ─► templates (Wikimedia / drawn)            │
 │        │                      ├─► synthetic crops ─────┐           │
 │        │                      └─► synthetic scenes ────┼──┐        │
 │        ├─► scrape (Bing, Mapillary) ─► clean ──────────┤  │        │
 │        └─► detector mistakes on real photos            │  │        │
 │              = "not a sign" crops (make_negatives.py) ─┘  │        │
 └───────────────────────────────────────────────────────────┼────────┘
                                                             ▼
                      CLIP fine-tune (LoRA, 49 classes)    YOLO11n detector (1 class)
                                  │                             │
                                  ▼                             ▼
                              lora.pt                        best.pt

INFERENCE (the app)
 street photo ─► YOLO11n: "where are the signs?" (conf ≥ 0.35) ─► boxes
                  └─► crop each box (+25% margin)
                       └─► fine-tuned CLIP: "which sign?" ─► name + confidence
                            ├─ "not a traffic sign"         → drop the box
                            ├─ confidence ≥ 0.5             → card from signs.csv (meaning, fine, law)
                            ├─ confidence < 0.5, det ≥ 0.5  → top-3 guesses, the user picks
                            └─ confidence < 0.5, det < 0.5  → hide (probably not a sign)
                       └─► numbered boxes + DON'T / MUST / WATCH OUT / INFO summary
```

**Why two models?** CLIP looks at the _whole_ image and gives _one_ answer, so with 3 signs in view it gets confused. The job is split in two:

- The **detector** answers _where?_ It has only 1 class ("sign"), so it's easy to train.
- **CLIP** answers _which one?_ This is the hard part: telling 48 look-alike signs apart, plus rejecting things that aren't signs.

> **Analogy:** a _spotter_ points at everything that might be a sign, a _reader_ identifies each one (or says "that's just a logo"), and a _teacher_ sums up the rules.

> **Memory hook (whole pipeline):** _Draw → Fake → Scrape → Clean → Split → Train → Spot → Read → Reject → Explain._

---

## 4. Key ideas (exam-ready)

### 4.1 CLIP = matching, not generating

CLIP turns a **photo** into 512 numbers (a vector) and a **sentence** into another 512 numbers, in the _same_ space. When the two mean the same thing, the vectors point the same way. To classify, compare the photo with one caption vector per class and take the closest:

```latex
p(\text{class}=c \mid \text{photo}) = \frac{\exp(\cos(\mathbf{v}_{img}, \mathbf{t}_c)/\tau)}{\sum_{k=1}^{49}\exp(\cos(\mathbf{v}_{img}, \mathbf{t}_k)/\tau)}
```

CLIP **cannot write** an explanation. It can only pick the best caption. _"CLIP compares, it doesn't compose."_

### 4.2 Prompt ensembling

Each sign has 6–7 captions, e.g. _"a photo of a no U-turn traffic sign"_, _"a white circle with red border and a black U-shaped arrow crossed by a red slash"_, and a Khmer caption. The class vector is the **average** of its caption vectors, a more stable target than any single wording.
The "not a sign" class gets its own 10 captions instead: _"a photo of a shop logo, not a traffic sign"_, _"a round logo on a building"_, _"a street lamp"_, _"a window of a building"_, _"the sky with electric wires"_, and so on.

### 4.3 Three ways to use CLIP (the comparison in this project)

| Method                           | What is trained                                               | Analogy                                         |
| -------------------------------- | ------------------------------------------------------------- | ----------------------------------------------- |
| **Zero-shot**                    | Nothing                                                       | Taking the exam with only general knowledge     |
| **Linear probe**                 | A logistic-regression classifier on frozen CLIP image vectors | Adding a cheat sheet; the brain stays the same  |
| **Contrastive fine-tune + LoRA** | Small adapters inside both encoders                           | Actually studying: sticky notes in the textbook |

### 4.4 Contrastive loss (InfoNCE)

For photo _i_ with true class _y_, pull it toward its own caption and push it away from the other 48:

```latex
\mathcal{L}_i = -\log \frac{\exp(\mathrm{sim}(I_i, T_y)/\tau)}{\sum_{c=1}^{49} \exp(\mathrm{sim}(I_i, T_c)/\tau)}
```

The same maths as softmax cross-entropy, except the "classifier weights" are **caption vectors**, so the model stays a CLIP model. Label smoothing 0.1, CLIP's learned temperature τ kept fixed.

### 4.5 LoRA (Low-Rank Adaptation)

Instead of updating a big weight matrix **W**, learn a small patch:

```latex
W' = W + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r},\; r = 8
```

**B** starts at zero, so training begins from exactly the original CLIP. Only **~1%** of the weights are trained (1.47 M of 151 M). Faster training, fits on a free T4, a small file (a few MB), and less forgetting. LoRA is applied to the MLP layers (`c_fc`, `c_proj`) and attention output projections in **both** encoders.

> **Memory hook:** _base model = download, LoRA = your file._ `lora.pt` only works together with the base CLIP, which downloads automatically.

### 4.6 Synthetic data: cut, paste and randomize

Paste clean sign templates onto street backgrounds, then randomize everything a real photo can vary: angle, size, fading, lighting, night, rain, blur, objects in front, JPEG compression. **Labels come for free**, because we know which sign we pasted and where. This follows _cut-and-paste synthesis_ [6] and _domain randomization_ [7].

### 4.7 Two-stage detection

| Stage | Model             | Question                                                 |
| ----- | ----------------- | -------------------------------------------------------- |
| 1     | YOLO11n (1 class) | _Where_ are the signs?                                   |
| 2     | Fine-tuned CLIP   | _Which_ sign is in each box, or is it not a sign at all? |

**IoU (Intersection over Union)** = overlap area ÷ combined area of the predicted and true boxes. A detection counts as correct when **IoU ≥ 0.5**.

### 4.8 Hard negatives and the reject class (new in v5)

A detector trained to find "sign-like things" will also box things that only _look_ like signs: a round red logo, a lamp, a blue shop board. Instead of making the detector perfect, we teach the **second** stage to say "no":

1. Run the detector at a low threshold on real street photos.
2. Every box that does not touch a labelled sign is a **detector mistake** = a perfect example of "looks like a sign, isn't one". These are called **hard negatives**.
3. Add them (plus random background patches) to CLIP's training as class #49 **`not_a_sign`**.
4. In the app, if CLIP picks `not_a_sign`, the box is dropped.

> **Analogy:** a spotter who points at everything red and round, and a reader who has been shown 300 photos of _"that's just the bank logo"_.

---

## 5. Data

### 5.1 All data sources

| #   | Source                                                                                      | Used for                                                                                                                                                                    | Size                                                           | Licence / note                                |
| --- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------- |
| 1   | **Wikipedia, "Road signs in Cambodia"**                                                     | 45 of the sign classes and their English names. 3 added later: speed limit 40 and side road right (common in Mapillary photos), divided road ahead (missed in a test photo) | 48 sign classes                                                | CC BY-SA                                      |
| 2   | **Wikimedia Commons**                                                                       | Clean sign graphics (templates)                                                                                                                                             | ≤ 48 images                                                    | Free licences, check each file                |
| 3   | **Hand-drawn templates** (`render_signs.py`)                                                | Fallback templates when no Wikimedia match                                                                                                                                  | ≤ 48 images                                                    | Ours                                          |
| 4   | **Bing Image Search** (icrawler)                                                            | Real sign photos                                                                                                                                                            | ≈ 20 per class before cleaning                                 | Copyrighted: training only, not redistributed |
| 5   | **Mapillary API**                                                                           | Real street photos: cropped signs + whole photos with all sign boxes                                                                                                        | 825 sign crops + 382 street photos (304 train / 78 held out)   | CC BY-SA: credit Mapillary                    |
| 6   | **Detector mistakes + background patches** (`make_negatives.py`, from source 5)             | The `not_a_sign` class                                                                                                                                                      | 289 train/val (139 mistakes + 150 patches) + 58 test (38 + 20) | From Mapillary (CC BY-SA)                     |
| 7   | **Synthetic crops** (`synth.py`)                                                            | CLIP training                                                                                                                                                               | 300 × 48 = 14,400                                              | Ours                                          |
| 8   | **Synthetic scenes** (`synth_scenes.py`)                                                    | Detector training                                                                                                                                                           | 3,000 train / 300 val / 300 test                               | Ours                                          |
| 9   | **Our own phone photos** (Phnom Penh)                                                       | **Test only**, never used in training                                                                                                                                       | **Not collected yet** (§9.6)                                   | Ours                                          |
| 10  | **LAION-2B** (via OpenCLIP weights)                                                         | CLIP pre-training, done by others                                                                                                                                           | ~2 B image–text pairs                                          | Pretrained weights only                       |
| 11  | **COCO** (via YOLO11n weights)                                                              | Detector pre-training, done by others                                                                                                                                       | —                                                              | Pretrained weights only                       |
| 12  | **Fines sub-decree (in force 1 May 2020)**, Embassy of Japan unofficial English translation | `fine_riel` column of the cards                                                                                                                                             | 48 cards                                                       | Public document                               |
| 13  | **Road Traffic Law (2015)**                                                                 | `law_ref` column and warning-sign notes                                                                                                                                     | —                                                              | Public law                                    |

**Looked at but not used:** CamTSD (2,700 Cambodian images, 40 classes; no public download), GTSRB, the Mapillary Traffic Sign Dataset, Roboflow "Traffic Sign at HCMC".

### 5.2 Synthetic crops (for CLIP)

| Effect                           | Probability | Purpose                              |
| -------------------------------- | ----------- | ------------------------------------ |
| Perspective tilt                 | 70%         | Signs seen from the side of the road |
| Rotation ±12°                    | 100%        | Bent poles                           |
| Fading + dirt                    | 35%         | Old sun-faded signs                  |
| Far away (sign = 18–35% of crop) | 20%         | Small, distant signs                 |
| Pole drawn under the sign        | 50%         | Realism                              |
| Branch / pole / blob in front    | 15%         | Things blocking the sign             |
| Night (dark + glow + noise)      | 15%         | Night photos                         |
| Rain streaks + low contrast      | ~10%        | Rainy season                         |
| Motion or Gaussian blur          | 30%         | Shaky phone                          |
| JPEG quality 25–85               | 100%        | Messenger compression                |

**No horizontal flip for CLIP:** flipping turns "turn left" into "turn right", so the label would become wrong.

### 5.3 Synthetic scenes (for the detector)

- 640 × 640 street pictures with **1–5 signs** (weights 25/30/22/14/9%).
- **Pole groups:** 1–3 signs stacked on one pole (60/30/10%), as is common in Phnom Penh.
- Sign size log-uniform from **22 to 190 px**, so many small signs. Overlap ≤ IoU 0.05.
- **Hard negatives** in the picture: red discs (tail lights), blue and yellow boards (shops), red rings.
- The same night / rain / blur / occlusion / JPEG effects as the crops.

### 5.4 "Not a sign" crops (`make_negatives.py`, new in v5)

| Step               | Detail                                                                                                                                          |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Source photos      | `data/scenes/mapillary_train` (304 photos) → training; `mapillary_val` (78) → test                                                              |
| Detector mistakes  | YOLO at confidence 0.05; keep boxes ≥ 16 px with IoU < 0.1 to every labelled sign; most confident first                                         |
| Background patches | 3 random squares (32–160 px) per photo in the top 75%, touching no labelled sign                                                                |
| Kept               | Train/val: 139 mistakes + 150 patches = **289** → `data/clean/not_a_sign/` (80/20 split) · Test: 38 + 20 = **58** → `data/test_neg/not_a_sign/` |

### 5.5 Cleaning scraped images (`clean.py`)

1. Drop broken or tiny files (< 48 px).
2. Remove near-duplicates with a perceptual hash (distance ≤ 5).
3. **CLIP check:** keep an image only if its sign is in CLIP's zero-shot top-10.
4. A person checks the contact sheets (`outputs/clean_review/`). _Not done yet._

Result: **987** clean scraped images (Bing + Mapillary) after the CLIP check.

### 5.6 Splits (v5)

| Split            | Source                                                | Single-sign images                                                  | Multi-sign scenes     |
| ---------------- | ----------------------------------------------------- | ------------------------------------------------------------------- | --------------------- |
| Train            | Synthetic + cleaned scraped + "not a sign"            | **13,991** (12,960 synthetic + 1,031 scraped, incl. 232 not-a-sign) | 3,000 + 304 Mapillary |
| Validation       | 10% of synthetic, 20% of scraped                      | **1,685** (1,440 + 245, incl. 57 not-a-sign)                        | 300 + 78 Mapillary    |
| **Test (real)**  | The 78 held-out Mapillary photos (`make_mly_test.py`) | **107 crops** = 49 signs (12 classes) + 58 not-a-sign               | 78 photos, 98 signs   |
| Test (synthetic) | Separate random seed                                  | 1,440 (30 per sign)                                                 | 300                   |

---

## 6. Models and training

### 6.1 CLIP (recognition)

| Setting                 | Value                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------- |
| Model                   | OpenCLIP **ViT-B/16**, weights `laion2b_s34b_b88k`                                    |
| Image size              | 224 × 224                                                                             |
| Classes                 | 49 (48 signs + `not_a_sign`)                                                          |
| LoRA                    | rank 8, alpha 16, dropout 0.05, both encoders (36 image + 36 text layers)             |
| Trainable parameters    | 1.47 M of 151.1 M (0.98%)                                                             |
| Optimizer               | AdamW, lr 1e-4, weight decay 0.01, one-cycle schedule (10% warm-up)                   |
| Batch size / epochs     | 64 / 8                                                                                |
| Loss                    | InfoNCE against the 49 class captions, label smoothing 0.1                            |
| Precision               | Mixed fp16 on GPU                                                                     |
| Train-time augmentation | RandomResizedCrop (0.6–1.0), small affine, colour jitter, 5% grayscale, **no flip**   |
| Best epoch chosen by    | Validation accuracy                                                                   |
| Output                  | `outputs_v5/finetune/lora.pt` (LoRA weights only, a few MB)                           |
| Training time (T4)      | ≈ 23 min (≈ 2.9 min/epoch, GPU to itself) for 8 epochs + ≈ 3 min for the linear probe |

**Linear probe:** frozen CLIP image features + logistic regression, C chosen from {0.5, 2, 8} on validation. Output: `outputs_v5/probe/probe.pkl`.

### 6.2 YOLO11n (detection)

| Setting                   | Value                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------ |
| Model                     | Ultralytics **YOLO11n**, COCO-pretrained (≈ 2.6 M parameters)                                          |
| Classes                   | 1 (`single_cls=True`: every sign is "sign")                                                            |
| Image size                | 640                                                                                                    |
| Epochs / batch / patience | 20 / 32 / 15 (val mAP@0.5 was already 0.96 by epoch 12)                                                |
| Augmentation              | Mosaic, scale 0.5, horizontal flip (fine here: the detector only asks "is it a sign?"), HSV brightness |
| Output                    | `outputs/detector/best.pt` (trained once, in v3, and reused since)                                     |
| Training time (T4)        | ≈ 25 min                                                                                               |

**Zero-shot baseline:** **OWLv2** (`google/owlv2-base-patch16-ensemble`) with the queries "a traffic sign", "a road sign", "a circular road sign", "a warning sign", confidence 0.15, then non-maximum suppression. No training.

---

## 7. How we evaluate

### 7.1 Single sign (`evaluate.py`)

| Metric                            | Question it answers                                                                                                 |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **Top-1 accuracy**                | Is the best guess right?                                                                                            |
| **Top-5 accuracy**                | Is the right class among the top 5?                                                                                 |
| **Macro-F1**                      | Average F1 over classes, every class weighted equally                                                               |
| Per-class precision / recall / F1 | Which signs are weak? (`per_class_*.csv`)                                                                           |
| **Confusion matrix**              | Which sign is mistaken for which (look-alike pairs)                                                                 |
| **Robustness**                    | Top-1 on night / blur / far / faded / rain / occluded subsets                                                       |
| **Safety rule**                   | Of the wrong answers, how many had confidence < 0.5? (The app then shows top-3 instead of a wrong card)             |
| **Rejection** _(v5)_              | Of the real "not a sign" crops, how many does CLIP call `not_a_sign`? And how many real signs are wrongly rejected? |

### 7.2 Many signs (`evaluate_multi.py`)

| Level      | Metric                           | Question                                                                                   |
| ---------- | -------------------------------- | ------------------------------------------------------------------------------------------ |
| Detection  | **Recall** @ IoU 0.5             | Of the real signs, how many did we box? **Most important**: a missed sign means no warning |
| Detection  | Precision, false boxes per photo | Are we boxing things that aren't signs?                                                    |
| Detection  | **AP@0.5**                       | Area under the precision–recall curve                                                      |
| End to end | **Per-sign accuracy**            | Found **and** named correctly (a missed sign counts as wrong)                              |
| End to end | **Whole-photo accuracy**         | % of photos where **every** sign is right                                                  |
| Breakdown  | By sign size and crowd size      | Small (< 32 px) / medium / large; 1, 2, 3, 4–5 signs per photo                             |

Evaluation keeps every box (`hide_unsure=False`), so the numbers are not flattered by the app's hiding rule. Boxes that CLIP calls `not_a_sign` _are_ dropped, because that is part of the model.

---

## 8. Results

> All runs on Google Colab (T4 GPU). Numbers come from `outputs/` (v3, 13 Dec), `outputs_v4/` (15 Dec) and `outputs_v5/` (26 Dec; summary in `outputs_v5/summary.txt`).
>
> **Read this first, about honesty.** We have **no test set of our own phone photos yet**. The "real" results use **held-out Mapillary street photos** instead. Three caveats:
>
> 1. Mapillary's sign labels come from Mapillary's own detector; we did not check them by hand.
> 2. The detector used these photos only to choose its best epoch; it never trained on them.
> 3. Some photos may show the same physical signs as the Mapillary crops used to train CLIP.
>
> So the real single-sign numbers (49 signs) are **small and probably optimistic**. The synthetic test (1,440) is larger and harder.

### 8.1 Final model (v5): single sign

**Real Mapillary crops (107 = 49 signs in 12 classes + 58 not-a-sign)**
| Method | Top-1 (all 107) | Top-1 (49 signs) | Not-a-sign rejected (58) | Wrong answers caught by 0.5 rule |
|---|---|---|---|---|
| Zero-shot CLIP | 32.7% | 44.9% (22/49) | 22.4% (13/58) | 80.6% |
| Linear probe | 74.8% | 53.1% (26/49) | 93.1% (54/58) | 18.5% |
| **Fine-tuned CLIP + LoRA** | **96.3%** | **100% (49/49)** | **93.1% (54/58)** | 0% (0 of 4) |

**Synthetic test set (1,440, 30 per sign; no not-a-sign crops in it)**
| Method | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 rule | Correct answers wrongly flagged |
|---|---|---|---|---|---|
| Zero-shot CLIP | 41.4% | 74.9% | 39.0% | 85.9% | 32.4% |
| Linear probe | 70.8% | 93.3% | 68.4% | 79.8% | 22.0% |
| **Fine-tuned CLIP + LoRA** | **83.8%** | **98.1%** | **81.7%** | 55.8% | 9.4% |

**Training curve (v5 fine-tune, validation 1,685 images)**
| Epoch | 0 (zero-shot) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Val accuracy | 42.0% | 88.4% | 96.0% | 96.5% | 97.0% | 97.1% | 97.2% | 97.2% | **97.3%** |

Linear probe on validation: C = 0.5 → 88.5%, C = 2 → 91.2%, **C = 8 → 93.0%** (chosen).

**What the 4 fine-tune mistakes on the real crops were:** all 4 were "not a sign" crops read as a sign (stop, pedestrian crossing, no U-turn, no honking), and all 4 were _confident_ (≥ 0.5), so the safety rule did not catch them. Every one of the 49 real signs was named correctly.

**Why the linear probe looks worse on real signs here (53.1%):** it rejects too much. 22 of the 49 real signs were called "not a sign" (precision of the reject class only 71%). The fine-tuned model rejects just as many real non-signs (93.1%) but never rejects a real sign (precision 100%).

### 8.2 Final model (v5): many signs (real Mapillary photos, 78 photos, 98 signs)

| Detector + CLIP                         | AP@0.5 | Precision | Recall | False boxes / photo | Per-sign accuracy | Whole-photo correct |
| --------------------------------------- | ------ | --------- | ------ | ------------------- | ----------------- | ------------------- |
| YOLO11n + v3 CLIP (47 signs), conf 0.25 | 61.4%  | 80.0%     | 57.1%  | 0.18                | 57.4%             | 55.8%               |
| YOLO11n + v4 CLIP (48 signs)            | 61.4%  | —         | 57.1%  | —                   | 56.4%             | 55.8%               |
| **YOLO11n + v5 CLIP (+ not a sign)**    | 60.7%  | **91.7%** | 56.1%  | **0.06**            | **56.4%**         | 55.8%               |

Compared with v3, adding the reject class cut false boxes per photo from **0.18 to 0.06** (3× fewer) and raised precision from **80.0% to 91.7%**, at the cost of 1 of the 98 real signs (recall 57.1% → 56.1%). AP and per-sign accuracy stay about the same, because the detector itself is unchanged.

### 8.3 All versions side by side

|                                        | v3 (13 Dec)       | v4 (15 Dec)               | **v5 (26 Dec)**           |
| -------------------------------------- | ----------------- | ------------------------- | ------------------------- |
| Classes                                | 47 signs          | 48 signs (+ divided road) | **48 signs + not a sign** |
| Synthetic test, fine-tune Top-1        | 82.3% (1,410)     | 83.9% (1,440)             | **83.8%** (1,440)         |
| Real crops, fine-tune Top-1 (49 signs) | 98.0%             | 100%                      | **100% (49/49)**          |
| Real not-a-sign crops rejected         | — (no such class) | —                         | **93.1% (54/58)**         |
| Real photos, per-sign accuracy         | 57.4%             | 56.4%                     | **56.4%**                 |
| Real photos, false boxes / photo       | 0.18              | —                         | **0.06**                  |
| Best val accuracy                      | 97.6%             | 97.4%                     | 97.3%                     |

### 8.4 Your 2-sign test photo across versions

|                        | v3                                    | v4                                            | **v5**                                                    |
| ---------------------- | ------------------------------------- | --------------------------------------------- | --------------------------------------------------------- |
| No right turn (bottom) | ✅ named + fine                       | ✅ named + fine                               | ✅ named + fine                                           |
| Divided road (top)     | ❓ "not sure" (not in the 47)         | ✅ Divided road ahead                         | ✅ Divided road ahead                                     |
| False boxes            | ❌ 2 "not sure" boxes on the building | ❌ 1: round red logo read as "No motorcycles" | ✅ **none**: the logo box is now rejected as "not a sign" |

### 8.5 Robustness (v3 fine-tune, synthetic test; one image can have several tags)

| Condition         | N   | Zero-shot | Probe | Fine-tuned |
| ----------------- | --- | --------- | ----- | ---------- |
| Clean (no effect) | 118 | 61.0%     | 76.3% | 79.7%      |
| Seen at an angle  | 976 | 43.0%     | 69.1% | 82.9%      |
| Night             | 219 | 45.2%     | 69.4% | 80.4%      |
| Blur              | 426 | 41.1%     | 66.4% | 83.1%      |
| Far (small sign)  | 270 | 27.4%     | 53.3% | **74.1%**  |
| Faded             | 501 | 42.9%     | 70.7% | 81.4%      |
| Rain              | 155 | 41.3%     | 67.7% | 80.0%      |
| Partly blocked    | 208 | 35.6%     | 65.9% | 81.7%      |

Fine-tuning helps most where zero-shot CLIP is weakest: far signs (+47 points) and blocked signs (+46 points).

### 8.6 Most-confused sign pairs (fine-tuned CLIP, synthetic test, 30 images per sign)

| True sign                     | Predicted as          | v3 count | v5 count | Why (our analysis)                                                                 |
| ----------------------------- | --------------------- | -------- | -------- | ---------------------------------------------------------------------------------- |
| Pedestrian crossing (warning) | School ahead          | 28 / 30  | 22 / 30  | Both triangles with walking people; only the number and size of the figures differ |
| No parking on odd days        | No parking            | 28 / 30  | 27 / 30  | Same blue disc and red slash; only a small "I" mark differs                        |
| Turn right (order)            | Curve right (warning) | 26 / 30  | 23 / 30  | Same right-pointing arrow; only the shape differs (blue circle vs triangle)        |
| One way                       | Turn right            | 26 / 30  | 26 / 30  | White arrow on blue in both                                                        |
| Turn left (order)             | Curve left (warning)  | 24 / 30  | 22 / 30  | Mirror of the right-hand pair                                                      |
| Road works                    | School ahead          | —        | 22 / 30  | Both warning triangles with human figures                                          |

These pairs are exactly the "confusing signs" this project is about: the difference is one small detail. _(Confusion matrix image: `outputs_v5/eval_synth/confusion_finetune.png`)_

### 8.7 Detector comparison (v3 CLIP; real photos 78 / 98 signs, synthetic 300 / 785 signs)

| Detector           | Test      | AP@0.5    | Precision | Recall    | False boxes / photo | Per-sign acc. | Whole-photo |
| ------------------ | --------- | --------- | --------- | --------- | ------------------- | ------------- | ----------- |
| OWLv2 (zero-shot)  | real      | 55.3%     | 27.9%     | **76.5%** | 2.49                | **71.3%**     | **70.1%**   |
| YOLO11n, conf 0.25 | real      | **61.4%** | **80.0%** | 57.1%     | **0.18**            | 57.4%         | 55.8%       |
| YOLO11n, conf 0.10 | real      | 61.4%     | 64.9%     | 64.3%     | 0.44                | 61.2%         | 59.7%       |
| OWLv2 (zero-shot)  | synthetic | 83.7%     | 97.0%     | 65.2%     | 0.05                | 52.7%         | 28.3%       |
| **YOLO11n**        | synthetic | **99.2%** | **99.2%** | **99.2%** | **0.02**            | **76.1%**     | **53.0%**   |

### 8.8 Where multi-sign breaks (v3, real photos)

| Group             | YOLO11n recall | YOLO11n per-sign acc. | OWLv2 recall | OWLv2 per-sign acc. |
| ----------------- | -------------- | --------------------- | ------------ | ------------------- |
| Small (< 32 px)   | 32%            | 30%                   | 63%          | 53%                 |
| Medium (32–95 px) | 92%            | 92%                   | 94%          | 94%                 |
| Large (≥ 96 px)   | 100%           | 100%                  | 100%         | 100%                |
| 1 sign in photo   | 65%            | 65%                   | 86%          | 79%                 |
| 2 signs           | 40%            | 37%                   | 55%          | 47%                 |
| 3 signs           | 47%            | 54%                   | 67%          | 69%                 |

(No real test photo had 4–5 labelled signs.)

### 8.9 Speed (Colab T4, one 1920 × 1080 photo)

| Step                                        | Time  |
| ------------------------------------------- | ----- |
| YOLO11n detection                           | 15 ms |
| CLIP, one sign crop                         | 17 ms |
| Whole photo with 3 signs (detect + 3 crops) | 60 ms |

OWLv2 takes about 0.8 s per photo on the same GPU, roughly 13× slower than the whole YOLO + CLIP pipeline.

### 8.10 Key findings

1. **Fine-tuning works.** Top-1 on the synthetic test rose from 41.4% (zero-shot) to **83.8%**, and on real Mapillary sign crops from 44.9% (22/49) to **100% (49/49)**. On the synthetic test the linear probe lands in between (70.8%), so updating the encoders with LoRA adds about 13 points over a frozen-feature classifier on the synthetic test.
2. **The hardest pairs are the truly confusing signs:** pedestrian crossing vs school ahead, no parking vs no parking on odd days, order vs warning arrows. Each pair differs by one small detail.
3. **Multi-sign: detection is the bottleneck, not naming.** Medium and large signs (≥ 32 px) are found and named correctly 92–100% of the time. Most mistakes are **small, far-away signs (< 32 px)**: YOLO finds only 32% of them.
4. **Synthetic-trained detectors don't fully transfer.** YOLO11n gets 99.2% recall on synthetic scenes but 57–64% on real photos. OWLv2 finds more real signs (76.5%) but draws ~14× more false boxes and is ~13× slower.
5. **A missing class is cheap to fix** (v4): adding "divided road ahead" took ≈ 45 min on a T4 and fixed that sign at once, without hurting the others (83.9% vs 82.3%).
6. **A reject class turns detector mistakes into training data** (v5): 93.1% of real "not a sign" crops are now rejected while all 49 real signs are still named correctly, and false boxes per street photo drop 3× (0.18 → 0.06). It only works with fine-tuning: the linear probe also rejects 93% of non-signs but wrongly rejects 22 of 49 real signs.
7. **The 0.5 confidence rule is a useful safety net.** It catches about half of the wrong answers on the synthetic test while flagging under 10% of correct ones. In the app those show "not sure, maybe A / B / C" instead of a wrong card.

### 8.11 Example output (held-out real Mapillary photo, v3)

```
3 signs found.
[DON'T] #1 No entry - No vehicle may enter this road from this side  (fine: Motorbike 100,000 · Car 150,000 · Truck 300,000 riel)
[DON'T] #3 No parking - You may stop briefly to drop off but may not park  (fine: Motorbike 60,000 · Car 75,000 · Truck 150,000 riel)
[MUST] #2 Keep right - Pass the obstacle on its right side  (fine: Motorbike 100,000 · Car 150,000 · Truck 300,000 riel)
```

Pictures: `outputs/demo/demo_1_explained.jpg` … `demo_3`, `outputs/eval_multi/examples/`, and your photo per version: `outputs_v4/jkafaflha_explained.jpg`, `outputs_v5/jkafaflha_explained.jpg`.

---

## 9. How to run it (Google Colab)

### 9.1 First time

1. Upload `traffic-sign-clip.zip` to **My Drive** (the root, not a folder) of the account you'll use. _(Ours: heangpisethhh@gmail.com.)_
2. Open `notebooks/run_all.ipynb` in Colab **with the same Google account** (Drive → right-click → Open with → Google Colaboratory).
3. **Runtime → Change runtime type → T4 GPU.**
4. Run the cells **top to bottom**.

| Step | Notebook section                          | Script(s)                                                             | Time (T4) |
| ---- | ----------------------------------------- | --------------------------------------------------------------------- | --------- |
| 0    | Setup                                     | mount Drive, `pip install`                                            | 2 min     |
| 1    | Templates                                 | `fetch_templates.py`, `render_signs.py`                               | 1 min     |
| 2    | Scrape _(optional)_                       | `scrape_bing.py`, `scrape_mapillary.py`, `mapillary_raw_to_scenes.py` | 10–30 min |
| 3    | Clean                                     | `clean.py`                                                            | 3 min     |
| 4    | Synthetic crops                           | `synth.py`                                                            | 5–10 min  |
| 5    | "Not a sign" crops _(needs the detector)_ | `make_negatives.py`                                                   | 2 min     |
| 6    | Splits                                    | `splits.py`, `make_mly_test.py`                                       | 1 min     |
| 7    | Train CLIP                                | `train.py --method probe`, `train.py --method finetune`               | 25–40 min |
| 8    | Evaluate single sign                      | `evaluate.py`, `evaluate.py --split test_mly`                         | 3 min     |
| 9    | Many signs                                | `synth_scenes.py`, `train_detector.py`, `evaluate_multi.py`           | 30–50 min |
| 10   | Demo                                      | `multisign.py`, `app.py` (Streamlit + Cloudflare tunnel)              | 1 min     |

> **Order matters for step 5:** the "not a sign" crops come from the _detector's mistakes_, so the detector (step 9) must exist first. On a brand-new run: steps 1–4 → 9 (detector) → 5 → 6 → 7 → 8.

### 9.2 After every disconnect or restart

Colab forgets the Drive connection and installed packages. Run first:

```python
from google.colab import drive
drive.mount('/content/drive')          # click "Connect to Google Drive" quickly, it times out
%cd /content/drive/MyDrive/traffic-sign-clip
!pip -q install -r requirements.txt
```

If `from predictor import ...` still says _No module named 'predictor'_, use the full path:

```python
import sys; sys.path.insert(0, '/content/drive/MyDrive/traffic-sign-clip/src'); sys.path_importer_cache.clear()
```

### 9.3 Long runs without losing work

- **Copy results to Drive after every step**, not only at the end. Colab's local disk (`/content/...`) is wiped when the session dies.
- Train from a **local copy** (`/content/tsc`): reading 14,000 small images straight from Drive is several times slower.
- Run long jobs with `nohup … &` in the Colab **Terminal**, so they keep going if the browser tab disconnects. Keep the laptop awake.
- The free GPU has a **daily usage limit**. If Colab says _"cannot connect to a GPU due to usage limits"_, wait several hours (usually under a day) or use another account.

### 9.4 Mapillary token _(optional)_

1. mapillary.com/developer → **Register application**, **READ** access only.
2. Copy the **Client Token** (`MLY|…`).
3. In Colab: 🔑 **Secrets** → add `MAPILLARY_TOKEN` → turn on notebook access.
4. Never paste the token into the notebook or a screenshot.

### 9.5 Command reference

```bash
# data
python src/fetch_templates.py
python src/render_signs.py
python src/scrape_bing.py --per-query 40
python src/scrape_mapillary.py --dry-run
python src/scrape_mapillary.py --max-per-class 150
python src/scrape_mapillary.py --scenes --max-scenes 400
python src/mapillary_raw_to_scenes.py              # downloaded Mapillary photos -> detector scenes
python src/clean.py --topk 10
python src/synth.py --per-class 300
python src/synth.py --only divided_road            # (re)make one sign's images only
python src/make_negatives.py                       # "not a sign" crops (needs outputs/detector/best.pt)
python src/splits.py
python src/make_mly_test.py                        # held-out Mapillary photos -> real test sets

# single sign
python src/train.py --method probe
python src/train.py --method finetune --epochs 8 --batch-size 64
python src/evaluate.py                             # synthetic test
python src/evaluate.py --split test_mly            # real Mapillary crops (+ not-a-sign)

# many signs
python src/synth_scenes.py --train 3000 --val 300 --test 300
python src/train_detector.py --epochs 20 --batch 32
python src/evaluate_multi.py --detectors yolo owlv2

# demo
python src/multisign.py street.jpg                 # -> street_explained.jpg
python src/pick_demo.py                            # 3 best demo pictures from the real test photos
python src/dump.py                                 # one-page summary of all metrics
streamlit run app.py
```

### 9.6 Adding a real test set (the honest exam)

**Single sign:** `data/test_real/<slug>/photo.jpg`, 10–20 photos per sign, cropped roughly around the sign. Optional `data/test_real/tags.csv`:

```
file,tags
no_parking/IMG_01.jpg,night|far
```

Put a few non-sign crops (logos, lamps) in `data/test_real/not_a_sign/` to test rejection too.

**Many signs:** about 50 street photos with 2 or more signs each.

1. Draw boxes in **CVAT** or **Roboflow**. Label signs outside the 48 as `other_sign`.
2. Export in **YOLO** format.
3. Put them in `data/test_scenes/images/` and `data/test_scenes/labels/`.

---

## 10. Project structure

```
traffic-sign-clip/
├── README.md
├── config.py                 # all paths + settings
├── requirements.txt
├── app.py                    # Streamlit demo: "One sign" / "Many signs"
├── yolo11n.pt                # COCO-pretrained detector start weights
├── notebooks/
│   └── run_all.ipynb         # the whole pipeline on Colab
├── data/
│   ├── signs.csv             # 49 classes + explanation cards
│   ├── templates/            # one clean image per sign
│   ├── backgrounds/          # street photos (optional)
│   ├── raw/ → clean/         # scraped single-sign images (+ clean/not_a_sign/)
│   ├── synthetic/            # generated crops (+ tags.csv)
│   ├── synthetic_test/       # synthetic test crops (other seed)
│   ├── scenes/               # synthetic scenes + mapillary_train / mapillary_val (YOLO labels)
│   ├── test_mly/             # real sign crops from held-out Mapillary photos
│   ├── test_neg/             # real "not a sign" crops from the same photos
│   ├── test_real/            # YOUR single-sign test photos
│   ├── test_scenes/          # multi-sign test photos + boxes
│   └── splits.csv
├── src/
│   ├── fetch_templates.py    # Wikimedia templates
│   ├── render_signs.py       # hand-drawn templates (offline fallback)
│   ├── scrape_bing.py        # Bing photos + backgrounds
│   ├── scrape_mapillary.py   # Mapillary crops + whole scenes
│   ├── mapillary_raw_to_scenes.py  # downloaded Mapillary photos -> YOLO scenes
│   ├── make_negatives.py     # "not a sign" crops: detector mistakes + background
│   ├── make_mly_test.py      # held-out Mapillary photos -> real test sets
│   ├── clean.py              # dedupe + CLIP filter + review sheets
│   ├── synth.py              # synthetic crops (--only, --out)
│   ├── synth_scenes.py       # synthetic multi-sign scenes
│   ├── splits.py             # train / val / test
│   ├── data.py               # dataset + transforms
│   ├── model.py              # CLIP, captions (incl. not-a-sign captions), LoRA
│   ├── train.py              # linear probe + LoRA fine-tune
│   ├── predictor.py          # one interface for zero-shot / probe / fine-tune
│   ├── evaluate.py           # single-sign metrics
│   ├── train_detector.py     # YOLO11n, 1 class
│   ├── multisign.py          # detect → crop → CLIP → reject / explain → drawing
│   ├── evaluate_multi.py     # multi-sign metrics
│   ├── pick_demo.py          # pick + draw 3 demo photos
│   └── dump.py               # print all metrics on one page
└── outputs/                  # v3 results + the detector
    ├── probe/  finetune/  detector/
    ├── eval/  eval_mly/  eval_multi/  demo/
outputs_v4/                   # v4: 48 signs   (probe, finetune, eval*, jkafaflha_explained.jpg)
outputs_v5/                   # v5: 48 signs + not a sign  (same layout + summary.txt)  <- FINAL
```

**Which model to use:** `outputs_v5/finetune/lora.pt` (CLIP) + `outputs/detector/best.pt` (YOLO). To load an older version, point `config.OUT` at `outputs_v4` or `outputs`; v4 needs `signs.csv` without the `not_a_sign` row (48 rows), v3 without the last two.

---

## 11. Configuration

All settings live in `config.py`. Change them there, never inside the scripts.

| Setting                         | Default                          | Meaning                                                                                                |
| ------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `MODEL_NAME` / `PRETRAINED`     | `ViT-B-16` / `laion2b_s34b_b88k` | CLIP backbone                                                                                          |
| `IMAGE_SIZE`                    | 224                              | CLIP input size                                                                                        |
| `SYNTH_PER_CLASS`               | 300                              | Synthetic crops per sign                                                                               |
| `BATCH_SIZE` / `EPOCHS` / `LR`  | 64 / 8 / 1e-4                    | Fine-tuning                                                                                            |
| `LORA_RANK` / `LORA_ALPHA`      | 8 / 16                           | LoRA size and strength                                                                                 |
| `CONFIDENCE_THRESHOLD`          | 0.5                              | Below this, show top-3 instead of one card                                                             |
| `DETECT_CONF`                   | 0.35 (was 0.25)                  | YOLO box confidence needed to show a box (OWLv2: 0.15)                                                 |
| `HIDE_UNSURE_BELOW`             | 0.5                              | Hide a box when CLIP is unsure (< 0.5) **and** the detector score is < 0.5. Evaluation keeps all boxes |
| `not_a_sign` row in `signs.csv` | category `none`                  | When CLIP's top answer is this class, the box is dropped                                               |

---

## 12. The 49 classes and explanation cards

`data/signs.csv` holds one row per class:

| Column             | Example (No parking)                                   | Source                                         |
| ------------------ | ------------------------------------------------------ | ---------------------------------------------- |
| `class_id`, `slug` | 7, `no_parking`                                        | Ours                                           |
| `name_en`          | No parking                                             | Wikipedia                                      |
| `category`         | prohibitory                                            | Wikipedia sections (`none` for not-a-sign)     |
| `visual`           | blue circle with red border and one red diagonal slash | Ours (also a CLIP caption)                     |
| `confused_with`    | `no_stopping`                                          | Ours (pairs to check in the confusion matrix)  |
| `meaning_draft`    | You may stop briefly to drop off but may not park      | Ours                                           |
| `name_km`          | ហាមចត                                                  | Draft, **must be checked by a native speaker** |
| `fine_riel`        | Motorbike 60,000 · Car 75,000 · Truck 150,000 riel     | Fines sub-decree (2020)                        |
| `law_ref`          | Fines sub-decree (2020): "Stop or park wrong"          | Fines sub-decree (2020)                        |

**Classes by category**
| Category | # | Classes |
|---|---|---|
| Prohibitory | 17 | no left turn, no right turn, no U-turn, no entry, closed to all vehicles, no motorcycles, no trucks, no parking, no stopping, no parking odd days, no parking even days, no overtaking, no honking, speed limit 20, speed limit 40 _(v3)_, speed limit 50, height limit |
| Mandatory | 8 | keep right, keep left, turn right, turn left, go straight, straight or right, straight or left, pedestrians only |
| Priority | 5 | stop, give way, priority road, end of priority road, give way to oncoming traffic |
| Warning | 15 | other danger, curve right, curve left, crossroad, T-junction, side road right _(v3)_, roundabout, pedestrian crossing, school, traffic lights, road narrows, slippery road, hump, two-way traffic, divided road ahead _(v4)_ |
| Temporary | 1 | road works |
| Information | 2 | one way, parking lot |
| **None** | 1 | **not a traffic sign** _(v5)_: logos, lamps, windows, banners, trees, background |
| **Total** | **49** | 48 signs + 1 reject class |

**Fine groups used** (fines sub-decree, in force 1 May 2020; unofficial English translation by the Embassy of Japan)
| Violation (sub-decree wording) | Motorbike | Car | Truck | Applied to |
|---|---|---|---|---|
| Violate the ban, order, priority and pedestrian signs | 100,000 | 150,000 | 300,000 | Most prohibitory, mandatory and priority signs |
| Violate turning and over-taking | 100,000 | 150,000 | 300,000 | No left / right / U-turn, no overtaking |
| Wrong direction | 100,000 | 150,000 | 300,000 | No entry, one way |
| Stop or park wrong | 60,000 | 75,000 | 150,000 | No parking, no stopping, odd/even-day parking |
| Use sound improperly | 80,000 | 120,000 | 225,000 | No honking |
| Speeding (1–19 / 20–29 / 30–39 / 40+ km/h over) | 60,000–100,000 | 120,000–300,000 | 225,000–625,000 | Speed limits |
| — | — | — | — | Warning and information signs: no fine for the sign itself |

> ⚠️ Fines and enforcement change, and fines were temporarily suspended during 2026. Check the current rules before presenting. The app gives **general information, not legal advice**.

---

## 13. Version history

| Version | Date      | What changed                                                                                                    | Why                                           | Saved in      |
| ------- | --------- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ------------- |
| v1      | early Dec | One sign only: zero-shot vs linear probe vs LoRA fine-tune, 45 signs                                            | Proposal                                      | —             |
| v2      | early Dec | **Many signs**: YOLO11n (1 class) + CLIP per box, OWLv2 baseline, combined summary                              | Lecturer asked for several signs at once      | —             |
| v3      | 13 Dec    | Real Mapillary street photos; +speed limit 40, +side road right (47 signs); real test sets from held-out photos | They are common in real photos                | `outputs/`    |
| v4      | 15 Dec    | +divided road ahead (48 signs); detector threshold 0.25 → 0.35; hide boxes when both models are unsure          | Missed sign + 2 false boxes in a test photo   | `outputs_v4/` |
| **v5**  | 26 Dec    | **+not a traffic sign** class trained on the detector's own mistakes; boxes CLIP rejects are dropped            | A round red logo was read as "No motorcycles" | `outputs_v5/` |

> **Memory hook (versions):** _One → Many → Real → Missing → Fake._ One sign, many signs, real photos, a missing sign, a fake sign.

---

## 14. Limitations

- **48 signs only.** Other real signs are boxed (`other_sign` in the labels) but not named; they may be rejected as "not a sign" or guessed wrongly.
- **Small, far-away signs** (< 32 px) are the hardest for both the detector and CLIP.
- **The reject class can over-reject:** a dirty or half-hidden real sign may be called "not a sign". §8.1 reports how often this happens on the real crops.
- **No text reading:** sub-plates under a sign (e.g. _"7:00–17:00"_) and direction text are not read.
- **Synthetic-to-real gap:** most training data is synthetic, so real-photo scores can be lower than synthetic ones.
- **The real test set is small and not hand-checked** (49 sign crops, 58 not-a-sign crops, 78 photos), all from Mapillary.
- **Khmer captions help CLIP only a little,** because CLIP was trained mostly on English. Khmer comes mainly from the cards, and the names need native-speaker review.
- **One photo at a time:** no video tracking.
- **The legal content is a snapshot.**

---

## 15. Future work

- **Our own test photos** (30–50 street photos in Phnom Penh), to get fully honest real-world numbers.
- **Tiled detection** (run YOLO on 4 zoomed-in parts of each photo) for small, far-away signs.
- **Retrain the detector with the hard negatives**, so fewer false boxes reach CLIP at all.
- **OCR for sub-plates** (times, distances, vehicle types), e.g. a Khmer-capable OCR model.
- **More classes**, including all signs from the Wikipedia list, plus a "request a sign" feedback loop.
- **Real-time video** on the phone (YOLO + CLIP exported to ONNX / TFLite).
- **Link to a traffic-law Q&A** (RAG) for questions like _"Can I park here on Sunday?"_.
- **Simple Khmer explanations** rewritten by an LLM, but only from the verified card text.
- **CamTSD** (if the authors share it) as real Cambodian training and test data.

---

## 16. Ethics, licences and credits

- **Scraped Bing images** are copyrighted. Used **only for training**, not redistributed.
- **Mapillary imagery:** CC BY-SA. _"Street-level imagery © Mapillary contributors."_
- **Wikimedia / Wikipedia:** CC BY-SA, or each file's own licence.
- **OpenCLIP** (MIT) and LAION-2B pre-trained weights.
- **Ultralytics YOLO11:** AGPL-3.0 (fine for academic use; a commercial app would need a licence).
- **OWLv2:** Apache-2.0 (Google).
- **Fines:** Embassy of Japan in Cambodia, unofficial English translation of the 2020 sub-decree.
- **Privacy:** street photos may contain faces and number plates. We don't publish the raw test photos. Blur faces and plates before sharing examples.
- **Test photo:** the 2-sign photo used in §8.4 is a watermarked stock image, used only as an informal test, never for training.
- **Safety:** this tool is a learning aid. Drivers must follow the real signs and the traffic police.

---

## 17. Troubleshooting

| Problem                                                   | Fix                                                                                                                              |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | --- |
| `can't open file '/content/src/...'`                      | Wrong folder: run the mount + `%cd` cell                                                                                         |
| `No module named open_clip` / `ultralytics` / `predictor` | Colab restarted: run the setup cell (§9.2)                                                                                       |
| "credential propagation was unsuccessful"                 | The notebook was opened with a different Google account than the Drive. Open it from Drive with the account that owns the folder |
| "You need access" when opening the notebook               | Chrome is signed in with the wrong Google account; switch accounts                                                               |
| Drive mount: `ValueError: mount failed`                   | The "Connect to Google Drive" popup timed out; rerun the cell and click quickly                                                  |
| "Cannot connect to a GPU due to usage limits"             | Free daily GPU limit used up; try again later or use another account                                                             |
| Training stopped and the results are gone                 | The session died before results were copied to Drive; copy after every step (§9.3)                                               |
| A long pasted command does nothing in the Terminal        | The terminal line limit is ~4,000 characters; split it into parts                                                                |
| `CUDA out of memory`                                      | `--batch-size 32` (CLIP) or `--batch 16` (YOLO)                                                                                  |
| Fine-tune val accuracy doesn't rise                       | Lower `--lr 5e-5`; check the templates by eye                                                                                    |
| Mapillary returns 0 features / `401`                      | Bigger bbox; token must include `MLY                                                                                             | `   |
| Detector misses small signs                               | `--imgsz 960`; more Mapillary scenes; tiled detection                                                                            |
| Logos or shop signs get boxed                             | That's what `not_a_sign` is for: add more examples with `make_negatives.py` and retrain CLIP                                     |
| `fetch_templates` picked the wrong image                  | Delete that PNG from `data/templates/`, rerun `render_signs.py`                                                                  |
| OWLv2: `no attribute 'post_process_object_detection'`     | New `transformers` version; already handled in `multisign.py`                                                                    |

---

## 18. References

1. Radford, A. et al. (2021). _Learning Transferable Visual Models From Natural Language Supervision_ (CLIP). ICML.
2. Cherti, M. et al. (2023). _Reproducible Scaling Laws for Contrastive Language-Image Learning_ (OpenCLIP). CVPR.
3. Schuhmann, C. et al. (2022). _LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text Models_. NeurIPS Datasets & Benchmarks.
4. Hu, E. J. et al. (2022). _LoRA: Low-Rank Adaptation of Large Language Models_. ICLR.
5. van den Oord, A., Li, Y. & Vinyals, O. (2018). _Representation Learning with Contrastive Predictive Coding_ (InfoNCE). arXiv:1807.03748.
6. Dwibedi, D., Misra, I. & Hebert, M. (2017). _Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection_. ICCV.
7. Tobin, J. et al. (2017). _Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World_. IROS.
8. Shrivastava, A., Gupta, A. & Girshick, R. (2016). _Training Region-based Object Detectors with Online Hard Example Mining_. CVPR. (hard negatives)
9. Minderer, M., Gritsenko, A. & Houlsby, N. (2023). _Scaling Open-Vocabulary Object Detection_ (OWLv2). NeurIPS.
10. Jocher, G. & Qiu, J. (2024). _Ultralytics YOLO11_. github.com/ultralytics/ultralytics.
11. Mapillary. _Mapillary API v4 documentation_. mapillary.com/developer.
12. Wikipedia contributors. _Road signs in Cambodia_.
13. Royal Government of Cambodia. _Road Traffic Law_ (2015) and _Sub-decree on fines for road traffic offences_ (amended, in force 1 May 2020); unofficial English translation by the Embassy of Japan in Cambodia.
14. Ratitya, S. & Tokunaga, M. (2025). _Traffic Signs Mapping in Cambodia with Deep Learning and GNSS_ (CamTSD). ACRS 2025.
