# Annotato

*Annotato* (repository name: `annotate-ai`) is a general-purpose, AI-assisted image annotation platform. Any kind of images (street scenes, animals, products,
documents, medical images ...), your own labels per project, and AI that proposes boxes and masks which you review.

* **Projects:** every project has its own images and its own label set. Labels are created in the app, there is no label list in the source code.
* **AI that generalizes:**
  * **SAM** (Segment Anything): click or box prompt to a polygon mask, works on any object.
  * **Open-vocabulary pre-labeling (OWLv2):** type a label such as *red blood cell* or *espresso machine* and the detector proposes boxes for it, without any training. A label can have an optional "AI prompt" with a better description.
  * **Train on my labels:** one button fine-tunes a detector (RT-DETR) on the accepted boxes of the project, so the AI improves for *your* images and labels.
* **Export:** COCO (with polygons), YOLO and Pascal VOC, as a zip with the images.
* **Evidence:** telemetry (time per box), evaluation scripts for detection (AP), SAM (clicks to reach a mask quality), and a zero-shot report across several image domains.

All models are open weights from Hugging Face and run locally. No external AI service or API is called.

## Deliverables (public links)

| what | link |
|---|---|
| Source code | https://github.com/Bhandarishruti/Annotate-AI |
| Annotated dataset (Animals, COCO format with images, 269 images, 1,322 boxes) | https://github.com/Bhandarishruti/Annotate-AI/tree/main/export/Animals_coco |
| Fine-tuned model (RT-DETR r50, Animals, mAP@0.5 0.799 on 54 hand-labeled test images) | https://huggingface.co/ShrutiBhandari/annotato-animals-rtdetr-r50 |
| Evaluation results and scripts | `eval/` and `eval/out/` |
| Report | `docs/` |

The weights are published for reference (classes in this order: Bird, Horse, Dog, Cat; base model `PekingU/rtdetr_r50vd`). The same model can be re-created in the app with the **Train on my labels** button (about 24 minutes on an Apple M4 Pro).

## Run (one command)

```bash
docker compose up --build
```

Open <http://localhost:8080> (port already in use? Start with `APP_PORT=8090 docker compose up --build` and open <http://localhost:8090>). Data is stored in `./data` (images + SQLite + trained models).
The first start downloads the SAM weights (~375 MB) and, on first use of pre-labeling, OWLv2 (~600 MB) from Hugging Face into `data/hf_cache` (internet needed once).
Docker on macOS runs the models on the **CPU**; training in Docker works but is slow (use the native mode for the Apple GPU).

## Run natively (Apple GPU / MPS, much faster)

```bash
docker compose down   # free the ports if Docker is running
make dev-backend      # terminal 1  (API on :8000, sets PYTORCH_ENABLE_MPS_FALLBACK=1)
make dev-frontend     # terminal 2  (UI on http://localhost:5173)
make test             # backend tests
```
Both modes share the same `./data` folder. SAM checkpoint: `SAM_MODEL=...`; device: `SAM_DEVICE=cpu|mps|cuda`, `DETECTOR_DEVICE=...`.

## Usage

1. **Create a project** on the start page (name, optional description).
2. **Add labels** (right panel): type one or several names separated by commas (*cat, dog*). The pencil icon edits the name, colour and the optional **AI prompt** (a short description the detector searches for, default: the label name).
3. **Upload images** (left panel).
4. **Box mode (`B`)**: pick a label (right panel or keys `1`-`9`), **drag** to draw a box. Click a box to select it: drag to move, handles to resize, `⌫` to delete, `⌘Z` to undo.
5. **SAM mode (`S`)**: drag a box around ONE object, or click it (green point; right-click the background for a red point). `Enter` accepts the outline as a polygon of the active label.
6. **Pre-label (`P`)**: the AI proposes dashed boxes for all labels of the project, with a score. `Y` accepts the selected one, `1`-`9` fixes the label and accepts, dragging/resizing fixes and accepts, `⌫` rejects; **Accept all** / **Reject all** act on everything; *min score* filters (instant, cached). Accepted boxes are stored with `source = model` or `model_edited`. Only accepted boxes are exported or trained on.
7. **Train on my labels** (right panel, "AI model"): fine-tunes a detector on the accepted boxes of the project in the background; when it is done it is selected as the pre-labeling model (you can switch back to zero-shot in the same menu). Images marked **T** (`T` key, or **Mark all as test images**) are *test images*: they are never used for training and are what the evaluation scripts measure.
8. **Export** COCO / YOLO / VOC from the toolbar (zip with images and labels).
9. View: scroll to zoom, hold `Space` and drag to pan, `0` fits, `A`/`D` switch image. Everything autosaves.

## Evaluation (reproducible)

Run natively (`make dev-backend` once creates `backend/.venv`; also `backend/.venv/bin/pip install matplotlib` for plots).
Results go to `eval/out/`. With several projects, add `PROJECT="name or id"`.

| command | what it measures |
|---|---|
| `make eval-detector PROJECT=...` | pre-labeler vs the hand-labeled test images: AP@0.3 / 0.5 / 0.5:0.95, precision-recall, best score threshold per label, failure cases. `MODEL=<folder in data/models>` scores a fine-tuned model |
| `make eval-potential PROJECT=... [MODEL=...]` | simulated labeling time saved if the correct proposals are accepted (2-fold cross-validated cut-offs) |
| `make eval-telemetry PROJECT=...` | measured seconds per box: manual (test images) vs assisted |
| `make eval-sam` | SAM on a seeded COCO val2017 subset (box-prompt IoU, clicks to reach IoU 0.85 / 0.90) |
| `make eval-domains` | **generalization:** zero-shot detection across *all* projects that have hand-labeled test images (different image types, different labels) |
| `make train PROJECT=... NAME=... [EPOCHS=40 N=0 BASE=auto]` | fine-tune on a project (the same code as the app button) |
| `make eval-finetuned PROJECT=... MODEL=...` | score a fine-tuned model on the test images |
| `make learning-curve PROJECT=...` / `make compare-models PROJECT=...` | accuracy against the number of training images / r18 vs r50 backbone |
| `make autolabel PROJECT=... [MODEL=...]` | pseudo-label unlabeled images with the project's own model; a human then reviews them in the app |
| `make eval-test` | unit tests of the evaluation code |

Building a new evaluation domain takes minutes: `python3 scripts/fetch_domain.py --out data/domains/animals --query "dog park" --query "cat on sofa" --per-query 10`,
create a project in the app, add the labels, upload, draw the boxes by hand, press **Mark all as test images**, then `make eval-domains`.

## Case study: street scenes in German cities

`docs/REPORT.md` documents one project in depth: 8 labels (person, bicycle, cargo bike, e-scooter, car, tram, traffic sign, traffic light),
502 Wikimedia Commons photos, 40 hand-labeled test images, a fine-tuned RT-DETR, and the measured effect on labeling effort.
The data preparation scripts for it live in `scripts/` (`fetch_commons.py`, `triage.py`, `sync_sources.py`, `case_study_prompts.py`) and are not used by the app.
A database from the single-project version is migrated automatically on first start (all images, labels and boxes go into one project;
the old `data/gold_split.json` becomes test images). `python3 scripts/case_study_prompts.py` restores the AI prompts of that project.

## Layout

```
backend/   FastAPI + SQLite, exporters, detector / SAM services, training (app/train.py), tests
frontend/  React + TypeScript + Konva (project list, label manager, annotation canvas, model panel)
eval/      evaluation scripts and their tests
scripts/   case-study data preparation, autolabel, fine-tuning wrapper
data/      runtime data (images, database, models); git-ignored
```

## Telemetry

For every image the UI logs active working time (idle gaps over 20 s excluded) and the number of boxes drawn / edited / deleted, SAM clicks and accepts,
and proposals shown / accepted / rejected / edited (`events` table, `GET /api/events`). The evaluation scripts use it to compare manual and assisted effort.

## Libraries and models

FastAPI, Uvicorn, Pillow, Pydantic, NumPy, OpenCV, PyTorch, Hugging Face Transformers, React, Konva / react-konva, Vite, pycocotools (tests).

- SAM, ViT-B: A. Kirillov et al., *Segment Anything*, ICCV 2023 (`facebook/sam-vit-base`).
- OWLv2: M. Minderer et al., *Scaling Open-Vocabulary Object Detection*, NeurIPS 2023 (`google/owlv2-base-patch16-ensemble`).
- RT-DETR: Y. Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024 (`PekingU/rtdetr_r18vd`, `rtdetr_r50vd`).

COCO images in the SAM evaluation are CC BY 2.0 (Flickr), see https://cocodataset.org/#termsofuse.
