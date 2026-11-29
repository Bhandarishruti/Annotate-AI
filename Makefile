.PHONY: up down dev-backend dev-frontend test eval eval-telemetry eval-detector eval-sam eval-test eval-potential eval-finetuned eval-domains train learning-curve compare-models autolabel dev-backend dev-frontend test eval eval-telemetry eval-detector eval-sam eval-test eval-potential train eval-finetuned learning-curve

up:            ## everything in Docker (CPU models) -> http://localhost:8080
	docker compose up --build

down:
	docker compose down

# --- native run: uses the Apple GPU (MPS). Stop Docker first (docker compose down). ---
dev-backend:   ## API on :8000
	cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt -r requirements-ml.txt \
	&& PYTORCH_ENABLE_MPS_FALLBACK=1 DATA_DIR=../data .venv/bin/uvicorn app.main:app --reload --port 8000

dev-frontend:  ## UI on http://localhost:5173
	cd frontend && npm install && npm run dev

test:
	cd backend && .venv/bin/python -m pytest -q

# --- evaluation (native venv; results go to eval/out/) ---
# PROJECT = project name or id (needed when the database has several projects), MODEL = fine-tuned model folder in data/models
PY = backend/.venv/bin/python
PROJECT ?=
MODEL ?=
P = $(if $(PROJECT),--project "$(PROJECT)")
M = $(if $(MODEL),--model $(MODEL))
eval-telemetry:  ## time saved: manual (test images) vs assisted images
	DATA_DIR=data $(PY) eval/telemetry_report.py $(P)
eval-detector:   ## pre-labeler vs the hand-labeled test images (AP, PR curves, best thresholds); MODEL=... for a fine-tuned one
	DATA_DIR=data PYTORCH_ENABLE_MPS_FALLBACK=1 $(PY) eval/detector_eval.py $(P) $(M) $(if $(MODEL),--tag $(MODEL))
eval-potential:  ## simulated saving if the correct proposals had been accepted
	DATA_DIR=data PYTORCH_ENABLE_MPS_FALLBACK=1 $(PY) eval/assist_potential.py --split gold $(P) $(M)
eval-sam:        ## SAM mask quality (NoC@85/90) on a COCO val2017 subset
	$(PY) eval/fetch_coco_subset.py
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(PY) eval/sam_eval.py
eval-test:       ## unit tests of the evaluation code
	cd eval && ../$(PY) -m pytest -q
eval-domains:    ## zero-shot AI on every project with hand-labeled test images (different domains, new labels)
	DATA_DIR=data PYTORCH_ENABLE_MPS_FALLBACK=1 $(PY) eval/domains_report.py
eval: eval-telemetry eval-detector eval-potential eval-sam eval-domains
eval-finetuned:  ## score a fine-tuned model on the test images:  make eval-finetuned PROJECT=... MODEL=rtdetr_r50_b2
	$(MAKE) eval-detector MODEL=$(MODEL) PROJECT="$(PROJECT)"
	$(MAKE) eval-potential MODEL=$(MODEL) PROJECT="$(PROJECT)"

# --- fine-tuning on a project's own labels (test images are never used) ---
N ?= 0   # number of training images (0 = all), e.g. for a learning curve
BASE ?= auto
EPOCHS ?= 40
train:           ## fine-tune on a project:  make train PROJECT=... NAME=my_model   (BASE=..., EPOCHS=..., N=...)
	PYTORCH_ENABLE_MPS_FALLBACK=1 DATA_DIR=data $(PY) scripts/finetune_detector.py $(P) --n-train $(N) --base $(BASE) --epochs $(EPOCHS) $(if $(NAME),--name $(NAME))
compare-models:  ## train + score two backbones on the same data (takes a while)
	$(MAKE) train NAME=cmp_r18 BASE=PekingU/rtdetr_r18vd EPOCHS=30 PROJECT="$(PROJECT)" && $(MAKE) eval-finetuned MODEL=cmp_r18 PROJECT="$(PROJECT)"
	$(MAKE) train NAME=cmp_r50 BASE=PekingU/rtdetr_r50vd EPOCHS=30 PROJECT="$(PROJECT)" && $(MAKE) eval-finetuned MODEL=cmp_r50 PROJECT="$(PROJECT)"
learning-curve:  ## train on increasing numbers of images, score each on the test images
	for n in 10 25 50 100 200; do $(MAKE) train N=$$n NAME=lc_$$n PROJECT="$(PROJECT)" && $(MAKE) eval-finetuned MODEL=lc_$$n PROJECT="$(PROJECT)"; done
autolabel:       ## propose boxes for all unlabeled images of a project (review them in the app)
	DATA_DIR=data PYTORCH_ENABLE_MPS_FALLBACK=1 $(PY) scripts/autolabel.py $(P) $(M)
