# annotate-ai: a general-purpose, AI-assisted image annotation platform

**Name:** [YOUR NAME] · **Course:** [COURSE TITLE] · **Date:** November 2026
**Code:** [GITHUB LINK] · **Demo video:** [VIDEO LINK]

## 1. Problem and users

Training and testing object detectors needs boxes and masks around objects, and drawing them by hand is slow. I built a web platform, in the spirit of tools such as Roboflow, where **any user can create a project for any kind of images, define their own labels, and get AI proposals that they review instead of drawing everything**. I then measured whether this saves effort and how good the proposals are, on two very different projects.

**Users:** a researcher, student, shop owner, city planner or NGO with a folder of images and a question such as "count the bikes", "find the animals" or "mark the products". They need a labeled dataset in a standard format (COCO, YOLO or Pascal VOC). **Domain: none fixed.** Nothing about the image type or the label names is hard-coded in the source code. Two projects serve as evidence: a street-scene case study (8 labels, German cities) and an animal photo project (4 labels).

## 2. Features and why

| Feature | Why |
|---|---|
| Projects, each with its own images and **user-defined labels** (name, colour, optional AI prompt) | The tool must work for any domain; labels are data, not code |
| Image upload and list, delete | Minimum requirement |
| Box tool with resize, relabel, undo, zoom and pan | Baseline manual labeling |
| SAM click and box prompts to a polygon mask | Masks without tracing outlines; works on any object (class-agnostic) |
| **Zero-shot pre-label:** an open-vocabulary detector proposes boxes for the project's own labels from their names or AI prompts; proposals are dashed and reviewed with accept, fix or reject | New labels work immediately, without any training data |
| **Train on my labels:** one button fine-tunes a detector on the project's accepted boxes and makes it the pre-labeler | The AI improves for this user's images and labels |
| **Test images:** images can be marked as test images (T); they are never trained on and are what the evaluation measures | Honest quality numbers |
| Autosave, export to COCO (with polygons), YOLO, Pascal VOC, as a zip including the images | Standard formats, requirement |
| Telemetry: active seconds per image, drawn, edited and accepted boxes, SAM clicks | Evidence for effort saved |

## 3. Architecture and AI integration

- **Backend:** FastAPI and SQLite (projects, classes, images, annotations, events). Endpoints per project for labels, images, export, `/api/detect`, `/api/sam/*`, model list and training.
- **Frontend:** React, TypeScript and Konva (canvas), served by nginx in Docker. A start page lists projects; the editor has a label manager and an "AI model" panel.
- **Run:** `docker compose up` (CPU models; Docker on macOS has no GPU access). Native mode (`make dev-backend`, `make dev-frontend`) uses the Apple GPU (MPS).
- **SAM** (`facebook/sam-vit-base`, Hugging Face transformers): the image embedding is computed once per image and cached; each click or box only runs the light decoder. The mask becomes a simplified polygon with OpenCV. SAM is class-agnostic, so it generalizes to any object.
- **OWLv2** (`google/owlv2-base-patch16-ensemble`): open-vocabulary detector. For each label of the project, the text prompt (the label's own AI prompt if set, otherwise the label name in plain words) gives boxes with scores. Raw detections are cached so the score slider is instant; per-class and cross-class non-maximum suppression remove duplicates.
- **Fine-tuned detector (RT-DETR):** the "Train on my labels" button (`backend/app/train.py`, also `make train`) fine-tunes RT-DETR on the project's accepted boxes in the background and saves the model per project. The same `/api/detect` endpoint then uses it; the interface and review workflow do not change.
- **Pseudo-labeling:** `scripts/autolabel.py` runs the project's own detector over unlabeled images and stores the boxes as *proposed*; a human reviews them in the app. No box is exported or trained on until accepted.
- **Annotation provenance:** each box stores its source (manual, sam, model, model_edited) and status (proposed or accepted); only accepted boxes are exported, trained on or evaluated.

All models are open-source pretrained weights downloaded and run locally. No external AI API is used.

## 4. Models, prompts and fine-tuning

**Prompts.** For the zero-shot detector in the street project the prompt wording changed the result more than any threshold. On a tram-stop test image the best "person" score was 0.15 with "a person" and 0.33 with "a pedestrian", so the latter is used. Person also gets a lower cut-off than other classes. Rewording other prompts gave no reliable gain on the assisted split.

**Fine-tuning (street project, experiments).** I fine-tuned RT-DETR (Zhao et al.; `PekingU/rtdetr_r18vd` and `PekingU/rtdetr_r50vd`, COCO-pretrained, new 8-class head) with Hugging Face transformers on the Apple GPU: AdamW, learning rate 1e-4 (backbone 1e-5), one-cycle schedule, batch 4, 640 px input, 40 epochs, random horizontal flip and brightness/contrast jitter. Only accepted (human-reviewed) boxes are used. The test (gold) images are never used for training or tuning. The in-app trainer uses the same recipe with the label set of the project (40 epochs by default, `r50` on a GPU and `r18` on a CPU).

**Validation and epoch choice.** 10% of the non-gold images (about 46 in the final run) are held out as a validation set. After every epoch the validation loss is computed, and the weights of the epoch with the lowest validation loss are kept. The validation loss reached its minimum early (epoch 15 of 40 for r18, epoch 11 of 40 for r50) and rose afterwards while the training loss kept falling, which is mild overfitting; the kept checkpoint avoids it. The gold set is never used to pick an epoch.

**Training time.** On the M4 Pro (24 GB), 245 training images took 23 minutes for r18 and 41 minutes for r50.

**Models compared.** Zero-shot OWLv2; RT-DETR r18 trained on 48 images, on 245 images; RT-DETR r50 trained on 245 images (`rtdetr_r50_b1`) and on 416 images (`rtdetr_r50_b2`). All are scored on the same 40 gold images.

## 5. Data and labeling protocol (street case study)

- **Images:** 502 photos from Wikimedia Commons (CC BY, CC BY-SA, CC0 only), found with search queries over 38 German cities. Attribution is in `data/SOURCES.csv`. Near-duplicates (perceptual hash) and unusable images (paintings, postcards, black-and-white or historic photos, showrooms, screenshots) were removed. Only real photographs are kept.
- **Gold set (test images):** 40 images with 550 boxes, labeled completely by hand with the box tool only (no model proposals, no SAM). They carry the test flag in the app and are never edited after the first evaluation. The split is stratified by image type with a fixed seed.
- **Training and validation:** the other 462 images. The first ones (about 50) were labeled with SAM clicks and corrected model boxes. The rest (about 410) were pseudo-labeled by my own local models (`scripts/autolabel.py`) and then reviewed one by one by me: wrong boxes deleted, missing boxes drawn, correct boxes accepted. In the final run, 416 images are used for training and 46 for validation.
- **Total:** 502 images and 5,952 accepted boxes (see the class table below).

| label | accepted boxes |
|---|---|
| person | 1,893 |
| car | 1,469 |
| traffic_sign | 1,025 |
| traffic_light | 546 |
| bicycle | 488 |
| e_scooter | 282 |
| tram | 145 |
| cargo_bike | 104 |
| **total** | **5,952** |

- **Rules:** one box per object; objects under about 20 px are not labeled; e-bikes, rental bikes and pedelecs count as bicycle; e_scooter is stand-up kick scooters only (sit-down electric mopeds are not labeled); a cargo bike with trailer is one object; riders get a separate person box; traffic_sign means official road signs (warning, speed, priority, prohibition, parking, the round H stop sign, electronic warning boards with a traffic symbol), with a tight box on the sign face; street-name plates, the blue U or S station sign, wayfinding and tourist direction boards, timetable boards, advertisements, tram and rail operating signs, and memorial plaques are not labeled; car means cars, taxis, SUVs and small vans (large trucks and buses are not labeled); traffic_light is one tight box per signal head.
- **Independence of the test set:** the gold labels were made without any model help, so the test set does not inherit the models' mistakes. The training labels did come from reviewed model proposals (see Limitations).

## 6. Evaluation

All numbers are reproducible with `make eval-detector`, `make eval-potential`, `make eval-sam`, `make eval-domains`, `make train` and `make eval-finetuned` (scripts in `eval/`; results in `eval/out/`). Annotator: one person (me). Timing counts active time only (20 s idle cut-off).

### 6.1 Street project: detector against the gold set (550 boxes)

AP@0.5 per class on the 40 gold images (101-point interpolation). The five columns are different models, all scored on the same images.

| class | gold boxes | zero-shot OWLv2 | RT-DETR r18, 48 imgs | RT-DETR r18, 245 imgs | RT-DETR r50, 245 imgs | RT-DETR r50, 416 imgs |
|---|---|---|---|---|---|---|
| bicycle | 65 | 0.30 | 0.08 | 0.24 | 0.33 | 0.31 |
| car | 79 | 0.57 | 0.53 | 0.64 | 0.69 | 0.68 |
| cargo_bike | 20 | 0.75 | 0.67 | 0.86 | 0.73 | 0.68 |
| e_scooter | 18 | 0.18 | 0.00 | 0.14 | 0.36 | 0.39 |
| person | 225 | 0.19 | 0.28 | 0.35 | 0.40 | 0.41 |
| traffic_light | 27 | 0.09 | 0.07 | 0.25 | 0.29 | 0.33 |
| traffic_sign | 98 | 0.17 | 0.15 | 0.28 | 0.29 | 0.30 |
| tram | 18 | 0.43 | 0.55 | 0.77 | 0.86 | 0.81 |
| **mAP@0.5** | | 0.334 | 0.290 | 0.440 | **0.493** | **0.487** |
| mAP@0.5:0.95 | | 0.110 | 0.118 | 0.193 | 0.212 | 0.214 |
| mAP@0.3 | | 0.566 | n/a | 0.645 | 0.697 | 0.690 |

**Main results.** Fine-tuning on reviewed labels raised mAP@0.5 from 0.33 (zero-shot) to 0.49 with the r50 backbone, and mAP@0.5:0.95 from 0.11 to 0.21. With 48 training images the small model was still worse than zero-shot (0.29), with 245 images it was clearly better (0.44), and the larger r50 backbone added another 0.05. Cargo bikes and trams are detected best (AP@0.5 0.7 to 0.9, precision up to 1.0 for trams); signs, lights and bicycles are weakest.

**More data stopped helping.** Going from 245 to 416 training images did not change the score: 0.493 versus 0.487 is a difference of 0.006, far inside the noise of a 40-image test set with 18 to 27 boxes for several classes. Per-class changes of up to 0.05 in either direction (cargo_bike 0.73 to 0.68, light 0.29 to 0.33) are not reliable. I treat the two r50 models as tied and use the one trained on more images (`rtdetr_r50_b2`) as the final model; this choice is made on the amount of training data, not on the gold score. The curve therefore rises steeply up to about 250 images and then flattens, on this test set and with my labels.

**Strict versus loose overlap.** mAP@0.3 is 0.69 but mAP@0.5 is 0.49. I report mAP@0.5 as the main number and mAP@0.3 only as context. The gap is largest for traffic_light (0.57 versus 0.33) and traffic_sign (0.56 versus 0.30). The median area ratio gold/model is 1.6 for lights and 1.5 for signs, so my hand-drawn gold boxes are looser than the models' boxes. The detectors find these objects, but the box style differs, and strict IoU punishes this. Part of the gap between the two numbers is therefore a labeling-style effect and not a detection failure.

### 6.2 SAM on COCO val2017 (150 instances, balanced over 7 categories, simulated user)

| prompt | mean mask IoU |
|---|---|
| box (ground-truth box) | 0.789 |
| 1 click | 0.371 |
| 3 clicks | 0.763 |
| 5 clicks | 0.827 |

NoC@85 is 5.3 clicks and NoC@90 is 6.8 (cap 10). A box prompt is much more efficient than clicks. Buses and stop signs are easy (box IoU about 0.90); bicycles are hardest (box IoU 0.62, NoC@85 8.8) because of the thin frame, which matters in this domain.

### 6.3 Labeling effort (measured)

| | manual (gold) | assisted |
|---|---|---|
| images | 40 | 48 |
| boxes | 550 | 414 |
| median seconds per image | 50 | 64 |
| **seconds per box (total time / total boxes)** | **6.1** | **11.4** |

**The assisted workflow was 1.9 times slower per box.** The assisted images were labeled mostly with SAM clicks (788 clicks for 357 SAM boxes, about 2.2 per box). Of 403 proposals shown, none were accepted unchanged, 57 were corrected and 31 rejected; the rest were ignored. Final assisted boxes: 357 from SAM, 55 corrected model boxes, 2 manual. Gold and assisted images are different pictures, so the per-box figure is the fair comparison. I did not run a controlled user study with several annotators. The review of the roughly 410 pseudo-labeled images was done after this measurement and was excluded from the timing (a telemetry cut-off), so the measured 6.1 versus 11.4 seconds compares only the gold and the first assisted images.

### 6.4 Estimated saving from proposals (simulation)

If a proposal that matches a final box (IoU at least 0.5, same class) were accepted with one key press (assumed 1.5 s) and a wrong proposal rejected (assumed 1.0 s), with the measured 6.1 s for every other box, the cut-offs chosen per class on one half of the gold images and applied to the other half (2-fold cross-validation):

| model | boxes accepted with one key | simulated saving |
|---|---|---|
| zero-shot OWLv2 | 36% | 16% |
| RT-DETR r18, 10 images | 23% | 13% |
| RT-DETR r18, 25 images | 27% | 15% |
| RT-DETR r18, 48 images | 33% | 16% |
| RT-DETR r18, 245 images | 38% | 23% |
| RT-DETR r50, 245 images | 44% | 27% |
| RT-DETR r50, 416 images | 46% | 26% |

The saving grows with the amount of training data and the backbone, and flattens at about 26 to 27%, in line with the mAP curve. With the r50 model no per-class mix of two detectors is needed. Persons give the largest absolute saving (about 330 s on the 40 gold images), because there are so many of them; e_scooter saves almost nothing (23 wrong proposals for 8 matches) and traffic_sign has many wrong proposals (65 for 40 matches). These are simulations with assumed accept and reject times, not measurements of a user.

### 6.5 Generalization to a new domain: animals

To test the main claim (the tool works for any images and labels) I created a second project in the running app, with different images and four new labels typed in by me, **Bird, Horse, Dog, Cat**, with no prompts and no code change. Images: 103 photos from Wikimedia Commons (CC BY, CC BY-SA, CC0; found with `scripts/fetch_domain.py`, attribution in the CSV next to the images), 30 of them chosen at random as test images, labeled completely by hand (106 boxes, no model help); the other 73 were labeled with model proposals that I reviewed (156 accepted boxes). In total the project has 262 accepted boxes (Bird 126, Horse 68, Dog 49, Cat 19).

| | street, zero-shot | animals, zero-shot | animals, fine-tuned |
|---|---|---|---|
| test images / boxes | 40 / 550 | 30 / 106 | 30 / 106 |
| mAP@0.5 | 0.334 | **0.628** | **0.791** |
| mAP@0.3 | 0.565 | 0.890 | n/a |
| mAP@0.5:0.95 | 0.110 | n/a | 0.395 |
| boxes accepted with one key | 36% | 52% | 62% |
| simulated labeling-time saving | 16% | 20% | **33%** |

| animal label | test boxes | zero-shot AP@0.5 | fine-tuned AP@0.5 |
|---|---|---|---|
| Bird | 66 | 0.29 | 0.39 |
| Horse | 20 | 0.57 | 0.81 |
| Dog | 17 | 0.65 | 0.96 |
| Cat | 3 | 1.00 | 1.00 |

**Reading.** With nothing but the label names the AI reaches mAP@0.5 of 0.63 on a domain it was never set up for; the street scenes are much harder (small, crowded objects such as signs, lights and pedestrians). Fine-tuning on only 73 images reviewed in the app raised mAP@0.5 to 0.79 and the simulated saving from 20% to 33%, so the improve-with-my-labels loop works in the new domain as well. Limits: Bird stays weak (recall 0.36 after training, many small and flying birds, and the largest test class); the fine-tuned Bird AP@0.3 (0.58) is even lower than zero-shot (0.68), so 73 images are too few for it; Cat has 3 test boxes and its 1.00 means nothing; mAP@0.5:0.95 is only 0.40 because strict overlap needs tight boxes. The saving figures are simulations that reuse the 6.1 s per manually drawn box measured on the street images and assumed accept/reject times, so for this domain they are an estimate, not a measurement. The numbers come from `make eval-domains`, `make eval-finetuned` and `make eval-potential` (`eval/out/`).

### 6.6 Failure cases (street project)

Examples are in `eval/out/gallery/` (green = gold, red = model):
1. Cargo bike detected as a plain bicycle, covering only the frame and rear wheel.
2. Trailer and bike split into two objects at low confidence.
3. Blue "U" station sign predicted as a traffic sign (a labeling-rule false positive).
4. Round H sign boxed by the model against the whole timetable column in the gold label (inconsistent early rule).
5. Crowded tram platform: small and partly hidden people are missed.
6. Rental e-bikes mistaken for e-scooters.
7. Night scenes: street lamps and illuminated shop boards proposed as traffic signs, and small distant lights, people and bicycles proposed with low scores (seen while reviewing the pseudo-labels).
8. Dense crowds behind a large banner: the fine-tuned r50 model still finds the people (top scores 0.91 to 0.95 in a protest-march test image), but occluded and partly hidden people in such scenes are the hardest case for any box labeling rule.

## 7. Limitations

- Only two domains were evaluated (street scenes and animals), both ordinary photographs of objects that open-vocabulary models know. Specialised domains (medical images, microscopy, satellite images, technical drawings) will probably get much weaker zero-shot proposals and need the fine-tuning button and more labeling; I did not test this.
- The animal test set is small (30 images, 106 boxes, only 3 cats), and the fine-tuning is a single run.
- One annotator, one session, no inter-annotator agreement and no controlled user study; labels have my own style and errors.
- The gold set is small (40 images; 18 to 27 boxes for rare classes), so per-class numbers have wide uncertainty and I give no confidence intervals. Differences below about 0.05 AP should not be read as real. Choosing between r18 and r50 used the gold set, which is a small selection effect with only two candidates.
- Training labels came from reviewing model proposals, which can anchor me to the model's boxes and make me accept slightly wrong ones; the gold labels, made without any model help, are the safeguard. The effort of this review was not measured.
- Wikimedia often has several photos from the same walk or photographer; the perceptual-hash filter removes exact and near duplicates but not different shots of the same place, so some training and gold images may be similar.
- The labeling rules for signs changed during the work; I re-labeled sign boxes once, and the gold box style is looser than model boxes, which lowers strict-IoU scores for lights and signs.
- The effort comparison measured a SAM-click workflow; the benefit of accepting proposals is only simulated.
- Fine-tuning used one seed per setting; the learning curve is a single run per point, and r18 and r50 were trained with slightly different procedures at 48 images (no validation split).
- e_scooter, bicycle and traffic_light are weak; the cause is partly label style, partly few examples, and partly confusion between rental e-bikes and scooters.
- Docker on macOS runs the models on the CPU only; the r50 weights (about 170 MB) are not stored in the git repository.
- Wikimedia images over-represent clean daytime photos and well-known locations. Some images show identifiable people; faces were not blurred and the dataset is for coursework only.

## 8. Use of AI assistance

Claude (Anthropic) was used as a coding assistant, as permitted by the course instructor. It wrote or helped write most of the source code (backend, frontend, evaluation, training and pseudo-labeling scripts) and explained concepts; the conversation records are kept as proof. I decided the projects, labels and labeling rules, labeled the test images of both projects (street and animals) completely by hand, reviewed every pseudo-labeled or proposed training image myself, ran all experiments on my own machine, and checked the results. Claude did not annotate any image and no image was sent to an external service. No external AI service is called by the application; all models (SAM, OWLv2, RT-DETR) are open weights that run locally. The pseudo-labels came from my own locally trained detector and were reviewed by a human.

## 9. References

- Kirillov et al. *Segment Anything.* ICCV 2023.
- Minderer et al. *Scaling Open-Vocabulary Object Detection* (OWLv2). NeurIPS 2023.
- Zhao et al. *DETRs Beat YOLOs on Real-time Object Detection* (RT-DETR). CVPR 2024.
- Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014 (val2017 subset, images CC BY 2.0).
- Wolf et al. *Transformers: State-of-the-Art NLP.* EMNLP 2020 (Hugging Face transformers). PyTorch, FastAPI, React, Konva, OpenCV.
- Images: Wikimedia Commons, individual licenses and authors in `data/SOURCES.csv`.
