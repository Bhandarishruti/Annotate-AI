# Detector vs gold (40 images, 550 boxes), tag: rtdetr_r50_b1

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.583 | 0.332 | 0.122 | 0.475 | 0.521 | 0.385 | 0.442 | 1.042 |
| car | a car | 79 | 0.825 | 0.686 | 0.303 | 0.6 | 0.750 | 0.646 | 0.694 | 1.038 |
| cargo_bike | a cargo bike | 20 | 0.930 | 0.730 | 0.396 | 0.35 | 0.824 | 0.700 | 0.757 | 1.002 |
| e_scooter | an electric scooter | 18 | 0.668 | 0.355 | 0.118 | 0.4 | 0.429 | 0.500 | 0.462 | 1.371 |
| person | a pedestrian | 225 | 0.652 | 0.398 | 0.106 | 0.6 | 0.589 | 0.396 | 0.473 | 0.923 |
| traffic_light | a traffic light | 27 | 0.461 | 0.291 | 0.083 | 0.35 | 0.385 | 0.370 | 0.377 | 1.692 |
| traffic_sign | a traffic sign | 98 | 0.537 | 0.291 | 0.105 | 0.575 | 0.500 | 0.347 | 0.410 | 1.540 |
| tram | a tram | 18 | 0.920 | 0.860 | 0.461 | 0.525 | 1.000 | 0.778 | 0.875 | 0.911 |

**mAP@0.5 = 0.493**, mAP@0.5:0.95 = 0.212 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
