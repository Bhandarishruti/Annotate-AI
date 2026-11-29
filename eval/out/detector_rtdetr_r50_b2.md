# Detector vs gold (40 images, 550 boxes), tag: rtdetr_r50_b2

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.515 | 0.314 | 0.109 | 0.575 | 0.618 | 0.323 | 0.424 | 0.938 |
| car | a car | 79 | 0.829 | 0.678 | 0.299 | 0.7 | 0.820 | 0.633 | 0.714 | 1.030 |
| cargo_bike | a cargo bike | 20 | 0.755 | 0.675 | 0.387 | 0.525 | 0.923 | 0.600 | 0.727 | 1.008 |
| e_scooter | an electric scooter | 18 | 0.672 | 0.385 | 0.144 | 0.625 | 0.636 | 0.389 | 0.483 | 1.148 |
| person | a pedestrian | 225 | 0.650 | 0.405 | 0.109 | 0.65 | 0.591 | 0.404 | 0.480 | 0.877 |
| traffic_light | a traffic light | 27 | 0.570 | 0.328 | 0.105 | 0.625 | 0.588 | 0.370 | 0.455 | 1.635 |
| traffic_sign | a traffic sign | 98 | 0.559 | 0.299 | 0.106 | 0.5 | 0.415 | 0.398 | 0.406 | 1.545 |
| tram | a tram | 18 | 0.976 | 0.813 | 0.456 | 0.475 | 1.000 | 0.722 | 0.839 | 0.892 |

**mAP@0.5 = 0.487**, mAP@0.5:0.95 = 0.214 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
