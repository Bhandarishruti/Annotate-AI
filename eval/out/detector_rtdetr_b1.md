# Detector vs gold (40 images, 550 boxes), tag: rtdetr_b1

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.465 | 0.238 | 0.080 | 0.5 | 0.552 | 0.246 | 0.340 | 1.049 |
| car | a car | 79 | 0.806 | 0.643 | 0.294 | 0.725 | 0.762 | 0.608 | 0.676 | 0.990 |
| cargo_bike | a cargo bike | 20 | 0.910 | 0.860 | 0.425 | 0.45 | 0.889 | 0.800 | 0.842 | 1.122 |
| e_scooter | an electric scooter | 18 | 0.554 | 0.139 | 0.048 | 0.425 | 0.250 | 0.278 | 0.263 | 0.667 |
| person | a pedestrian | 225 | 0.601 | 0.346 | 0.096 | 0.475 | 0.558 | 0.364 | 0.441 | 0.860 |
| traffic_light | a traffic light | 27 | 0.408 | 0.246 | 0.081 | 0.6 | 0.533 | 0.296 | 0.381 | 1.489 |
| traffic_sign | a traffic sign | 98 | 0.519 | 0.280 | 0.098 | 0.525 | 0.528 | 0.286 | 0.371 | 1.715 |
| tram | a tram | 18 | 0.897 | 0.766 | 0.423 | 0.425 | 1.000 | 0.722 | 0.839 | 0.909 |

**mAP@0.5 = 0.440**, mAP@0.5:0.95 = 0.193 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
