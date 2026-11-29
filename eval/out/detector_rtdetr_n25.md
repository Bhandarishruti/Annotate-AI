# Detector vs gold (40 images, 550 boxes), tag: rtdetr_n25

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.139 | 0.026 | 0.006 | 0.275 | 0.185 | 0.077 | 0.109 | 0.519 |
| car | a car | 79 | 0.617 | 0.464 | 0.163 | 0.275 | 0.612 | 0.519 | 0.562 | 1.098 |
| cargo_bike | a cargo bike | 20 | 0.714 | 0.603 | 0.281 | 0.375 | 0.632 | 0.600 | 0.615 | 0.997 |
| e_scooter | an electric scooter | 18 | 0.252 | 0.019 | 0.004 | 0.15 | 0.062 | 0.222 | 0.098 | 0.658 |
| person | a pedestrian | 225 | 0.570 | 0.311 | 0.080 | 0.35 | 0.426 | 0.369 | 0.395 | 0.837 |
| traffic_light | a traffic light | 27 | 0.002 | 0.001 | 0.000 | 0.05 | 0.010 | 0.037 | 0.016 | 1.541 |
| traffic_sign | a traffic sign | 98 | 0.249 | 0.079 | 0.026 | 0.325 | 0.175 | 0.214 | 0.193 | 1.851 |
| tram | a tram | 18 | 0.505 | 0.505 | 0.295 | 0.15 | 1.000 | 0.500 | 0.667 | 0.948 |

**mAP@0.5 = 0.251**, mAP@0.5:0.95 = 0.107 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
