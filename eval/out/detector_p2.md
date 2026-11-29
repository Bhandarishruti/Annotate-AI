# Detector vs gold (53 images, 414 boxes), tag: p2

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bike | 18 | 0.032 | 0.019 | 0.007 | 0.35 | 0.051 | 0.167 | 0.078 | 0.688 |
| car | a car | 68 | 0.259 | 0.167 | 0.069 | 0.2 | 0.231 | 0.500 | 0.316 | 0.941 |
| cargo_bike | a cargo bike | 24 | 0.297 | 0.107 | 0.043 | 0.225 | 0.333 | 0.208 | 0.256 | 1.463 |
| e_scooter | a scooter | 16 | 0.023 | 0.007 | 0.003 | 0.075 | 0.027 | 0.250 | 0.048 | 1.196 |
| person | a pedestrian | 216 | 0.230 | 0.159 | 0.074 | 0.15 | 0.245 | 0.315 | 0.276 | 0.829 |
| traffic_light | a pedestrian traffic light | 8 | 0.091 | 0.086 | 0.058 | 0.3 | 0.100 | 0.500 | 0.167 | 0.936 |
| traffic_sign | a road sign | 54 | 0.094 | 0.050 | 0.019 | 0.225 | 0.112 | 0.296 | 0.162 | 1.329 |
| tram | a tram | 10 | 0.642 | 0.495 | 0.177 | 0.275 | 0.409 | 0.900 | 0.563 | 1.465 |

**mAP@0.5 = 0.136**, mAP@0.5:0.95 = 0.056 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
