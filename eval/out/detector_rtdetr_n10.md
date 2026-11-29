# Detector vs gold (40 images, 550 boxes), tag: rtdetr_n10

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.031 | 0.006 | 0.001 | 0.2 | 0.039 | 0.092 | 0.055 | 0.982 |
| car | a car | 79 | 0.440 | 0.399 | 0.153 | 0.2 | 0.805 | 0.418 | 0.550 | 1.037 |
| cargo_bike | a cargo bike | 20 | 0.429 | 0.375 | 0.156 | 0.425 | 0.351 | 0.650 | 0.456 | 1.074 |
| e_scooter | an electric scooter | 18 | 0.000 | 0.000 | 0.000 | 0.075 | 0.007 | 0.056 | 0.012 | 1.168 |
| person | a pedestrian | 225 | 0.460 | 0.243 | 0.065 | 0.4 | 0.464 | 0.311 | 0.372 | 0.807 |
| traffic_light | a traffic light | 27 | 0.000 | 0.000 | 0.000 | 0.05 | 0.000 | 0.000 | 0.000 | 0.390 |
| traffic_sign | a traffic sign | 98 | 0.081 | 0.021 | 0.009 | 0.3 | 0.114 | 0.092 | 0.102 | 2.083 |
| tram | a tram | 18 | 0.490 | 0.490 | 0.266 | 0.225 | 0.750 | 0.500 | 0.600 | 0.932 |

**mAP@0.5 = 0.192**, mAP@0.5:0.95 = 0.081 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
