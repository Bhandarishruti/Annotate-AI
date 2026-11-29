# Detector vs gold (40 images, 550 boxes), tag: rtdetr_n48

| class | prompt | GT boxes | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.079 | 0.017 | 0.2 | 0.211 | 0.231 | 0.221 |
| car | a car | 79 | 0.530 | 0.193 | 0.275 | 0.505 | 0.646 | 0.567 |
| cargo_bike | a cargo bike | 20 | 0.670 | 0.314 | 0.175 | 0.531 | 0.850 | 0.654 |
| e_scooter | an electric scooter | 18 | 0.001 | 0.000 | 0.075 | 0.011 | 0.056 | 0.019 |
| person | a pedestrian | 225 | 0.276 | 0.073 | 0.325 | 0.371 | 0.378 | 0.374 |
| traffic_light | a traffic light | 27 | 0.065 | 0.023 | 0.15 | 0.143 | 0.148 | 0.145 |
| traffic_sign | a traffic sign | 98 | 0.145 | 0.039 | 0.35 | 0.284 | 0.255 | 0.269 |
| tram | a tram | 18 | 0.554 | 0.285 | 0.1 | 1.000 | 0.556 | 0.714 |

**mAP@0.5 = 0.290**, mAP@0.5:0.95 = 0.118 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
