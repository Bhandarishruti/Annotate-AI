# Detector vs gold (40 images, 550 boxes), tag: default

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 65 | 0.588 | 0.297 | 0.075 | 0.275 | 0.389 | 0.538 | 0.452 | 0.922 |
| car | a car | 79 | 0.774 | 0.574 | 0.190 | 0.275 | 0.600 | 0.532 | 0.564 | 1.056 |
| cargo_bike | a cargo bike | 20 | 0.773 | 0.747 | 0.286 | 0.3 | 0.929 | 0.650 | 0.765 | 1.104 |
| e_scooter | an electric scooter | 18 | 0.370 | 0.175 | 0.062 | 0.3 | 0.400 | 0.222 | 0.286 | 0.667 |
| person | a pedestrian | 225 | 0.388 | 0.186 | 0.051 | 0.175 | 0.354 | 0.276 | 0.310 | 0.915 |
| traffic_light | a traffic light | 27 | 0.416 | 0.088 | 0.023 | 0.375 | 0.250 | 0.185 | 0.213 | 1.837 |
| traffic_sign | a traffic sign | 98 | 0.337 | 0.173 | 0.075 | 0.225 | 0.272 | 0.347 | 0.305 | 1.715 |
| tram | a tram | 18 | 0.878 | 0.429 | 0.115 | 0.35 | 0.643 | 0.500 | 0.563 | 1.276 |

**mAP@0.5 = 0.334**, mAP@0.5:0.95 = 0.110 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
