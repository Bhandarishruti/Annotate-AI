# Detector vs gold (53 images, 414 boxes), tag: p1

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle | 18 | 0.054 | 0.042 | 0.016 | 0.6 | 0.500 | 0.056 | 0.100 | 0.688 |
| car | a car | 68 | 0.259 | 0.168 | 0.069 | 0.2 | 0.231 | 0.500 | 0.316 | 0.941 |
| cargo_bike | a cargo bike | 24 | 0.272 | 0.110 | 0.045 | 0.225 | 0.300 | 0.250 | 0.273 | 1.301 |
| e_scooter | a stand-up electric kick scooter | 16 | 0.042 | 0.014 | 0.009 | 0.225 | 0.044 | 0.125 | 0.066 | 1.024 |
| person | a pedestrian | 216 | 0.229 | 0.158 | 0.074 | 0.15 | 0.246 | 0.315 | 0.276 | 0.829 |
| traffic_light | a traffic signal | 8 | 0.092 | 0.087 | 0.057 | 0.4 | 0.115 | 0.375 | 0.176 | 1.000 |
| traffic_sign | a traffic sign | 54 | 0.086 | 0.047 | 0.017 | 0.2 | 0.103 | 0.296 | 0.153 | 1.320 |
| tram | a tram | 10 | 0.642 | 0.495 | 0.177 | 0.275 | 0.409 | 0.900 | 0.563 | 1.465 |

**mAP@0.5 = 0.140**, mAP@0.5:0.95 = 0.058 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
