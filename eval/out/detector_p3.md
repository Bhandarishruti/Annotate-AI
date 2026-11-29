# Detector vs gold (53 images, 414 boxes), tag: p3

| class | prompt | GT boxes | AP@0.3 | AP@0.5 | AP@0.5:0.95 | best thr | P | R | F1 | gold/model box area |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | a bicycle with wheels and handlebars | 18 | 0.018 | 0.008 | 0.002 | 0.15 | 0.025 | 0.222 | 0.045 | 0.688 |
| car | a car | 68 | 0.255 | 0.164 | 0.067 | 0.2 | 0.231 | 0.500 | 0.316 | 0.941 |
| cargo_bike | a cargo bike | 24 | 0.421 | 0.240 | 0.110 | 0.225 | 0.500 | 0.458 | 0.478 | 1.139 |
| e_scooter | a rental e-scooter | 16 | 0.046 | 0.029 | 0.020 | 0.175 | 0.061 | 0.375 | 0.104 | 1.000 |
| person | a pedestrian | 216 | 0.224 | 0.153 | 0.072 | 0.15 | 0.238 | 0.310 | 0.270 | 0.834 |
| traffic_light | a traffic light on a pole | 8 | 0.057 | 0.050 | 0.029 | 0.2 | 0.059 | 0.500 | 0.105 | 1.000 |
| traffic_sign | a round or triangular road sign | 54 | 0.136 | 0.059 | 0.022 | 0.175 | 0.124 | 0.259 | 0.168 | 1.750 |
| tram | a tram | 10 | 0.642 | 0.495 | 0.177 | 0.275 | 0.409 | 0.900 | 0.563 | 1.465 |

**mAP@0.5 = 0.150**, mAP@0.5:0.95 = 0.062 (classes with at least one GT box)

Best thr = score threshold with the highest F1 at IoU 0.5 (use it as the per-class cut-off in the app).
AP@0.3 is more forgiving about box tightness. 'gold/model box area' ~ 1 means the same box style; > 1 means your hand-drawn gold boxes are looser than the model's boxes.
