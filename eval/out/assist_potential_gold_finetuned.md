# Potential of pre-labeling on the gold images (2-fold cross-validated cut-offs)

- final boxes (your labels): 550
- proposals accepted with one key (match a final box, IoU >= 0.5, same class): 179 (33% of boxes)
- boxes still drawn by hand: 371
- wrong / extra proposals to reject: 298

Measured manual time: 6.1 s per box (gold images). Assumed: accept 1.5 s, reject 1.0 s.

**Simulated time: manual 3338 s -> assisted 2818 s (16% saving).**

## Per class (net = time saved by accepting matches minus time lost rejecting wrong proposals)

| class | boxes | matched | wrong proposals | net | cut-off per fold |
|---|---|---|---|---|---|
| bicycle | 65 | 1 | 21 | -16 s | off / 0.20 |
| car | 79 | 52 | 60 | +178 s | 0.25 / 0.25 |
| cargo_bike | 20 | 16 | 15 | +58 s | 0.20 / 0.15 |
| e_scooter | 18 | 0 | 0 | +0 s | off / off |
| person | 225 | 81 | 148 | +222 s | 0.30 / 0.35 |
| traffic_light | 27 | 1 | 11 | -6 s | 0.25 / 0.80 |
| traffic_sign | 98 | 18 | 43 | +39 s | 0.45 / 0.40 |
| tram | 18 | 10 | 0 | +46 s | 0.10 / 0.10 |

Cut-offs are chosen on one half of the images and scored on the other half; 'off' = class not proposed. This is a simulation, not a measurement: it assumes the matched proposals are accepted unchanged.
