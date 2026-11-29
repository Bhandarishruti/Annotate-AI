# Potential of pre-labeling on the assisted images

- final boxes (your labels): 405
- proposals that match a final box (IoU >= 0.5, same class): 92 (23% of boxes could be accepted with one key)
- boxes the model missed or got wrong: 313
- wrong / extra proposals to reject: 508
- thresholds: per-class best F1 from detector_eval

Measured manual time: 6.3 s per box (gold images). Assumed: accept 1.5 s, reject 1.0 s.

**Simulated time: manual 2565 s -> assisted 2628 s (-2% saving).**

## Per class (net = time saved by accepting matches minus time lost rejecting wrong proposals)

| class | final boxes | matched | wrong proposals | net |
|---|---|---|---|---|
| bicycle | 18 | 3 | 95 | -81 s |
| car | 65 | 7 | 60 | -26 s |
| cargo_bike | 24 | 2 | 8 | +2 s |
| e_scooter | 16 | 0 | 32 | -32 s |
| person | 215 | 57 | 153 | +122 s |
| traffic_light | 7 | 3 | 30 | -16 s |
| traffic_sign | 50 | 13 | 119 | -56 s |
| tram | 10 | 7 | 11 | +23 s |

**Only proposing the classes with a positive net (cargo_bike, person, tram): 2565 s -> 2418 s (6% saving).**

This is a simulation, not a measurement: it assumes the matched proposals are accepted unchanged.
