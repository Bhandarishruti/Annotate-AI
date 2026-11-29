# Potential of pre-labeling on the gold images (2-fold cross-validated cut-offs)

- final boxes (your labels): 118
- proposals accepted with one key (match a final box, IoU >= 0.5, same class): 66 (56% of boxes)
- boxes still drawn by hand: 52
- wrong / extra proposals to reject: 101

Measured manual time: 6.1 s per box (gold images). Assumed: accept 1.5 s, reject 1.0 s.

**Simulated time: manual 716 s -> assisted 516 s (28% saving).**

## Per class (net = time saved by accepting matches minus time lost rejecting wrong proposals)

| class | boxes | matched | wrong proposals | net | cut-off per fold |
|---|---|---|---|---|---|
| Bird | 77 | 27 | 75 | +48 s | 0.10 / 0.40 |
| Horse | 20 | 18 | 17 | +65 s | 0.10 / 0.60 |
| Dog | 18 | 18 | 3 | +79 s | 0.10 / 0.15 |
| Cat | 3 | 3 | 6 | +8 s | 0.20 / 0.10 |

Cut-offs are chosen on one half of the images and scored on the other half; 'off' = class not proposed. This is a simulation, not a measurement: it assumes the matched proposals are accepted unchanged.
