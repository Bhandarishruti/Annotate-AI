# Potential of pre-labeling on the gold images (2-fold cross-validated cut-offs)

- final boxes (your labels): 118
- proposals accepted with one key (match a final box, IoU >= 0.5, same class): 70 (59% of boxes)
- boxes still drawn by hand: 48
- wrong / extra proposals to reject: 105

Measured manual time: 6.1 s per box (gold images). Assumed: accept 1.5 s, reject 1.0 s.

**Simulated time: manual 716 s -> assisted 501 s (30% saving).**

## Per class (net = time saved by accepting matches minus time lost rejecting wrong proposals)

| class | boxes | matched | wrong proposals | net | cut-off per fold |
|---|---|---|---|---|---|
| Bird | 77 | 31 | 92 | +50 s | 0.15 / 0.55 |
| Horse | 20 | 18 | 3 | +79 s | 0.75 / 0.75 |
| Dog | 18 | 18 | 3 | +79 s | 0.15 / 0.25 |
| Cat | 3 | 3 | 7 | +7 s | 0.15 / 0.10 |

Cut-offs are chosen on one half of the images and scored on the other half; 'off' = class not proposed. This is a simulation, not a measurement: it assumes the matched proposals are accepted unchanged.
