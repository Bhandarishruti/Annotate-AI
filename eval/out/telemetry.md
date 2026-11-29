# Labeling effort: manual (gold) vs assisted

| | manual (gold) | assisted |
|---|---|---|
| images | 40 | 48 |
| boxes | 550 | 414 |
| median seconds per image | 50 | 64 |
| mean seconds per image | 83 | 98 |
| median seconds per box | 5.9 | 12.6 |

**Time per box (total time / total boxes): manual 6.1 s, assisted 11.4 s -> 1.9x SLOWER than manual.**

## Model proposals (assisted images)

- shown: 403
- accepted as proposed: 0 (0%)
- corrected, then accepted: 57 (14%)
- rejected: 31 (8%)
- boxes still drawn by hand on assisted images: 108
- SAM clicks: 788

## Where the final assisted boxes came from

| source | boxes |
|---|---|
| sam | 357 |
| model_edited | 55 |
| manual | 2 |

Caveat: gold and assisted images are different pictures (random stratified split), so compare time per box, not time per image. One annotator; timer counts active time only (20 s idle cut-off).
