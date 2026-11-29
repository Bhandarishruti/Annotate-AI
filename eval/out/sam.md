# SAM on COCO val2017 subset (150 instances, model: sam-vit-base)

| prompt | mean mask IoU |
|---|---|
| box (ground-truth box) | 0.789 |
| 1 click | 0.371 |
| 3 clicks | 0.763 |
| 5 clicks | 0.827 |

**NoC@85 = 5.28**, **NoC@90 = 6.81** clicks (cap 10; lower is better)

| category | n | box IoU | 1-click IoU | NoC@85 |
|---|---|---|---|---|
| bicycle | 21 | 0.616 | 0.415 | 8.81 |
| bus | 21 | 0.905 | 0.481 | 2.81 |
| car | 22 | 0.828 | 0.491 | 4.41 |
| motorcycle | 22 | 0.720 | 0.294 | 7.00 |
| person | 22 | 0.733 | 0.407 | 6.18 |
| stop sign | 21 | 0.903 | 0.259 | 2.10 |
| traffic light | 21 | 0.819 | 0.249 | 5.57 |
