# Zero-shot AI assistance across image domains

Test images are labeled completely by hand (no model help). The detector sees only the label names and optional AI prompts typed in the app; nothing is tuned per domain.

| project | labels | test images | boxes | detector | mAP@0.5 | mAP@0.3 |
|---|---|---|---|---|---|---|
| German urban mobility (case study) | 8 | 40 | 550 | zero-shot | 0.334 | 0.565 |
| Animals | 4 | 54 | 145 | zero-shot | 0.634 | 0.891 |
| Kitchen | 6 | 25 | 83 | zero-shot | 0.806 | 0.874 |

## Per label

| project | label | prompt used | boxes | AP@0.5 | AP@0.3 |
|---|---|---|---|---|---|
| German urban mobility (case study) | person | "a pedestrian" | 225 | 0.19 | 0.39 |
| German urban mobility (case study) | bicycle | "a bicycle" | 65 | 0.30 | 0.59 |
| German urban mobility (case study) | cargo_bike | "a cargo bike" | 20 | 0.75 | 0.77 |
| German urban mobility (case study) | e_scooter | "an electric scooter" | 18 | 0.18 | 0.37 |
| German urban mobility (case study) | car | "a car" | 79 | 0.57 | 0.77 |
| German urban mobility (case study) | tram | "a tram" | 18 | 0.43 | 0.88 |
| German urban mobility (case study) | traffic_sign | "a traffic sign" | 98 | 0.17 | 0.34 |
| German urban mobility (case study) | traffic_light | "a traffic light" | 27 | 0.09 | 0.42 |
| Animals | Bird | "a bird" | 77 | 0.24 | 0.66 |
| Animals | Horse | "Horse" | 27 | 0.64 | 0.92 |
| Animals | Dog | "Dog" | 23 | 0.77 | 0.99 |
| Animals | Cat | "Cat" | 18 | 0.88 | 1.00 |
| Kitchen | Apple | "Apple" | 23 | 0.88 | 0.88 |
| Kitchen | Banana | "Banana" | 14 | 0.81 | 0.88 |
| Kitchen | Orange | "Orange" | 20 | 0.88 | 0.99 |
| Kitchen | Cup | "Cup" | 7 | 0.45 | 0.52 |
| Kitchen | Bottle | "Bottle" | 9 | 0.82 | 0.98 |
| Kitchen | Pizza | "Pizza" | 10 | 0.99 | 0.99 |
