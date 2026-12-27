# Three evaluation studies

[Project overview](../../README.md) · [Français](README.fr.md) · [Research inputs](../data.md)

## 1. TORSO-21 · M0 on held-out footage

**How can I avoid testing on almost the same scene the model saw during training?** I started with 8,894 real training images, 1,570 real test images and 5,000 randomly sampled simulation images. My initial selection had no validation set.

I compared real frames separately from simulated frames. For real footage, I linked two sequences if any pair of frames differed by at most 6 of 64 dHash bits. If A linked to B and B linked to C, all three stayed together. No flagged pair crossed the final split boundaries. This check cannot catch every similar scene.

In my first split, 40.1% of real training frames contained a robot, compared with 23.3% of test frames. I optimized both image counts and the fraction of frames containing each class. I reserved the two largest groups for training and penalized validation or test splits with fewer than five groups or a single group exceeding 35% of the split.

I kept the lowest-cost assignment across ten simulated annealing runs of 2,500 iterations. The cost fell from 2.655 to 0.1598. The public code can read the original assignment CSV when supplied. Its simplified optimizer does not reproduce every constraint of the research run.

| Split | Real | Simulated | Total |
| --- | ---: | ---: | ---: |
| Training | 7,382 | 5,000 | 12,382 |
| Validation | 1,543 | 0 | 1,543 |
| Test | 1,539 | 0 | 1,539 |

I centered a box on each annotated intersection, using 5% of the image width and height for its respective dimensions. For other classes I used the outermost annotated points. I trained YOLO26s at 640 × 640 pixels with a batch size of eight.

I fine-tuned YOLO26s from COCO weights on Google Colab. I stopped after 36 epochs and kept the checkpoint from epoch 26, which had the highest validation mAP50–95.

| Class | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Ball | 95.6% | 91.8% | 95.4% | 77.4% |
| Robot | 84.1% | 72.6% | 78.3% | 51.1% |
| Goalpost | 91.2% | 75.5% | 86.1% | 56.6% |
| L | 91.4% | 71.6% | 85.3% | 43.5% |
| T | 84.3% | 78.5% | 86.5% | 46.7% |
| X | 88.6% | 84.0% | 90.9% | 47.2% |

The ball had the highest AP50. For L intersections, AP dropped from 85.3% to 43.5% when averaged over overlap thresholds from 0.50 to 0.95. I did not train separate baselines without cleaning or simulation, so I cannot quantify either contribution in isolation.

## 2. Other matches · M0 and YOEO

Because I reassigned TORSO-21 frames, one model’s test images could have been in the other model’s training set. I sampled 1,500 frames from SPL, HULKs and the Open Research Challenge and retained 1,015. I removed proportionally more Challenge images because the external camera showed more objects to annotate.

I reviewed each frame in CVAT, correcting classes, box geometry and missing objects. I compared the three shared classes at confidence 0.25 and IoU 0.50 for precision and recall. AP used predictions down to confidence 0.001.

| Class | Model | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ball | M0 | 84.5% | 85.6% | 87.3% | 85.2% |
| Ball | YOEO | 59.8% | 63.0% | 64.6% | 47.3% |
| Robot | M0 | 87.1% | 78.4% | 82.7% | 77.8% |
| Robot | YOEO | 78.4% | 28.7% | 41.3% | 20.6% |
| Goalpost | M0 | 78.1% | 74.2% | 77.3% | 71.3% |
| Goalpost | YOEO | 62.3% | 22.7% | 29.5% | 13.3% |
| Mean | M0 | 83.3% | 79.4% | 82.4% | 78.1% |
| Mean | YOEO | 66.8% | 38.1% | 45.1% | 27.1% |

**Annotation bias.** Of 3,102 references, 2,373 retained M0’s class and coordinates within 0.01 pixel (76.5%). This may favor M0, especially at stricter IoU thresholds. The confidence threshold chosen for M0 may also represent a different trade-off for YOEO.

<details>
<summary>Additional breakdown by apparent ball size on SPL and HULKs</summary>

![Recall by size group](../figures/ball-recall.svg)

I normalized box area by image area and defined quartiles on 459 balls before removing 36 seen by external cameras. Q1 boxes occupied at most 0.42% of the image. Framing and occlusion also affect apparent size.

| Group | Balls | M0 | YOEO |
| --- | ---: | ---: | ---: |
| Q1 | 80 | 63 | 26 |
| Q2 | 114 | 95 | 65 |
| Q3 | 114 | 110 | 97 |
| Q4 | 115 | 112 | 101 |

</details>

## 3. Naova · Two robot cameras

After the course, I evaluated the images listed in the club’s annotation files. Visual inspection suggested that category 1 represents the ball. The files are dated April 2023. Their exact provenance remains unconfirmed. No filenames matched my TORSO-21 inventory, though renamed copies cannot be excluded.

I converted YCbCr frames to RGB. Upper frames measured 320 × 240 pixels and lower frames 160 × 120. CPU inference used target sizes of 640 for M0 and 416 for YOEO. At confidence 0.25, I counted at most one match per reference with IoU of at least 0.50.

| Camera | Model | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upper | M0 | 239 | 24 | 24 | 90.9% | 90.9% |
| Upper | YOEO | 237 | 36 | 26 | 86.8% | 90.1% |
| Lower | M0 | 1 041 | 67 | 17 | 94.0% | 98.4% |
| Lower | YOEO | 1 008 | 180 | 50 | 84.8% | 95.3% |

- **Upper** · 263 boxes and 12 empty entries. M0 proposed a ball in all 24 false-negative cases, with insufficient overlap. This happened in 25 of YOEO’s 26 false-negative cases.
- **Lower** · 1,058 boxes and 28 empty entries. M0 returned no ball in 2 of its 17 false-negative cases, compared with 34 of 50 for YOEO.
- **Label audit** · I clipped 15 reference boxes to the frame for scoring. I treated 40 empty entries as negatives. M0 detected a ball in 2 of them and YOEO in 5. Missing or misplaced labels can penalize both models.

Camera angles and scenes vary, so the results cannot isolate the effect of resolution. This evaluation covers listed images only and does not measure Booster K1 latency. Only aggregate results are published.
