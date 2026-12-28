# Improving object detection for humanoid robot soccer

**Iseline Castel** · École de technologie supérieure, Montréal · SYS819 Deep Learning · Naova Vision Team

*English edition prepared from the French final project report. The experimental tables, methods and conclusions are retained in a shorter format for publication.*

[Full English report (PDF)](report-en.pdf) · [French final report](rapport-final-fr.pdf) · [Code and demo](../../README.md) · [Detailed experiments](../experiments/README.md)

## Abstract

I trained a YOLO26s detector, M0, to recognize the ball, robots, goalposts and three types of field-line intersection for Naova, the ÉTS humanoid robot soccer team. I audited TORSO-21 and found 316 pairs of visually similar real images crossing its original training and test sets. I grouped related sequences before assigning complete groups to training, validation and test. M0 reached 87.1% mAP50 and 53.7% mAP50–95 on 1,539 held-out real images. In a separate comparison on 1,015 images from other matches, M0 achieved 79.4% macro recall for the three classes shared with YOEO, which achieved 38.1%. I reviewed M0 preannotations in CVAT to build that reference set. The resulting labels can favor M0, and a deployment test on the Booster K1 remains necessary.

## 1. Motivation

Naova develops and programs humanoid robots for the RoboCup soccer competition. A player deciding whether to pass needs to locate the ball, teammates and opponents. Vision mistakes can affect those decisions. For example, a robot can interpret a person entering the field to help a fallen player as another robot.

Naova operates NAO V6 robots and has started transitioning to the Booster K1. The club uses the manufacturer’s detector on the K1. We did not have its weights for further training on our own images. An independently trained detector gives the team a starting point for adapting its vision system as new data become available.

I joined the vision team at the beginning of the fall semester. My background was in mechanics, robotics and automation, and this project was my introduction to computer vision and neural networks. I originally planned to compare supervised and semi-supervised learning. Auditing and organizing the data required more time than expected, so I limited training to the supervised experiment and focused on how to evaluate it.

## 2. Detection and data quality

A convolutional neural network learns visual features by applying filters across images. Early layers can respond to edges and color changes. Later layers combine those responses into representations useful for recognizing objects. YOLO predicts bounding boxes, classes and confidence scores in one forward pass. YOEO, developed by Hamburg Bit-Bots, combines object detection and segmentation. Its TORSO-21 training made it relevant for comparison with M0. The comparison used the three classes both models predict: ball, robot and goalpost.

Training adjusts the model weights, validation helps select the checkpoint, and a separate test measures performance on held-out examples. Consecutive video frames can be nearly identical. Assigning them independently can place a scene in both training and test, inflating the apparent ability to generalize. A difference hash (dHash) converts an image to grayscale, resizes it and compares the intensities of neighboring pixels. The number of differing bits between two hashes is their Hamming distance.

## 3. Method

### Training data and annotation audit

I chose TORSO-21 because its real and simulated images use consistent annotations for the six classes. The real selection contained 8,894 original training images and 1,570 original test images. I randomly selected another 5,000 images from the simulation training collection. All simulated images were assigned to training. The validation and test sets consisted of real images.

| Initial source | Images |
| --- | ---: |
| Real, original train | 8,894 |
| Real, original test | 1,570 |
| Simulation, selected from train | 5,000 |
| Total | 15,464 |

I checked file integrity, the correspondence between images and annotations, and the coordinates of the boxes. For balls, robots and goalposts, I converted the annotated extrema into bounding boxes. Field intersections were supplied as points. I centered a box on each point with width and height equal to 5% of the respective image dimensions. The audit clipped 3,834 boxes to the image boundaries and excluded 10 invalid annotations. The export contained 115,043 labeled objects.

### Grouping related frames

SHA-256 found no exact duplicates. At a maximum Hamming distance of 6 across 64 dHash bits, I found 1,333 candidate pairs among the 10,464 real frames. Of these, 316 crossed the original training and test boundary.

I grouped real images by their sequence identifiers and then joined sequences linked by a similar pair. The links are transitive. If sequence A links to B and B links to C, all three are assigned together. This retains useful variation while keeping related frames out of separate sets.

I wanted to approach the intended image counts and keep each class reasonably represented. The first attempt put 57.1% of the test set in a single group. Robots appeared in 40.1% of real training images and only 23.3% of test images. I reserved the two largest groups for training and penalized candidate validation or test assignments with fewer than five groups or a single group exceeding 35% of the split. I compared candidate assignments with a cost function through simulated annealing and retained the lowest-cost result. The public reproduction workflow uses that saved assignment.

| Final split | Real images | Simulated images | Total |
| --- | ---: | ---: | ---: |
| Training | 7,382 | 5,000 | 12,382 |
| Validation | 1,543 | 0 | 1,543 |
| Test | 1,539 | 0 | 1,539 |

The largest test group accounted for 26.4% of test images in the final assignment. I checked that all 35 groups stayed within one split and that no pair detected by the dHash criterion crossed the split boundaries.

### Model selection and training

The manufacturer’s model on the Booster K1 was reported to use YOLOv8n. On the Ultralytics COCO benchmark, YOLOv8n achieved 37.3% mAP50–95 at 9.54 ms per image on CPU, while YOLO26s achieved 48.6% at 15.83 ms. These timings apply to the benchmark hardware. I chose YOLO26s for the higher benchmark accuracy and planned to check the speed on the robot separately.

I started with YOLO26s weights pretrained on COCO. In an initial prediction on a TORSO-21 image, the original detector recognized the ball and labeled a humanoid robot as a person. COCO has a person class and a sports ball class. Fine-tuning adapted the detector to the six labels used in the project.

I trained on Colab using 640 × 640 inputs, batches of eight images and the optimizer selected by Ultralytics (MuSGD). I extracted the data on the Colab virtual machine to avoid repeatedly reading images from Drive. The Ultralytics augmentation pipeline modified the appearance and geometry of images. Mosaic combined parts of several annotated images. I planned for up to 100 epochs and stopped after 36, retaining the checkpoint from epoch 26 because it gave the best validation mAP50–95.

### Data for the comparison with YOEO

Both detectors had used TORSO-21. Since I had reassigned the original splits, evaluating both on either model’s existing test set could expose one model to scenes it had seen during training. I sampled images from other matches and reviewed them in CVAT.

| Source | Selected | Retained |
| --- | ---: | ---: |
| SPL | 625 | 625 |
| HULKs | 625 | 344 |
| Open Research Challenge | 250 | 46 |
| Total | 1,500 | 1,015 |

I retained proportionally fewer Challenge images because their external camera view showed more objects and required more annotation time. I used M0’s predictions as a starting point in CVAT. I reviewed every retained image, corrected classes and box geometry, removed mistaken detections and added missing objects. Where robots overlapped slightly I annotated them separately. When one was largely hidden behind another, I used a single box.

### Metrics and software

A detection is matched to a reference through its class and intersection over union (IoU), the ratio of intersection area to union area. Precision measures the proportion of predictions matched to references. Recall measures the proportion of references matched by predictions. AP summarizes precision and recall for one class across confidence levels. mAP50 averages AP across classes at IoU 0.50, and mAP50–95 averages over IoU thresholds from 0.50 through 0.95. I used confidence 0.25 and minimum IoU 0.50 for the operating-point comparisons. The AP calculation used predictions from confidence 0.001.

I consolidated the scripts into one Python project with a Tkinter interface. The tools audit the data, reuse computed image fingerprints, prepare YOLO labels and generate HTML reports. The full training and test workflows can run in Colab.

## 4. Results and discussion

### Held-out TORSO-21 test

| Class | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Ball | 95.6% | 91.8% | 95.4% | 77.4% |
| Robot | 84.1% | 72.6% | 78.3% | 51.1% |
| Goalpost | 91.2% | 75.5% | 86.1% | 56.6% |
| L intersection | 91.4% | 71.6% | 85.3% | 43.5% |
| T intersection | 84.3% | 78.5% | 86.5% | 46.7% |
| X intersection | 88.6% | 84.0% | 90.9% | 47.2% |
| Mean | 89.2% | 79.0% | 87.1% | 53.7% |

The ball showed the best AP at all reported IoU thresholds. Robot recall of 72.6% means that just over a quarter of annotated robots were missed at the selected operating point. For L intersections, AP drops from 85.3% at IoU 0.50 to 43.5% across the stricter thresholds. Because the reference boxes for intersections are centered on points, small shifts can reduce IoU substantially. For robot localization I would also report the distance in pixels between predicted centers and annotated points.

### Comparison on other matches

| Class | M0 precision | YOEO precision | M0 recall | YOEO recall | M0 AP50 | YOEO AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ball | 84.5% | 59.8% | 85.6% | 63.0% | 87.3% | 64.6% |
| Robot | 87.1% | 78.4% | 78.4% | 28.7% | 82.7% | 41.3% |
| Goalpost | 78.1% | 62.3% | 74.2% | 22.7% | 77.3% | 29.5% |
| Mean | 83.3% | 66.8% | 79.4% | 38.1% | 82.4% | 45.1% |

The confusion matrices showed that missing reference objects account for much of the recall difference. The aggregate results also conceal variation across sources.

| Source | M0 precision | M0 recall | YOEO precision | YOEO recall |
| --- | ---: | ---: | ---: | ---: |
| SPL | 86.2% | 81.3% | 76.4% | 46.2% |
| HULKs | 90.9% | 79.9% | 80.1% | 35.0% |
| Challenge | 59.0% | 60.6% | 7.5% | 1.5% |

The SPL and HULKs images are closest to Naova’s use case because they come from onboard cameras. The external Challenge camera sees most of the field and the ball can occupy very few pixels. M0 detected 13 of the 36 annotated balls in that source and YOEO detected zero. The test included 46 Challenge images, so the estimate is sensitive to the selected scenes.

To isolate the analysis to onboard views, I measured each ball’s bounding-box area as a share of the image area. I defined quartiles on all 459 annotated balls and then excluded the 36 Challenge examples without changing the boundaries. Among the 80 smallest balls remaining, M0 recovered 63 and YOEO 26. Among the 115 largest, M0 recovered 112 and YOEO 101. Apparent size depends on framing and occlusion as well as distance.

![Recall by apparent ball size on SPL and HULKs](../figures/ball-recall.svg)

### Limitations

Of 3,102 reference boxes, 2,373 kept M0’s predicted class and coordinates within 0.01 pixel. That represents 76.5% of the reference boxes. The preannotation procedure can favor M0, especially at stricter IoU thresholds. I would annotate a fresh evaluation set without seeing either model’s predictions before drawing a stronger conclusion. Confidence 0.25 was selected from M0 on six classes. It may represent a different precision–recall trade-off for YOEO.

I did not train an ablation on the original split or on real images alone. The tests therefore cannot quantify the separate effects of cleaning and simulated data. I also did not benchmark inference on the Booster K1 or compare M0 directly with its manufacturer’s model.

## 5. Conclusion and future work

The project produced a six-class detector and a workflow that Naova can use to prepare and evaluate new data. Building the dataset took more time than training. Examining individual detections, breaking down recall by ball size and separating results by source taught me to look beyond aggregate metrics.

I would start a similar project with one dataset and prepare independent evaluation data earlier. For Naova, the next steps are a comparison with the manufacturer’s model on the same images and an inference speed measurement on the Booster K1. If those tests are satisfactory, I would evaluate it on the club’s training field. A person class could help address confusion between people and robots. Semi-supervised learning could make use of unlabeled match video, and segmentation could help trace the field lines.

I thank the Naova vision team for its support.

## References and resources

- [TORSO-21 dataset and citation](https://github.com/bit-bots/TORSO_21_dataset)
- [Hamburg Bit-Bots YOEO](https://github.com/bit-bots/YOEO)
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [RoboCup datasets, including the SPL resources](https://robocup.org/robocup_datasets)
- [HULKs robot soccer image dataset](https://github.com/HULKs/nao-image-segmentation-dataset)
- [CVAT rectangle annotation documentation](https://docs.cvat.ai/docs/annotation/manual-annotation/shapes/annotation-with-rectangles/)
- [Original report and complete bibliography](rapport-final-fr.pdf)
