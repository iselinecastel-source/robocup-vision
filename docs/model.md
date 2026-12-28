# M0 · YOLO26s for humanoid robot soccer

**Author** · Iseline Castel, ÉTS Montréal, Naova Vision Team

M0 is a YOLO26s detector fine-tuned from Ultralytics COCO weights for six classes: ball, robot, goalpost and L, T and X field intersections. The release contains the original selected checkpoint from epoch 26 of the SYS819 project.

- [Download M0.pt](https://github.com/iselinecastel-source/robocup-vision/releases/download/m0-v1/M0.pt) (60.2 MB)
- [Run on a local image folder](../README.md#run-m0-on-your-own-images)
- [Training and data preparation](data.md)
- [Results and evaluation protocol](experiments/README.md)
- [AGPL-3.0 license](../LICENSE) · [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) · [TORSO-21](https://github.com/bit-bots/TORSO_21_dataset)

## Training and evaluation

I trained M0 with Ultralytics 8.4.218 on 12,382 TORSO-21 images at 640 × 640 pixels, with a batch size of eight. TORSO-21 combines real robot footage and simulation. I kept related sequences together when assigning splits and used simulated images only in training. The held-out test contains 1,539 real images. M0 scored 87.1% mAP50 and 53.7% mAP50–95 across the six classes.

M0 has not been validated for real-time operation on the Booster K1. Detection quality depends on camera viewpoint and image conditions. The folder tool uses a confidence threshold of 0.25 and visualizes predictions. Measuring precision and recall on a new set requires reference annotations.

The SHA-256 of `M0.pt` is `888cf92b9bdfa9bd79a1c6191b3dafb80bf3687ad9cc35b9ab534c872830e271`.
