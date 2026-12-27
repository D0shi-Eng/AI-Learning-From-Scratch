<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/06-object-detection.md) · [Previous: Transfer learning](../08-computer-vision/05-transfer-learning.md) · [Next: Image segmentation](../08-computer-vision/07-segmentation.md)
<!-- /nav -->

# Object detection

## What you will learn

- The difference between classification and detection: what and where.
- The bounding box and the IoU measure.
- Non-maximum suppression (NMS), and the idea behind YOLO and similar models.

## The problem

Classification says "there is a cat in the image". But a self-driving car needs more: where exactly are the pedestrians? How many are there? And an automated store needs to know which product sits on which shelf. Detection answers both questions at once: what the object is, and where, for every object in the image.

## An everyday example

The "where's the dog?" game in children's books. The child does not just say "there is a dog", they put a finger on it. And if three children point at the same dog, we count it as one dog, not three. That is exactly what detection followed by NMS does.

## The idea in a picture

```mermaid
flowchart LR
    I["Image"] --> B["Convolutional network"]
    B --> C["Class head: what?"]
    B --> R["Box head: x0, y0, x1, y1"]
    C & R --> N["NMS: drop duplicate boxes"]
```

## Explanation

**The box and evaluation.** We describe an object's position with a bounding box: the top-left corner $(x_0, y_0)$ and the bottom-right $(x_1, y_1)$. To measure the quality of a predicted box we use IoU: the area of its intersection with the true box divided by the area of their union. It is 1 for a perfect match and 0 for no overlap. By convention a detection is correct if IoU exceeds 0.5 and the class is right.

**One object.** If every image holds one object, two heads on top of the convolutional network suffice: one classifies, and one predicts four numbers for the box, trained together with a sum of two losses: cross-entropy for the class and absolute error for the box. That is what we build on the synthetic shapes: a square, circle or triangle at a random position and size, with strong noise.

**Many objects.** Real detectors such as YOLO split the image into a grid of cells, and each cell predicts several boxes with a confidence and a class. The result is hundreds of boxes, many around the same object. This is where **NMS** comes in: sort boxes by confidence, take the top one, delete every box that overlaps it with IoU above a threshold, and repeat with the rest.

## Work it out by hand

A true box $(0, 0, 2, 2)$ and a predicted one $(1, 1, 3, 3)$. The intersection is the square from $(1,1)$ to $(2,2)$ with area 1. Each box has area 4, so the union is $4 + 4 - 1 = 7$. So IoU is $1/7 = 0.14$: shifting by half a box drops IoU a lot. And the measure does not change when the image is scaled, because numerator and denominator scale together.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from labs.shapes import KINDS, dataset, iou, nms

print("IoU of (0,0,2,2) and (1,1,3,3):", round(float(iou([0, 0, 2, 2], [1, 1, 3, 3])), 3))
candidates = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [60, 60, 90, 90], [11, 9, 49, 51]])
confidence = np.array([0.9, 0.75, 0.8, 0.6])
print("NMS keeps boxes:", nms(candidates, confidence, threshold=0.5))

images, labels, boxes, _ = dataset(3000, 32, seed=0, noise=0.6)
test_images, test_labels, test_boxes, _ = dataset(500, 32, seed=1, noise=0.6)
X, Y, B = torch.tensor(images), torch.tensor(labels), torch.tensor(boxes)

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        self.kind = nn.Linear(64 * 4 * 4, len(KINDS))
        self.box = nn.Linear(64 * 4 * 4, 4)
    def forward(self, x):
        h = self.body(x)
        return self.kind(h), torch.sigmoid(self.box(h))   # box in 0..1 relative to the image size

torch.manual_seed(0)
detector = Detector()
optimizer = torch.optim.Adam(detector.parameters(), 2e-3)
for epoch in range(8):
    shuffle = torch.randperm(len(X))
    for i in range(0, len(X), 64):
        j = shuffle[i:i + 64]
        kind, box = detector(X[j])
        loss = nn.functional.cross_entropy(kind, Y[j]) + 5 * nn.functional.l1_loss(box, B[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    kind, box = detector(torch.tensor(test_images))
overlap = iou(box.numpy(), test_boxes)
right_kind = kind.argmax(1).numpy() == test_labels
print("class accuracy above 85%:", right_kind.mean() > 0.85)
print("mean IoU above 0.7:", overlap.mean() > 0.7)
print("correct detections (right class and IoU > 0.5) above 85%:", (right_kind & (overlap > 0.5)).mean() > 0.85)
```

```text
IoU of (0,0,2,2) and (1,1,3,3): 0.143
NMS keeps boxes: [0, 2]
class accuracy above 85%: True
mean IoU above 0.7: True
correct detections (right class and IoU > 0.5) above 85%: True
```

NMS kept the highest-confidence box, removed the two that overlapped it, and kept the distant box. The small detector, after eight epochs on 3000 noisy images, classified 93% of test images correctly on our machine, with a mean IoU of 0.78, and 90% of detections were right in both class and position.

## Common mistakes

- **Mixing box formats.** Some libraries use (centre, width, height), others the two corners.
- **Boxes in pixels with a loss designed for values between 0 and 1.**
- **Forgetting NMS.** The detector draws several boxes around one object.
- **An NMS threshold that is too small.** It deletes real neighbouring objects, such as people in a crowd.
- **Evaluating with accuracy alone.** Detection needs IoU and mean average precision (mAP).

## Exercises

**1.** Compute the IoU of the boxes $(0, 0, 4, 4)$ and $(2, 0, 6, 4)$.

<details>
<summary>Solution</summary>

The intersection is $2 \times 4 = 8$, the union $16 + 16 - 8 = 24$, so IoU is $1/3$.

</details>

**2.** Convert the box with centre $(5, 5)$, width 4 and height 2 to the corner format.

<details>
<summary>Solution</summary>

$(5 - 2, 5 - 1, 5 + 2, 5 + 1) = (3, 4, 7, 6)$.

</details>

**3.** Why did we multiply the box loss by 5?

<details>
<summary>Solution</summary>

Because the box's absolute error between 0 and 1 is small compared with cross-entropy, so the weight balances the two tasks so the network does not ignore the box.

</details>

## Summary

- Detection: a class and a box for every object.
- IoU measures box agreement, and a correct detection is usually IoU > 0.5.
- NMS removes duplicate boxes around the same object.
- Our small detector: 93% class accuracy and 0.78 IoU on noisy images.

## References

1. Redmon et al. (2015), [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640)
2. Ren et al. (2015), [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497)
3. Lin et al. (2014), [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/06-object-detection.md) · [Previous: Transfer learning](../08-computer-vision/05-transfer-learning.md) · [Next: Image segmentation](../08-computer-vision/07-segmentation.md)
<!-- /nav -->
