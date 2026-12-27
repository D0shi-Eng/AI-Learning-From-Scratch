<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/07-segmentation.md) · [Previous: Object detection](../08-computer-vision/06-object-detection.md) · [Next: Vision Transformers](../08-computer-vision/08-vision-transformers.md)
<!-- /nav -->

# Image segmentation

## What you will learn

- Segmentation: classifying every pixel.
- The U-Net architecture: downsampling then upsampling with skip connections.
- Why pixel accuracy misleads, and IoU and Dice are more honest.

## The problem

A box is not always enough. A doctor needs the tumour's exact boundary to compute its volume, and a background-removal app needs to know which pixel belongs to the person. Here we need a map the size of the image itself, saying for every pixel which object it belongs to.

## An everyday example

A colouring book: the artist does not put a box around the apple; they colour every point inside its outline red and leave the outside. The network colours every pixel with its class.

## The idea in a picture

```mermaid
flowchart LR
    I["1 × 32 × 32"] --> D1["conv: 16 × 32 × 32"]
    D1 -->|"pool"| D2["32 × 16 × 16: wider context"]
    D2 -->|"upsample"| U["16 × 32 × 32"]
    D1 -->|"skip: fine detail"| C["concat: 32 × 32 × 32"]
    U --> C
    C --> O["mask 1 × 32 × 32"]
```

## Explanation

**Down and up.** Pooling gives wider context but loses spatial precision: after two poolings, each cell stands for 4 × 4 pixels. Segmentation needs an answer per pixel. U-Net solves this: one half goes down with pooling to understand context, and one half goes up with upsampling (transposed convolution) to restore the original size.

**Skip connections.** Upsampling alone gives blurry boundaries, because the detail was lost on the way down. The fix is to copy the maps of the downward layers and concatenate them with the upward ones of the same size. The upward layer takes "what" from the deep path, and "where exactly" from the skip connection. We output one number per pixel, trained with binary cross-entropy against the true mask.

**Evaluation.** Pixel accuracy, the share of correct pixels, misleads: if the shape covers 10% of the image, a model saying "background" for every pixel gets 90%. Mask IoU computes intersection over union between predicted and true pixels. Dice is close to it: $2|A \cap B| / (|A| + |B|)$.

**The comparison.** Do we need a network at all? The shape is brighter than the background, so why not take every pixel brighter than 0.5? With strong noise, many background pixels cross the threshold. The network looks at neighbours, so it knows a lone bright pixel in the background is noise.

## Work it out by hand

A true mask of 100 pixels, and a predicted one of 90 pixels, 80 of them correct. The intersection is 80, the union $100 + 90 - 80 = 110$, so IoU is 0.73 and Dice is $2 \times 80 / 190 = 0.84$. The image is 32 × 32 = 1024 pixels with $20 + 10 = 30$ wrong, so pixel accuracy is $994 / 1024 = 97\%$: a figure that looks excellent for an average mask.

## Try it in code

```python
import torch
from torch import nn
from labs.shapes import dataset

images, _, _, masks = dataset(3000, 32, seed=0, noise=0.6)
test_images, _, _, test_masks = dataset(500, 32, seed=1, noise=0.6)
X, M = torch.tensor(images), torch.tensor(masks).unsqueeze(1)
truth = torch.tensor(test_masks) > 0

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.down2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.out = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))
    def forward(self, x):
        fine = self.down1(x)
        coarse = self.down2(fine)
        return self.out(torch.cat([fine, self.up(coarse)], dim=1))   # the skip connection

def scores(predicted):
    inter = (predicted & truth).sum((1, 2)).float()
    union = (predicted | truth).sum((1, 2)).float()
    return (inter / union).mean().item(), (predicted == truth).float().mean().item()

torch.manual_seed(0)
unet = UNet()
optimizer = torch.optim.Adam(unet.parameters(), 2e-3)
for epoch in range(3):
    shuffle = torch.randperm(len(X))
    for i in range(0, len(X), 64):
        j = shuffle[i:i + 64]
        loss = nn.functional.binary_cross_entropy_with_logits(unet(X[j]), M[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    network_iou, network_pixels = scores(unet(torch.tensor(test_images))[:, 0] > 0)
threshold_iou, threshold_pixels = scores(torch.tensor(test_images[:, 0]) > 0.5)
empty_iou, empty_pixels = scores(torch.zeros_like(truth))
print(f"U-Net: {sum(p.numel() for p in unet.parameters())} weights; IoU above 0.8: {network_iou > 0.8}; pixel accuracy above 95%: {network_pixels > 0.95}")
print(f"threshold at 0.5: IoU below 0.5: {threshold_iou < 0.5}")
print(f"all background: IoU {empty_iou:.1f}, pixel accuracy {empty_pixels:.0%}")
```

```text
U-Net: 11505 weights; IoU above 0.8: True; pixel accuracy above 95%: True
threshold at 0.5: IoU below 0.5: True
all background: IoU 0.0, pixel accuracy 88%
```

The "all background" mask got high pixel accuracy and zero IoU: that is why pixel accuracy is not trusted. The simple threshold failed under noise, with an IoU of 0.30 on our machine. The small U-Net, with 11,505 weights and only three epochs, reached an IoU of 0.90.

## Common mistakes

- **Judging by pixel accuracy.** The background dominates the count.
- **Removing the skip connections.** Boundaries turn blurry.
- **Mismatched sizes at concatenation.** An odd-width image loses a pixel when pooled and does not get it back when upsampled.
- **Resizing a mask with linear interpolation.** It creates values between classes; use nearest neighbour.
- **Imbalanced classes with no loss weighting.** Small objects get ignored.

## Exercises

**1.** Compute Dice for two masks: true 50 pixels, predicted 50, intersection 40.

<details>
<summary>Solution</summary>

$2 \times 40 / 100 = 0.8$, and IoU is $40 / 60 = 0.67$.

</details>

**2.** What is the output size of `ConvTranspose2d(32, 16, 2, stride=2)` for a 32 × 16 × 16 input?

<details>
<summary>Solution</summary>

16 × 32 × 32: it doubles height and width.

</details>

**3.** Why does a simple threshold fail under noise while the network succeeds?

<details>
<summary>Solution</summary>

The threshold judges each pixel alone, while the network sees the neighbours, so it knows an isolated bright pixel is noise and a shape is a connected region.

</details>

## Summary

- Segmentation classifies every pixel.
- U-Net: down for context, up for size, and skip connections for detail.
- Measure with IoU or Dice, not pixel accuracy.
- On noisy shapes: the threshold 0.30, a small U-Net 0.90.

## References

1. Ronneberger, Fischer & Brox (2015), [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
2. Long, Shelhamer & Darrell (2014), [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038)
3. Kirillov et al. (2023), [Segment Anything](https://arxiv.org/abs/2304.02643)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/07-segmentation.md) · [Previous: Object detection](../08-computer-vision/06-object-detection.md) · [Next: Vision Transformers](../08-computer-vision/08-vision-transformers.md)
<!-- /nav -->
