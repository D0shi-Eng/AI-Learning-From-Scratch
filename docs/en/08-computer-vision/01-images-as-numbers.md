<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/01-images-as-numbers.md) · [Previous: Saving models and reproducing results](../07-pytorch/07-saving-and-reproducibility.md) · [Next: Convolutions and filters](../08-computer-vision/02-convolutions.md)
<!-- /nav -->

# Images are numbers

## What you will learn

- How an image is stored: a grid of pixels, each pixel one number or three.
- Channels and dimensions, and the PyTorch layout: batch × channels × height × width.
- Normalisation and resizing, and why the model needs them.

## The problem

A computer does not see a cat or a handwritten digit: it sees a table of numbers. Everything computer vision does, from unlocking a phone with a face to self-driving cars, starts from this table. Before any network, you need to know the shape of this table, what its numbers mean, and how to prepare it for the model.

## An everyday example

A mosaic seen from afar shows a face. Up close, it is small tiles, each a single colour. Give someone the list of tile colours in order and they can rebuild the mosaic. A digital image is that list: each tile a pixel, each colour a number.

## The idea in a picture

```mermaid
flowchart LR
    G["Greyscale: H × W, one number per pixel"] --> T["PyTorch: N × C × H × W"]
    C["Colour: H × W × 3 (red, green, blue)"] --> T
    T --> N["Normalise: (x − mean) ÷ std"]
```

## Explanation

**The pixel.** A greyscale image is a table of height $H$ and width $W$, and each cell is light intensity: in common images from 0 (black) to 255 (white), one byte. A colour image is three tables stacked: red, green and blue (RGB). A phone photo at 4000 × 3000 holds 36 million numbers.

**Dimension order.** Libraries differ: Pillow and NumPy store a colour image as $H \times W \times 3$ (channels last), PyTorch wants $C \times H \times W$ (channels first), and with a batch $N \times C \times H \times W$. Mixing the two orders is one of the most common mistakes, and it does not always raise an error.

**Normalisation.** Networks learn better when inputs are small and centred around zero. The first step: divide by 255 so values lie between 0 and 1. Then often subtract the mean and divide by the standard deviation per channel, computed from the training data alone.

**Where do the numbers come from?** A camera sensor is a grid of tiny cells, each counting the light that fell on it at the moment of capture. Over the cells sit small colour filters, so some see red, some green and some blue, and the camera's processor then computes the three colours for each pixel. So an image is a physical measurement with noise, especially in low light, and a good model must tolerate that noise.

**Size.** A network expects a fixed size and images come in different sizes, so we resize them. Shrinking an image loses detail, and enlarging it adds no information. In this module we use a handwritten digits set that ships with scikit-learn: 1797 images of 8 × 8, with values from 0 to 16.

## Work it out by hand

A colour pixel $(255, 128, 0)$, orange. After dividing by 255: $(1.0, 0.502, 0.0)$. Converting to grey with the common weights $0.299R + 0.587G + 0.114B$: $0.299 \times 255 + 0.587 \times 128 + 0.114 \times 0 = 76.2 + 75.1 = 151.4$. Green gets the largest weight because the eye is most sensitive to it.

## Try it in code

```python
import numpy as np
import torch
from sklearn.datasets import load_digits

digits = load_digits()
image = digits.images[0]
print("count:", len(digits.images), "shape:", image.shape, "label:", digits.target[0], "range:", image.min(), "to", image.max())
for row in image.astype(int):
    print(" ".join(f"{v:2d}" for v in row), "  ", "".join(" .:-=+*#%@"[v * 9 // 16] for v in row))

batch = torch.tensor(digits.images[:32], dtype=torch.float32).unsqueeze(1) / 16
print("PyTorch batch shape (N, C, H, W):", tuple(batch.shape))

colour = np.zeros((2, 3, 3), dtype=np.uint8)          # H × W × 3 as in Pillow
colour[0, 0] = (255, 128, 0)
channels_first = torch.from_numpy(colour).permute(2, 0, 1)
print("channels last:", colour.shape, "-> channels first:", tuple(channels_first.shape))
grey = colour.astype(float) @ np.array([0.299, 0.587, 0.114])
print("orange pixel in grey:", round(grey[0, 0], 1))

mean, std = batch.mean().item(), batch.std().item()
normalised = (batch - mean) / std
print(f"before: mean {mean:.3f} std {std:.3f}  after: mean {normalised.mean().abs().item():.3f} std {normalised.std().item():.3f}")
```

```text
count: 1797 shape: (8, 8) label: 0 range: 0.0 to 15.0
 0  0  5 13  9  1  0  0      :#+
 0  0 13 15 10 15  5  0      #%+%:
 0  3 15  2  0 11  8  0     .%. *=
 0  4 12  0  0  8  8  0     :*  ==
 0  5  8  0  0  9  8  0     :=  +=
 0  4 11  0  1 12  7  0     :*  *-
 0  2 14  5 10 12  0  0     .#:+*
 0  0  6 13 10  0  0  0      -#+
PyTorch batch shape (N, C, H, W): (32, 1, 8, 8)
channels last: (2, 3, 3) -> channels first: (3, 2, 3)
orange pixel in grey: 151.4
before: mean 0.301 std 0.376  after: mean 0.000 std 1.000
```

The digit zero is clear in the table: large numbers at the edges and small in the middle. Normalisation made the mean zero and the deviation one. Note that `permute` does not copy the data; it only changes how it is read.

## Common mistakes

- **Mixing channel order.** An $H \times W \times 3$ image goes into the network as 3 × ... without an error.
- **Forgetting to divide by 255.** Large values slow or ruin learning.
- **Computing the normalisation mean on test data.** Information leaks.
- **BGR instead of RGB.** OpenCV reads colours in blue, green, red order.
- **Resizing without keeping the aspect ratio.** Faces stretch and shapes distort.

## Exercises

**1.** How many bytes does a 224 × 224 colour image with values 0–255 need? And after converting to float32?

<details>
<summary>Solution</summary>

$224 \times 224 \times 3 = 150{,}528$ bytes, and four times that in float32: $602{,}112$.

</details>

**2.** Convert the pixel $(0, 0, 255)$ to grey.

<details>
<summary>Solution</summary>

$0.114 \times 255 = 29.1$; pure blue looks dark.

</details>

**3.** A batch has shape (16, 64, 64, 3). What is needed before PyTorch?

<details>
<summary>Solution</summary>

`permute(0, 3, 1, 2)` to get (16, 3, 64, 64), plus dividing by 255.

</details>

## Summary

- An image is a table of numbers: greyscale H × W, colour with three channels.
- PyTorch wants N × C × H × W.
- Divide by the top value, and normalise with training statistics.
- The 8 × 8 digits set from scikit-learn accompanies us through this module.

## References

1. scikit-learn, [The digits dataset](https://scikit-learn.org/stable/auto_examples/datasets/plot_digits_last_image.html)
2. Szeliski (2022), [Computer Vision: Algorithms and Applications, 2nd ed.](https://szeliski.org/Book/)
3. ITU-R, [Recommendation BT.601](https://www.itu.int/rec/R-REC-BT.601)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/01-images-as-numbers.md) · [Previous: Saving models and reproducing results](../07-pytorch/07-saving-and-reproducibility.md) · [Next: Convolutions and filters](../08-computer-vision/02-convolutions.md)
<!-- /nav -->
