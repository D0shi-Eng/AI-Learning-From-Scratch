<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/02-convolutions.md) · [Previous: Images are numbers](../08-computer-vision/01-images-as-numbers.md) · [Next: Convolutional networks](../08-computer-vision/03-cnn.md)
<!-- /nav -->

# Convolutions and filters

## What you will learn

- Convolution: a small filter sliding over the image.
- Edge and blur filters, and computing them by hand.
- Padding and stride, and the output size.

## The problem

An ordinary network treats each pixel as an independent input, so it does not know two pixels are neighbours. Shift a digit by one pixel and it becomes an entirely different pattern for it. And a 224 × 224 colour image means 150 thousand inputs, so one layer of a thousand neurons needs 150 million weights. We need an operation that looks at neighbours and uses the same weights everywhere.

## An everyday example

A small magnifying glass you pass over a page looking for a word. The glass is the same everywhere, looks at a small part each time, and tells you where it found what you seek. The filter is the glass, and the output is a map saying where the pattern appeared.

## The idea in a picture

```mermaid
flowchart LR
    I["Image 8 × 8"] -->|"a sliding 3 × 3 window"| K["multiply by the filter and sum"]
    K --> O["6 × 6 map: where the pattern appears"]
```

## Explanation

**The operation.** We place a small filter, say 3 × 3 numbers, over a corner of the image, multiply each of its numbers by the pixel under it, and sum the nine, giving one number. Then we shift the filter by a pixel and repeat. The output is a new image called a feature map. The value is large where the region resembles the filter.

**Famous filters.** A blur filter averages the neighbours, erasing noise and detail. The horizontal Sobel filter subtracts the left column from the right, so it is large at vertical edges, where light changes from left to right. In convolutional networks we do not write filters by hand: the network learns them.

**Size, padding and stride.** An image of width $W$ and a filter of width $k$ give an output of width $W - k + 1$: the image shrinks. Padding adds zeros around the image, and padding $p = (k-1)/2$ keeps the size. Stride $s$ means shifting the filter by $s$ pixels, shrinking the output. The general rule: $\lfloor (W + 2p - k)/s \rfloor + 1$.

**Why it works.** The same filter is used everywhere (weight sharing), so a 3 × 3 filter has nine weights however large the image. It looks only at neighbours (local connectivity). And if the image shifts, the map shifts with it. Strictly, libraries compute "cross-correlation" without flipping the filter, but the common name is convolution.

## Work it out by hand

A 3 × 3 region of an image: first row $[0, 0, 9]$, second $[0, 0, 9]$, third $[0, 0, 9]$: an edge between dark on the left and light on the right. The horizontal Sobel filter: $[-1, 0, 1]$, then $[-2, 0, 2]$, then $[-1, 0, 1]$. The output is $(-1 \cdot 0 + 1 \cdot 9) + (-2 \cdot 0 + 2 \cdot 9) + (-1 \cdot 0 + 1 \cdot 9) = 9 + 18 + 9 = 36$. In a flat region, all pixels 9, the output is $9 - 9 + 18 - 18 + 9 - 9 = 0$.

## Try it in code

```python
import numpy as np
import torch
from sklearn.datasets import load_digits

def convolve(image, kernel, padding=0, stride=1):
    image = np.pad(image, padding)
    k = kernel.shape[0]
    size = (image.shape[0] - k) // stride + 1
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            window = image[i * stride:i * stride + k, j * stride:j * stride + k]
            out[i, j] = (window * kernel).sum()
    return out

region = np.array([[0, 0, 9]] * 3)
sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
print("edge region:", convolve(region, sobel)[0, 0], " flat region:", convolve(np.full((3, 3), 9), sobel)[0, 0])

image = load_digits().images[0]
edges = convolve(image, sobel, padding=1)
print("output sizes: no padding", convolve(image, sobel).shape, "padding 1", edges.shape, "stride 2", convolve(image, sobel, 1, 2).shape)
for row in edges.astype(int):
    print(" ".join(f"{v:4d}" for v in row))

torch_out = torch.nn.functional.conv2d(torch.tensor(image)[None, None], torch.tensor(sobel, dtype=torch.float64)[None, None], padding=1)
print("same as PyTorch conv2d:", np.allclose(torch_out[0, 0].numpy(), edges))
weights_dense = (8 * 8) * (8 * 8)
print(f"weights for 8x8 -> 8x8: dense layer {weights_dense}, one 3x3 filter {sobel.size}")
```

```text
edge region: 36.0  flat region: 0.0
output sizes: no padding (6, 6) padding 1 (8, 8) stride 2 (4, 4)
   0   23   41    5  -24  -23  -17   -5
   3   46   42  -17   -3  -11  -42  -18
  10   55    9  -45   26   19  -45  -29
  16   47  -14  -47   34   32  -36  -32
  18   39  -18  -38   38   30  -38  -31
  15   44  -10  -32   40   10  -45  -22
   8   45   15  -14   13  -24  -36   -7
   2   26   29    4  -19  -30  -12    0
same as PyTorch conv2d: True
weights for 8x8 -> 8x8: dense layer 4096, one 3x3 filter 9
```

The map is positive on the left edge of the zero, where light increases, negative on the right, where it decreases, and near zero in flat regions. Our small function matches PyTorch's `conv2d`. And one filter has nine weights against 4096 for a full layer.

## Common mistakes

- **Forgetting padding.** The image shrinks with every layer until it vanishes.
- **Guessing the output size.** Use the rule.
- **Thinking filters are handwritten in networks.** The network learns them.
- **Mixing mathematical convolution with what libraries compute.** Libraries do not flip the filter.
- **A filter with the wrong number of channels.** A colour image's filter has shape 3 × k × k.

## Exercises

**1.** A 32 × 32 image, a 5 × 5 filter, padding 2, stride 1. What is the output size?

<details>
<summary>Solution</summary>

$(32 + 4 - 5)/1 + 1 = 32$.

</details>

**2.** Apply the 3 × 3 blur filter (every cell $1/9$) to a region with columns $[0, 9, 9]$.

<details>
<summary>Solution</summary>

The sum is $3 \times (0 + 9 + 9) = 54$, divided by 9 gives 6: the edge became soft.

</details>

**3.** How many weights in a convolution layer taking 3 channels to 16 with 3 × 3 filters, plus bias?

<details>
<summary>Solution</summary>

$16 \times 3 \times 3 \times 3 + 16 = 448$.

</details>

## Summary

- Convolution is a small filter that slides, multiplies and sums.
- Weight sharing and local connectivity save weights and respect neighbourhoods.
- Output size $\lfloor (W + 2p - k)/s \rfloor + 1$.
- Sobel detects edges, blur removes noise, and the network learns its own filters.

## References

1. Dumoulin & Visin (2016), [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
2. Goodfellow, Bengio & Courville (2016), [Deep Learning, chapter 9: Convolutional Networks](https://www.deeplearningbook.org/contents/convnets.html)
3. PyTorch, [torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/02-convolutions.md) · [Previous: Images are numbers](../08-computer-vision/01-images-as-numbers.md) · [Next: Convolutional networks](../08-computer-vision/03-cnn.md)
<!-- /nav -->
