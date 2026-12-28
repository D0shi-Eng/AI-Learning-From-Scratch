<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/06-video-generation.md) · [Previous: Text to image](../12-generative-ai/05-text-to-image.md) · [Next: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md)
<!-- /nav -->

# Video generation

## What you will learn

- Why video is much harder than images: size and temporal consistency.
- How modern models represent video: spacetime patches in a latent space.
- Calculating the size of the problem, and measuring flicker between frames.

## The problem

A five-second clip at 720p and 24 frames per second is 120 images. If we generated each image independently, even with the best image model, the frames would not match: the face changes, the background dances, objects appear and vanish. Video needs the model to understand motion, time and physics, not only appearance. And the compute cost is hundreds of times greater.

## An everyday example

Old animation: if 120 artists each drew one frame without seeing the others, the film would make no sense, even if every frame were a masterpiece. The studio gives everyone the same character sheets, a key-frame artist sets the motion, and the others fill in between.

## The idea in a picture

```mermaid
flowchart TB
    V["Video: frames × height × width"] --> E["3D autoencoder"]
    E --> L["Latent compressed in time and space"]
    L --> P["Spacetime patches = tokens"]
    P --> T["Diffusion transformer: every patch sees every patch"]
```

## Explanation

**Temporal consistency.** Two consecutive frames of real video are very similar: a small, regular change. Independent generation of each frame does not know this, so it gives "flicker". Modern models generate all frames together as one sample: attention links every part of every frame with every part of the other frames, so they learn that the same person must stay the same.

**Spacetime patches.** The same idea as ViT (module 08) but in three dimensions: the video is first compressed by an autoencoder in time and space, then split into patches, each covering a few frames and a few pixels, and each patch is a token. A diffusion transformer works on these tokens. This is how OpenAI described Sora, and open models follow the same approach.

**Size.** Even after compression, a short clip yields tens of thousands of tokens, and attention grows with the square of the count (module 10). This is why video models need enormous compute to train, and minutes on powerful GPUs to generate a few seconds. Difficulties remain: physics (objects passing through each other), counting (extra fingers) and causality (the cup breaks before it falls).

**Why is this a reading lesson?** Training a real video model is beyond any personal machine. But every idea is something we have built: the autoencoder, diffusion, guidance, the transformer and patches. The code here measures the size of the problem and shows flicker in numbers.

## Work it out by hand

5 seconds × 24 frames = 120 frames of $1280 \times 720$: $120 \times 1280 \times 720 \times 3 = 332$ million numbers. An encoder compressing 8 times in each spatial dimension and 4 in time: $30 \times 160 \times 90 = 432{,}000$ latent positions. And $2 \times 2$ spatial patches: $30 \times 80 \times 45 = 108{,}000$ tokens. One attention matrix for this count: $1.2 \times 10^{10}$ cells.

## Try it in code

```python
import numpy as np

seconds, fps, height, width = 5, 24, 720, 1280
frames = seconds * fps
raw = frames * height * width * 3
latent = (frames // 4) * (height // 8) * (width // 8)
tokens = (frames // 4) * (height // 16) * (width // 16)
print(f"raw numbers {raw:,}, latent positions {latent:,}, tokens {tokens:,}, attention cells per head {tokens ** 2:.1e}")

def moving_square(frames=24, size=32):
    video = np.zeros((frames, size, size))
    for f in range(frames):
        x = 4 + f                                               # a square moving one pixel per frame
        video[f, 12:20, x:x + 6] = 1.0
    return video

def flicker(video):
    return np.abs(np.diff(video, axis=0)).mean()

rng = np.random.default_rng(0)
real = moving_square()
independent = np.clip(real + rng.normal(0, 0.3, real.shape), 0, 1)              # fresh noise in every frame
shared_noise = rng.normal(0, 0.3, real.shape[1:])
consistent = np.clip(real + shared_noise, 0, 1)                                    # the same noise in every frame
print(f"frame-to-frame change: real {flicker(real):.3f}, frames made independently {flicker(independent):.3f}, made together {flicker(consistent):.3f}")
print("independent frames flicker over 5x more than real motion:", flicker(independent) > 5 * flicker(real))
print("frames made with shared structure stay close to real motion:", flicker(consistent) < 2 * flicker(real))
```

```text
raw numbers 331,776,000, latent positions 432,000, tokens 108,000, attention cells per head 1.2e+10
frame-to-frame change: real 0.015, frames made independently 0.181, made together 0.011
independent frames flicker over 5x more than real motion: True
frames made with shared structure stay close to real motion: True
```

The calculation shows why video costs so much: over a hundred thousand tokens for five seconds, and an attention matrix with over ten billion cells per head. The small experiment shows flicker: real motion changes pixels slightly between frames, and independently generated frames change more than ten times as much because their "noise" is new in every frame. When frames share the same structure, the change stays close to real motion. This is exactly what generating all frames jointly achieves.

## Common mistakes

- **Generating frames one by one with an image model.** Flicker and inconsistency.
- **Thinking a video model understands physics.** It imitates what it saw, and errs in causal details.
- **Estimating cost by seconds alone.** Resolution and frame rate multiply the tokens.
- **Judging quality from a single still frame.** Watch the whole motion.
- **Forgetting audio.** Synchronising image and sound is a separate task.

## Exercises

**1.** How many frames in a 10-second clip at 30 frames per second?

<details>
<summary>Solution</summary>

300 frames.

</details>

**2.** If we double the resolution in height and width, how much do tokens grow? And attention?

<details>
<summary>Solution</summary>

Tokens four times, attention 16 times because it grows with the square.

</details>

**3.** Why does generating frames jointly reduce flicker?

<details>
<summary>Solution</summary>

Because attention links each frame with the others, so what should stay fixed, such as the face and background, stays consistent between them.

</details>

## Summary

- Video is hundreds of images with the requirement of temporal consistency.
- Modern models: a 3D autoencoder, spacetime patches and a diffusion transformer.
- A short clip yields over a hundred thousand tokens.
- We measured: independent frames flicker more than ten times as much as real motion.

## References

1. Ho et al. (2022), [Video Diffusion Models](https://arxiv.org/abs/2204.03458)
2. Blattmann et al. (2023), [Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets](https://arxiv.org/abs/2311.15127)
3. OpenAI (2024), [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/06-video-generation.md) · [Previous: Text to image](../12-generative-ai/05-text-to-image.md) · [Next: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md)
<!-- /nav -->
