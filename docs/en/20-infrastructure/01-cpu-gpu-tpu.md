<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/01-cpu-gpu-tpu.md) · [Previous: Serving speed and batching](../19-optimization/06-serving-throughput.md) · [Next: VRAM arithmetic](../20-infrastructure/02-vram-math.md)
<!-- /nav -->

# CPU, GPU and TPU

## What you will learn

- Why the graphics card beats the processor at deep learning.
- Arithmetic intensity: the number of operations per byte read from memory.
- The roofline model: when computation limits you and when memory does.

## The problem

We trained the ten-million model in nine minutes on the card. On the processor it would have taken hours. Why? The processor in this machine has 28 strong cores, and the card has thousands of simple units. The answer is not just "the card is faster": some operations speed up fifty times on the card, and some only a little. Understanding why tells you where your model's time goes, and which device suits each job.

## An everyday example

A kitchen with one skilled chef, and a kitchen with a hundred helpers who can each only chop onions. For one complex dish the chef wins. For chopping a thousand onions the helpers win. But if the onions sit in a distant store and arrive slowly, the number of helpers does not matter: everyone waits for the truck.

## The idea in a picture

```mermaid
flowchart LR
    CPU["Processor: few strong cores"] -->|"logic, control, data"| T1["Data preparation"]
    GPU["Card: thousands of units, fast memory"] -->|"matrix multiply"| T2["Training and generation"]
    TPU["TPU: fixed multiply array"] -->|"huge matrix multiply"| T2
```

## Explanation

**The processor.** Few cores, each very fast at varied instructions, with large caches and logic that predicts branches. Excellent at sequential, branching work: reading files, cleaning text, the tokenizer. For numerical work it has vector instructions that process several numbers at once, but their number is limited.

**The card.** Thousands of simple units execute the same instruction on different numbers at the same time, plus special units (Tensor Cores) that multiply small 16-bit matrices in one step. Its memory is several times faster than the processor's. Matrix multiplication, most of a network's computation, suits it perfectly.

**TPU.** Chips Google designed for deep learning alone: a large fixed multiply array through which numbers flow like a wave. Very efficient for large matrix multiplications, less flexible, and rented only from Google's cloud. Other large companies have similar custom chips.

**Arithmetic intensity.** For each operation: how many arithmetic operations happen per byte read from or written to memory? Multiplying two $n \times n$ matrices performs $2n^3$ operations on $3n^2$ numbers, so the intensity grows with $n$. Adding two vectors is one operation per three numbers, a tiny intensity however large the size.

**The roofline model.** A device has two ceilings: maximum operations per second and maximum bytes per second. A low-intensity operation is memory-bound: the units wait for data. A high-intensity one is compute-bound. The turning point is the first ceiling divided by the second. Generating tokens for one request multiplies a vector by a matrix, so its intensity is low, which is why memory speed limits it, as we saw in the previous module.

## Work it out by hand

We measured 50.8 trillion operations per second in bfloat16 on the card, and 383 gigabytes per second for memory copies. The turning point is $50.8 \times 10^{12} / 383 \times 10^9 = 133$ operations per byte. Multiplying two $4096 \times 4096$ matrices in bfloat16: the intensity is $2 \times 4096^3 / (3 \times 4096^2 \times 2) = 1365$, above 133: compute-bound. Multiplying a vector by a $4096 \times 4096$ matrix: about $2 \times 4096^2$ operations on $4096^2 \times 2$ bytes, an intensity of 1: memory-bound, at most $383 \times 10^9$ operations per second, under 1% of the compute ceiling.

## Try it in code

```python
peak_flops, bandwidth = 50.8e12, 383e9          # values measured on an RTX 5060 Ti in this lesson
ridge = peak_flops / bandwidth
print(f"turning point: {ridge:.0f} operations per byte")

def intensity(flops, bytes_moved):
    return flops / bytes_moved

cases = {
    "add two vectors (1M, bf16)": (1e6, 3 * 1e6 * 2),
    "vector x matrix 4096 (one token)": (2 * 4096 ** 2, 4096 ** 2 * 2),
    "matrix x matrix 4096": (2 * 4096 ** 3, 3 * 4096 ** 2 * 2),
}
for name, (flops, moved) in cases.items():
    i = intensity(flops, moved)
    attainable = min(peak_flops, i * bandwidth)
    limit = "memory" if i < ridge else "compute"
    print(f"{name:34} intensity={i:8.2f} attainable={attainable / 1e12:6.2f} TFLOP/s limited by {limit}")
```

```text
turning point: 133 operations per byte
add two vectors (1M, bf16)         intensity=    0.17 attainable=  0.06 TFLOP/s limited by memory
vector x matrix 4096 (one token)   intensity=    1.00 attainable=  0.38 TFLOP/s limited by memory
matrix x matrix 4096               intensity= 1365.33 attainable= 50.80 TFLOP/s limited by compute
```

Three operations at three different intensities, and the attainable speed differs nearly a thousand-fold between them on the same device. Now the real measurement on the processor and the card:

<!-- skip: needs a graphics card -->
```python
import os, time, torch

def tflops(device, n, dtype, repeats):
    a, b = torch.randn(n, n, device=device, dtype=dtype), torch.randn(n, n, device=device, dtype=dtype)
    a @ b
    torch.cuda.synchronize() if device == "cuda" else None
    start = time.perf_counter()
    for _ in range(repeats):
        a @ b
    torch.cuda.synchronize() if device == "cuda" else None
    return 2 * n ** 3 * repeats / (time.perf_counter() - start) / 1e12

def bandwidth(device):
    x = torch.empty(256 * 2 ** 20, dtype=torch.uint8, device=device)
    y = torch.empty_like(x)
    y.copy_(x)
    torch.cuda.synchronize() if device == "cuda" else None
    start = time.perf_counter()
    for _ in range(10):
        y.copy_(x)
    torch.cuda.synchronize() if device == "cuda" else None
    return 2 * x.numel() * 10 / (time.perf_counter() - start) / 1e9

print(f"processor: {os.cpu_count()} logical cores, {torch.get_num_threads()} threads used")
print(f"processor float32 matrix 2048: {tflops('cpu', 2048, torch.float32, 5):.2f} TFLOP/s")
print(f"processor bfloat16 matrix 1024: {tflops('cpu', 1024, torch.bfloat16, 2) * 1000:.0f} GFLOP/s")
for dtype in (torch.float32, torch.bfloat16):
    print(f"card {str(dtype):15} matrix 8192: {tflops('cuda', 8192, dtype, 20):.1f} TFLOP/s")
print(f"memory copy: processor {bandwidth('cpu'):.0f} GB/s, card {bandwidth('cuda'):.0f} GB/s")
```

```text
processor: 28 logical cores, 20 threads used
processor float32 matrix 2048: 1.12 TFLOP/s
processor bfloat16 matrix 1024: 2 GFLOP/s
card torch.float32   matrix 8192: 17.5 TFLOP/s
card torch.bfloat16  matrix 8192: 50.8 TFLOP/s
memory copy: processor 60 GB/s, card 382 GB/s
```

The card is about 16 times faster than the processor in float32, and about 45 times in bfloat16 because Tensor Cores work at sixteen bits. The processor here is very slow in bfloat16 because it lacks dedicated instructions, so it converts number by number. The card's memory is about six times faster. That is why we prepare data on the processor and train on the card. The numbers are approximate: the card sometimes shared work with another model.

## Common mistakes

- **Measuring the card without synchronising.** It runs asynchronously, so you measure dispatch, not computation.
- **Comparing datasheet numbers with reality.** The datasheet states the theoretical ceiling; real operations are slower.
- **Running the tokenizer and data loading on the card.** Branching work suits the processor.
- **Multiplying very small matrices on the card.** The dispatch cost exceeds the computation.
- **Judging by speed without arithmetic intensity.** A memory-bound operation does not speed up on a card with more compute.

## Exercises

**1.** A card with a ceiling of 990 trillion operations and 3350 gigabytes per second. What is the turning point?

<details>
<summary>Solution</summary>

$990 \times 10^{12} / 3350 \times 10^9 \approx 296$ operations per byte. Newer cards add compute faster than memory, so the turning point rises.

</details>

**2.** What is the intensity of multiplying a $4096 \times 4096$ matrix by a batch of 64 vectors in bfloat16?

<details>
<summary>Solution</summary>

Operations $2 \times 4096^2 \times 64$, and bytes about $4096^2 \times 2$ for the matrix. The intensity is about 64. Batching raises intensity, which is why batches speed up generation.

</details>

**3.** Why not train on the processor if it has 28 cores?

<details>
<summary>Solution</summary>

Because matrix multiplication on it was about 16 to 45 times slower in our measurement, and its memory six times slower.

</details>

## Summary

- The processor for branching work, the card for matrix multiplication, the TPU for huge matrix multiplication.
- Arithmetic intensity: operations per byte, which decides whether compute or memory limits you.
- The turning point on our card is about 133 operations per byte.
- We measured: the card is about 16 times faster in float32 and 45 times in bfloat16.

## References

1. Williams et al. (2009), [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)
2. Jouppi et al. (2017), [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)
3. NVIDIA, [GPU Performance Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/01-cpu-gpu-tpu.md) · [Previous: Serving speed and batching](../19-optimization/06-serving-throughput.md) · [Next: VRAM arithmetic](../20-infrastructure/02-vram-math.md)
<!-- /nav -->
