<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/03-gptq-and-awq.md) · [Previous: Quantization from scratch](../19-optimization/02-quantization.md) · [Next: GGUF and llama.cpp](../19-optimization/04-gguf-and-llama-cpp.md)
<!-- /nav -->

# GPTQ and AWQ

## What you will learn

- Why quantisation should measure output error, not weight error.
- GPTQ: compensating each column's error in the following columns.
- AWQ: protecting the weights connected to active channels.

## The problem

RTN rounds each weight alone to the nearest value. But what we care about is not the weight but the layer's output: the weight times the input. A weight connected to an input channel with consistently large values changes the output a lot if we get it wrong, while a weight on a near-silent channel hardly matters. And the errors of weights in the same row can cancel each other if we round cleverly. GPTQ and AWQ use real input examples for smarter quantisation.

## An everyday example

You must round the prices in a shopping basket to the nearest riyal, and what matters is that the total is right. If you rounded the milk up by half a riyal, round the next price down. That is what GPTQ does: it compensates each rounding's error in the later decisions. And if you buy bread every day and saffron once a year, the bread price's accuracy matters more: that is what AWQ does.

## The idea in a picture

```mermaid
flowchart TB
    C["Calibration batches: 64 sequences"] --> H["Per layer: H = 2XᵀX/n and |x| per channel"]
    H --> G["GPTQ: quantise a column, compensate in the rest"]
    H --> A["AWQ: scale up active channels, then quantise"]
    G & A --> E["Lower output error"]
```

## Explanation

**Output error.** If the input is $X$, the original weight $W$ and the quantised one $Q$, the error we care about is $\|(W - Q)X\|^2$. From a little calibration data we collect the matrix $H = 2X^\top X / n$, and the error becomes $\mathrm{tr}((W-Q) H (W-Q)^\top)$. The diagonal of $H$ says how active each input channel is, and the off-diagonal entries say how channels move together.

**GPTQ.** It quantises the columns one after another. After quantising a column, it computes its error, then adjusts the columns not yet quantised so they compensate in the output as far as possible, using the inverse of $H$. The computation needs one inverse via a Cholesky factorisation per layer, so it quantises models with hundreds of billions of parameters in hours. It is an old idea from network pruning called Optimal Brain Surgeon, made fast by GPTQ.

**AWQ.** It notices that a small share of input channels are far more active than the rest. It multiplies the weight columns connected to them by a factor above one before quantising and divides by it after, so these weights land on a relatively finer quantisation grid. The factor is $s = |x|^\alpha$, and AWQ searches for the best $\alpha$ between 0 and 1 per layer by measuring output error. It needs no inverse, so it is simpler and faster, and it generalises well because it does not fit the calibration data closely.

**Calibration.** We used 64 sequences of 256 tokens from the training data, 16 thousand tokens. That is enough to estimate $H$ for layers 320 and 1280 wide. Large models usually use 128 samples of general text.

## Work it out by hand

One row with two weights $[0.30, 0.30]$, and the two input channels are equal and perfectly correlated: $x_1 = x_2$. The available grid is multiples of 0.2. RTN rounds both to $0.2$, so the output is $0.4x$ instead of $0.6x$, an error of $0.2x$. GPTQ rounds the first to $0.2$ with an error of $0.1$, then adds the error to the second: $0.30 + 0.10 = 0.40$, stored as $0.4$. The output is exactly $0.6x$.

## Try it in code

```python
import torch
from labs.llm.compress import awq, gptq, output_error, quantize_rtn

g = torch.Generator().manual_seed(0)
channels = torch.ones(128)
channels[:4] = 20.0                                       # four very active channels, as in real networks
x = torch.randn(2048, 128, generator=g) * channels
w = torch.randn(64, 128, generator=g) * 0.02
H = 2 * x.T @ x / len(x)
for bits in (4, 3):
    base = output_error(w, quantize_rtn(w, bits, 64), H)
    print(f"{bits} bits: output error relative to RTN  GPTQ={output_error(w, gptq(w, H, bits, 64), H) / base:.2f}  AWQ={output_error(w, awq(w, H, x.abs().mean(0), bits, 64), H) / base:.2f}")
```

```text
4 bits: output error relative to RTN  GPTQ=0.94  AWQ=0.33
3 bits: output error relative to RTN  GPTQ=0.94  AWQ=0.46
```

In this made-up example the input channels are independent, so $H$ is nearly diagonal and GPTQ finds little to compensate, as in the first exercise. AWQ gains a lot from the four very active channels. Now our real model, calibrated on 64 sequences:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import awq, calibrate, gptq, linears, quantize_rtn
from labs.llm.report import load
from labs.llm.train import evaluate

data = Path("datasets/tokens")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, _ = load("runs/10m/best.pt", "cuda")
model.eval()
rng = np.random.default_rng(0)
batches = [torch.from_numpy(np.stack([text[s:s + 256] for s in rng.integers(0, len(text) - 257, 8)]).astype(np.int64)).cuda() for _ in range(8)]
with torch.no_grad():
    stats = calibrate(model, batches)
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
methods = {"RTN": lambda n, w, b: quantize_rtn(w, b, 64),
           "GPTQ": lambda n, w, b: gptq(w, stats[n]["H"], b, 64),
           "AWQ": lambda n, w, b: awq(w, stats[n]["H"], stats[n]["act"], b, 64)}
for bits in (4, 3):
    for name, method in methods.items():
        m = copy.deepcopy(model)
        with torch.no_grad():
            for n, layer in linears(m):
                layer.weight.data = method(n, layer.weight.data, bits)
        print(f"{bits} bits {name:4}: validation loss={evaluate(m, valid, 256, 'cuda'):.4f}")
```

```text
original: 3.3129
4 bits RTN : validation loss=3.3547
4 bits GPTQ: validation loss=3.3371
4 bits AWQ : validation loss=3.3519
3 bits RTN : validation loss=3.5784
3 bits GPTQ: validation loss=3.4683
3 bits AWQ : validation loss=3.5629
```

The picture is the reverse of the made-up example. GPTQ cut the quantisation damage, the rise in loss, by about 40% at both four and three bits. AWQ's improvement is small in our model. The likely reason: our model's channels are correlated, so GPTQ finds something to compensate, and AWQ is designed for the large outlier channels that appear in models with billions of parameters, and our small model has no channels that extreme. This is an example that the best method in the papers is not necessarily the best for your model: always measure.

## Common mistakes

- **Calibrating with data unlike real use.** $H$ then describes channels that are not active in real use.
- **Calibration that is too small.** $H$ is poorly estimated and the inverse becomes unstable. We add a small damping to its diagonal.
- **Judging from weight error.** GPTQ sometimes raises weight error while lowering output error.
- **Dead channels.** A channel that is always zero makes $H$ non-invertible. We handle it before factorising.
- **Assuming one method is always best.**

## Exercises

**1.** In the worked example, if the two channels were independent rather than correlated, would compensation help?

<details>
<summary>Solution</summary>

Much less. Compensation works because the first weight's error shows up in the output together with the same second channel. With independent channels $H$ is nearly diagonal, so GPTQ approaches RTN.

</details>

**2.** Why does AWQ search for $\alpha$ instead of using $\alpha = 1$?

<details>
<summary>Solution</summary>

Because scaling the active channels too much enlarges the group's values, degrading the precision of the other weights in it. The best $\alpha$ balances the two, and differs from layer to layer.

</details>

**3.** How many numbers are in $H$ for our model's `down` layer?

<details>
<summary>Solution</summary>

Its input is 1280 wide, so $H$ is $1280 \times 1280 = 1{,}638{,}400$ numbers.

</details>

## Summary

- Measure the output error $\mathrm{tr}((W-Q)H(W-Q)^\top)$, not the weight error.
- GPTQ compensates each column's error in the following columns using the inverse of $H$.
- AWQ scales up the columns of active channels before quantising.
- In our model GPTQ cut the damage by about 40%, and AWQ helped a little.

## References

1. Frantar et al. (2022), [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
2. Lin et al. (2023), [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
3. Hassibi & Stork (1992), [Second order derivatives for network pruning: Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/03-gptq-and-awq.md) · [Previous: Quantization from scratch](../19-optimization/02-quantization.md) · [Next: GGUF and llama.cpp](../19-optimization/04-gguf-and-llama-cpp.md)
<!-- /nav -->
