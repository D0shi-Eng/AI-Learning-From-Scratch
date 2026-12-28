<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/05-transformer-block.md) · [Previous: Positional encoding and RoPE](../10-transformers/04-positional-encoding.md) · [Next: Causal masking](../10-transformers/06-causal-masking.md)
<!-- /nav -->

# The complete transformer block

## What you will learn

- The parts of a transformer block: attention, the feed-forward network, residual connections and normalisation.
- Why we normalise before each part rather than after.
- Where a real model's parameters go, counted on our model.

## The problem

Attention alone mixes information between positions, but it does not process what it gathered: it is a weighted average, an almost linear operation. And we need to stack dozens of layers without the gradient vanishing or values exploding. The transformer block combines four ideas we saw separately in earlier modules into one repeating unit.

## An everyday example

A work meeting: in the first part attendees exchange information (attention), and in the second each returns to their desk and thinks about what they heard alone (feed-forward). Everyone keeps their original notes and adds what they learned, rather than erasing them (residual connection). And before each part they tidy their papers (normalisation).

## The idea in a picture

```mermaid
flowchart TB
    X["x"] --> N1["LayerNorm"] --> A["Multi-head attention"]
    A --> P1(("+"))
    X --> P1
    P1 --> N2["LayerNorm"] --> M["Feed-forward: 320 → 1280 → 320"]
    M --> P2(("+"))
    P1 --> P2
    P2 --> Y["To the next block"]
```

## Explanation

**Attend, then think.** The first half of the block is attention, gathering for each position information from other positions. The second half is a feed-forward network acting on each position alone: a linear layer that widens four times, then a GELU activation, then a layer that brings it back. This is where non-linear processing happens, and where much of the "knowledge" is believed to be stored.

**The residual connection.** Each part adds to its input rather than replacing it: $x \leftarrow x + f(x)$. This is what we saw in ResNet in module 08: the gradient finds a direct path through the addition to the first layer, so dozens of blocks can be stacked. The result is a nice picture: a "residual stream" flowing through the model, with each block reading from it and writing to it.

**Normalisation.** LayerNorm gives each position's vector zero mean and unit deviation, then multiplies by a learned weight and adds a learned bias. The original transformer put it after the addition, but modern models put it before each part (Pre-LN), so the residual stream itself stays unnormalised, and training becomes more stable without a long warm-up. Our model does this, and adds a final norm before the output layer. Some models, such as Llama, use the simpler RMSNorm.

**Repetition.** The whole model: token and position embeddings, then the same block repeated $L$ times with different weights, then a norm and an output layer the size of the vocabulary. Our model has 6 blocks, GPT-3 has 96. The shape does not change across blocks: (batch, length, width) goes in and comes out.

## Work it out by hand

A block of width 320. Attention is $410{,}880$ parameters as we computed in lesson 3. The feed-forward network: $320 \times 1280 + 1280 = 410{,}880$, then $1280 \times 320 + 320 = 409{,}920$, for a total of $820{,}800$. The two norms: $2 \times 2 \times 320 = 1{,}280$. The whole block is $1{,}232{,}960$, two thirds of it in the feed-forward network.

## Try it in code

```python
import torch
from labs.llm.model import GPT, SIZES, Block

torch.manual_seed(0)
config = SIZES["10m"]
block = Block(config).eval()
count = lambda module: sum(p.numel() for p in module.parameters())
print(f"block: attention {count(block.attention):,}, feed-forward {count(block.mlp):,}, norms {count(block.norm1) + count(block.norm2):,}, total {count(block):,}")

x = torch.randn(2, 16, config.width)
with torch.no_grad():
    y = block(x)
    normed = block.norm1(x)
print("shape in", tuple(x.shape), "shape out", tuple(y.shape))
print(f"after LayerNorm: mean {normed.mean(-1).abs().max():.3f}, std {normed.std(-1, unbiased=False).mean():.3f}")
print("residual: output stays close to input:", torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item() > 0.5)

model = GPT(config)
parts = {"token embedding": model.tokens, "position embedding": model.positions, "6 blocks": model.blocks}
total = count(model)
for name, part in parts.items():
    print(f"{name:18} {count(part):>10,}  {count(part) / total:5.1%}")
print(f"{'whole model':18} {total:>10,}  (output layer shares the token embedding: {model.head.weight is model.tokens.weight})")
```

```text
block: attention 410,880, feed-forward 820,800, norms 1,280, total 1,232,960
shape in (2, 16, 320) shape out (2, 16, 320)
after LayerNorm: mean 0.000, std 1.000
residual: output stays close to input: True
token embedding     2,621,440  26.0%
position embedding     81,920   0.8%
6 blocks            7,397,760  73.2%
whole model        10,101,760  (output layer shares the token embedding: True)
```

The block keeps the shape, the norm gives zero mean and unit deviation, and the output is close to the input because the block adds a correction to the stream rather than replacing it. In the whole model, the six blocks carry most of the parameters, the token embedding alone is about a quarter, and the output layer reuses the same embedding table, so it adds nothing.

## Common mistakes

- **Replacing the input instead of adding to it.** The residual connection disappears and depth becomes hard to train.
- **Normalising after the addition in a deep model without warm-up.** It makes training unstable.
- **Forgetting the final norm before the output in Pre-LN.** The residual stream grows across layers.
- **Thinking attention holds most parameters.** The feed-forward network has twice as many.
- **An activation between attention layers.** There is none; non-linearity is in the feed-forward network and softmax.

## Exercises

**1.** How many parameters in a block of width 768 with 4× expansion, ignoring biases and norms?

<details>
<summary>Solution</summary>

Attention $4 \times 768^2 = 2{,}359{,}296$, feed-forward $2 \times 4 \times 768^2 = 4{,}718{,}592$, total about 7.1 million.

</details>

**2.** Why does the tensor's shape not change across blocks?

<details>
<summary>Solution</summary>

Because the residual connection adds the output to the input, and addition requires the same shape.

</details>

**3.** What is the difference between LayerNorm and RMSNorm?

<details>
<summary>Solution</summary>

RMSNorm divides by the root mean square only, without subtracting the mean and without a bias, so it is slightly faster and works about as well.

</details>

## Summary

- The block: attention gathers, then a feed-forward network processes, each with a residual connection.
- Normalising before each part makes deep training stable.
- The feed-forward network holds two thirds of the block's parameters.
- The whole model is the same block repeated between the embedding and the output.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Xiong et al. (2020), [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
3. Geva et al. (2020), [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/05-transformer-block.md) · [Previous: Positional encoding and RoPE](../10-transformers/04-positional-encoding.md) · [Next: Causal masking](../10-transformers/06-causal-masking.md)
<!-- /nav -->
