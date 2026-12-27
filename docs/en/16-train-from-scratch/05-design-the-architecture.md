<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/05-design-the-architecture.md) · [Previous: Train an Arabic and English tokenizer](../16-train-from-scratch/04-train-a-tokenizer.md) · [Next: Estimate memory and time](../16-train-from-scratch/06-estimate-memory-and-time.md)
<!-- /nav -->

# Design the architecture

## What you will learn

- The decisions that shape a transformer: width, depth, heads and context.
- Why we put normalisation before every layer, and tie the input and output tables.
- How to split a fixed parameter budget between width and depth.

## The problem

In the previous module you met the parts of a transformer: attention, the feed-forward network, normalisation and the residual path. But when you sit down to design your model you face dozens of decisions: how many layers, how wide, how many heads, where the normalisation goes, which activation. Each decision affects quality, memory and speed. Choose at random and the model may train slowly, or not at all.

## An everyday example

Designing a house with a fixed floor area: you can build one wide storey or several narrow ones. A wide storey is easy to move around but takes a lot of land, and many storeys save land but need solid stairs between them. A transformer is the same: width gives each layer more capacity, depth gives more steps of processing, and the residual path and normalisation are the stairs that make depth possible.

## The idea in a picture

```mermaid
flowchart TB
    T["Tokens"] --> E["Token table + position table"]
    E --> B1["Block: norm → attention → add"]
    B1 --> B2["norm → feed-forward → add"]
    B2 -->|"L times"| B1
    B2 --> N["Final norm"]
    N --> H["Output = the same token table"]
```

## Explanation

**Normalisation before the layer (pre-LN).** In the original transformer paper the normalisation came after the addition. Researchers later found that putting it before every layer, while keeping the residual path free of any normalisation, makes training more stable and reduces the need for a long warm-up. That is why most modern models use it, and we add a final normalisation before the output.

**Tying the two tables.** The token table turns each token into a vector of length $d$, and the output layer turns a vector into a score for each token. The two matrices have the same shape $V \times d$, so we make them one matrix. In our small model this saves 655 thousand parameters out of a million, roughly doubling the useful capacity.

**Heads.** We split the width $d$ across $h$ heads, so each head has $d/h$ dimensions. More heads mean more attention patterns, but each head is narrower. A common choice is a head width between 32 and 128. In the 10M model the width of 320 is split across 5 heads, giving a head width of 64.

**The feed-forward network.** Two layers with GELU between them, the middle one four times wider. This network takes two thirds of a block's parameters, and it is where the model stores most of what it learns. Modern large models use SwiGLU, which is slightly better, but it adds a third matrix and complicates the hand calculation, so we kept GELU.

**Positions.** We use a learned position table: one vector for each position from 0 to the context length. This is the simplest solution, and its weakness is that the model cannot work beyond the context length it trained on. Large models use RoPE, which rotates the query and key vectors by an angle that depends on the position.

**Width or depth?** Scaling-law studies found that performance depends far more on the number of parameters than on how they are distributed, as long as the ratio is reasonable. The practical rule: a width of roughly 32 to 100 times the number of layers. A very deep, narrow model trains slowly on the card, because each small layer does not keep it busy, and a very wide, shallow one loses processing steps.

**Initialisation.** We start every weight with a standard deviation of 0.02, then shrink the two layers that add to the residual path by dividing by $\sqrt{2L}$. The reason is that each block adds to the path twice, so if the weights stayed as they are, the path would grow with depth.

## Work it out by hand

Our budget is about 7.4 million parameters for the blocks. Option one: $L = 6$ and $d = 320$, giving $12 \times 6 \times 320^2 = 7.37$ million. Option two: $L = 12$ and $d = 226$, giving $12 \times 12 \times 226^2 = 7.36$ million. The second has twice the depth with the same parameters, but its width-to-depth ratio is only 19, below the suggested range, and a width of 226 does not divide into heads of width 64. We chose the first.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config

torch.manual_seed(0)
config = Config(vocab=100, context=16, width=32, layers=2, heads=4)
model = GPT(config)
for name, p in list(model.named_parameters())[:8]:
    print(f"{name:28} {tuple(p.shape)}")
print("tied tables share memory:", model.head.weight.data_ptr() == model.tokens.weight.data_ptr())

tokens = torch.randint(0, 100, (3, 16))
print("logits shape:", tuple(model(tokens).shape))
print("residual layer std:", round(model.blocks[0].mlp[2].weight.std().item(), 4), " other:", round(model.blocks[0].mlp[0].weight.std().item(), 4))

for layers, width in ((6, 320), (12, 226), (2, 554)):
    n = GPT(Config(width=width, layers=layers, heads=1)).count()
    print(f"layers={layers:2} width={width} ratio={width / layers:5.1f} parameters={n / 1e6:.2f}M")
```

```text
tokens.weight                (100, 32)
positions.weight             (16, 32)
blocks.0.norm1.weight        (32,)
blocks.0.norm1.bias          (32,)
blocks.0.norm2.weight        (32,)
blocks.0.norm2.bias          (32,)
blocks.0.attention.qkv.weight (96, 32)
blocks.0.attention.qkv.bias  (96,)
tied tables share memory: True
logits shape: (3, 16, 100)
residual layer std: 0.01  other: 0.0198
layers= 6 width=320 ratio= 53.3 parameters=10.10M
layers=12 width=226 ratio= 18.8 parameters=9.30M
layers= 2 width=554 ratio=277.0 parameters=12.06M
```

The model outputs, for every position in every sentence, a score for every token in the vocabulary, that is $3 \times 16 \times 100$. The residual layer is smaller than the others by a factor of about $\sqrt{4} = 2$. In the three designs the block parameters are close, but the totals differ because the token table $Vd$ grows with the width: 10.1, then 9.3, then 12.1 million. Their ratios differ widely: 53, then 19, then 277.

## Common mistakes

- **A width that does not divide by the number of heads.** A `view` error appears when splitting the heads.
- **Forgetting the final normalisation before the output** in a pre-LN design, so output values grow.
- **Tying the tables, then initialising the output again,** which overwrites the token table's initialisation.
- **A longer context than you need.** Attention costs grow with the square of the length, and most of our pages are shorter than 256 tokens.
- **Copying a large model's design as it is.** Decisions that suit a billion parameters may not suit a million.

## Exercises

**1.** Why does a pre-LN model not need a long warm-up like post-LN?

<details>
<summary>Solution</summary>

Because the residual path carries the signal and the gradient straight from output to input without passing through normalisation, so the gradients of the first layers stay a reasonable size from the first step.

</details>

**2.** How much does tying save in a model with $V = 32000$ and $d = 768$?

<details>
<summary>Solution</summary>

$32000 \times 768 = 24.6$ million parameters.

</details>

**3.** Design a model with about 25 million parameters in its blocks, a head width of 64 and a ratio between 32 and 100.

<details>
<summary>Solution</summary>

For example $L = 8$ and $d = 512$ with 8 heads: $12 \times 8 \times 512^2 = 25.2$ million, with a ratio of 64.

</details>

## Summary

- Normalisation before every layer, a clean residual path and a final normalisation.
- Tying the token table to the output saves a lot in small models.
- A head width of 32 to 128, and a width of 32 to 100 times the depth.
- Shrink the residual layers at initialisation by $\sqrt{2L}$.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Xiong et al. (2020), [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
3. Press & Wolf (2017), [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)
4. Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/05-design-the-architecture.md) · [Previous: Train an Arabic and English tokenizer](../16-train-from-scratch/04-train-a-tokenizer.md) · [Next: Estimate memory and time](../16-train-from-scratch/06-estimate-memory-and-time.md)
<!-- /nav -->
