<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/07-write-the-model.md) · [Previous: Estimate memory and time](../16-train-from-scratch/06-estimate-memory-and-time.md) · [Next: Write the trainer](../16-train-from-scratch/08-write-the-trainer.md)
<!-- /nav -->

# Write the transformer line by line

## What you will learn

- Reading every line of `labs/llm/model.py` and understanding why it is there.
- Writing causal attention by hand, then comparing it with PyTorch's built-in function.
- Testing the model before training it: shapes, causality and the first loss.

## The problem

The whole model is about a hundred lines, but a small mistake in one line may not show up as a programming error. If the model sees the next token by mistake, its loss falls close to zero and it looks excellent, then it generates nothing but rubbish. If the initialisation is wrong, training starts from a loss much higher than expected. So we write the model, then test it three ways before spending a single minute training it.

## An everyday example

A sports commentator describes a live match. They can talk about what has happened up to now, not about what comes next. If someone let them watch the replay before commenting, their predictions would look amazing, but they would not be predictions. The causal mask is the rule that stops every position from seeing what comes after it.

## The idea in a picture

```mermaid
flowchart LR
    X["x (batch, length, width)"] --> QKV["One layer → Q, K, V"]
    QKV --> H["Split into heads"]
    H --> S["softmax(QKᵀ/√d + mask)"]
    S --> V["Multiply by V"]
    V --> O["Join heads → output layer"]
```

## Explanation

**`Config`.** Every design number in one place: vocabulary, context, width, layers, heads and dropout. `SIZES` holds the two sizes we use. Using a `dataclass` gives an easy conversion to a dictionary that we save with the checkpoint, so we know later how to rebuild the model.

**`Attention`.** One layer `qkv` computes query, key and value together, which is faster than three separate layers. Then `split` cuts the result in three, and `view` with `transpose` turns each from (batch, length, width) into (batch, heads, length, head width). Next `scaled_dot_product_attention` with `is_causal=True` computes $\mathrm{softmax}(QK^\top/\sqrt{d_h})V$ with the mask, and automatically picks the fastest implementation available. Finally we join the heads again and pass the result through the output layer.

**`Block`.** Only two lines in `forward`: the input plus attention on its normalised copy, then the result plus the feed-forward network on its normalised copy. This is the pre-LN design we explained.

**`GPT`.** The token table and the position table are added, then the result passes through the blocks, the final normalisation and the output layer that shares the token table's weights. If we give it targets, it computes the cross-entropy. We convert the scores to `float32` before the loss, because a softmax over 8192 tokens in `bfloat16` loses noticeable precision.

**`generate`.** It takes the last `context` tokens, computes the scores of the next token, then chooses. At a temperature of zero it always picks the highest. At a higher temperature it divides the scores by it and samples at random. `top_k` removes every token except the best $k$ before sampling, which blocks strange rare words.

**The three tests.** First, shape: the output is (batch, length, vocabulary). Second, causality: change the tokens after position 10, and the outputs at earlier positions must not change at all. Third, the first loss: after initialisation it must be close to $\ln V$, because a model that has learned nothing spreads the probability almost evenly. These tests live in `tests/test_llm.py` and run with every change.

## Work it out by hand

One head, three positions, and the scores $QK^\top/\sqrt{d}$ before the mask:

$$\begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 1 & 1 & 1 \end{bmatrix} \;\xrightarrow{\text{mask}}\; \begin{bmatrix} 1 & -\infty & -\infty \\ 0 & 1 & -\infty \\ 1 & 1 & 1 \end{bmatrix}$$

After a softmax on each row: the first row is $[1, 0, 0]$. The second is $[e^0, e^1]/(1+e) = [0.27, 0.73, 0]$. The third is $[1/3, 1/3, 1/3]$. The first position sees only itself and the last sees everyone. Notice that the score of 3 in the second row vanished completely: it would have given the second position information from the future.

## Try it in code

```python
import math
import torch
from torch.nn import functional as F
from labs.llm.model import GPT, Config

scores = torch.tensor([[1.0, 2, 0], [0, 1, 3], [1, 1, 1]])
mask = torch.ones(3, 3).tril().bool()
print(scores.masked_fill(~mask, float("-inf")).softmax(-1).round(decimals=2))

def attention_by_hand(q, k, v):
    length, width = q.shape[-2], q.shape[-1]
    s = q @ k.transpose(-2, -1) / math.sqrt(width)
    s = s.masked_fill(~torch.ones(length, length).tril().bool(), float("-inf"))
    return s.softmax(-1) @ v

torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 2, 8, 16).unbind(0)        # batch 2, 2 heads, 8 positions, width 16
print("same as PyTorch:", torch.allclose(attention_by_hand(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6))

model = GPT(Config(vocab=1000, context=32, width=64, layers=2, heads=4)).eval()
x = torch.randint(0, 1000, (4, 32))
y = x.clone(); y[:, 10:] = torch.randint(0, 1000, (4, 22))
with torch.no_grad():
    print("shape:", tuple(model(x).shape))
    print("earlier positions unchanged:", torch.equal(model(x)[:, :10], model(y)[:, :10]))
    _, loss = model(x[:, :-1], x[:, 1:])
print(f"first loss={loss.item():.2f} ln V={math.log(1000):.2f}")
```

```text
tensor([[1.0000, 0.0000, 0.0000],
        [0.2700, 0.7300, 0.0000],
        [0.3300, 0.3300, 0.3300]])
same as PyTorch: True
shape: (4, 32, 1000)
earlier positions unchanged: True
first loss=6.92 ln V=6.91
```

Every test passed: hand-written attention matches PyTorch's function, the earlier positions did not change, and the first loss is close to $\ln 1000$. Try removing `is_causal=True` from `model.py` and running the code: the causality test fails immediately.

## Common mistakes

- **Forgetting the causal mask.** Training loss close to zero and meaningless generation.
- **`view` and `transpose` in the wrong order.** It mixes heads with positions without any error message.
- **Dividing by $\sqrt{d}$ instead of $\sqrt{d_h}$.** Scores shrink too much and attention becomes uniform.
- **Computing the loss on all positions with unshifted targets.** The model learns to copy the current token.
- **Generating with a context longer than `context`.** The position table has no such position, so an index error appears.

## Exercises

**1.** Compute the second row of the worked example with no mask.

<details>
<summary>Solution</summary>

$[e^0, e^1, e^3]/(1 + e + e^3) = [0.04, 0.11, 0.84]$. Most of the attention goes to the future.

</details>

**2.** Your first loss is 25 with a vocabulary of 8192. What do you check first?

<details>
<summary>Solution</summary>

The initialisation. The expected loss is about 9. A loss of 25 means the first scores are far too large, usually because the weights were not initialised with a 0.02 deviation or the final normalisation is missing.

</details>

**3.** Why do we check that the earlier positions did not change with `torch.equal` and not `allclose`?

<details>
<summary>Solution</summary>

Because correct causality means later tokens never enter the computation, so the result is identical byte for byte. Any difference, however tiny, means a leak.

</details>

## Summary

- One `qkv` layer, heads via `view` and `transpose`, and built-in causal attention.
- Pre-LN in the block, and an output table tied to the token table.
- Test shape, causality and the first loss before any training.
- Compute the loss in `float32` even when training in `bfloat16`.

## References

1. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT)
2. PyTorch, [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
3. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
4. Dao et al. (2022), [FlashAttention](https://arxiv.org/abs/2205.14135)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/07-write-the-model.md) · [Previous: Estimate memory and time](../16-train-from-scratch/06-estimate-memory-and-time.md) · [Next: Write the trainer](../16-train-from-scratch/08-write-the-trainer.md)
<!-- /nav -->
