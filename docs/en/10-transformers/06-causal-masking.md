<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/06-causal-masking.md) · [Previous: The complete transformer block](../10-transformers/05-transformer-block.md) · [Next: BERT, GPT and T5](../10-transformers/07-encoder-decoder.md)
<!-- /nav -->

# Causal masking

## What you will learn

- Why the model must not see the future during training.
- How the causal mask works with a triangular matrix.
- An experiment: a model without a mask cheats to a near-zero loss and learns nothing useful.

## The problem

We train a language model to predict the next token at all positions at once: a 256-token sentence gives 256 examples in one pass. But attention links every position to every position, including those after it. If position 10 saw token 11, predicting it would be copying, not learning. And in real generation, token 11 has not been written yet.

## An everyday example

An exam where the student is handed the questions and the answers together. They will score full marks, but learn nothing, and in a real exam without answers they will fail. The causal mask covers the answers: each question sees only what came before it.

## The idea in a picture

```mermaid
flowchart LR
    subgraph M["Attention matrix with the mask"]
        R1["Position 1 sees: 1"]
        R2["Position 2 sees: 1, 2"]
        R3["Position 3 sees: 1, 2, 3"]
    end
    R1 --> T1["Predicts token 2"]
    R2 --> T2["Predicts token 3"]
    R3 --> T3["Predicts token 4"]
```

## Explanation

**The mask.** Before softmax we put $-\infty$ in every cell above the diagonal of the score matrix: cell $(i, j)$ where $j > i$. After softmax $e^{-\infty} = 0$, so position $i$ takes nothing from later positions, and each row's weights still sum to one over what came before.

**Why before softmax?** If we zeroed the weights after softmax, the row would no longer sum to one, and if we only zeroed the scores, zero is an ordinary score that gets a positive weight. Only negative infinity gives a weight of exactly zero.

**Leakage across layers.** The mask in every layer is necessary. Even if a single layer has no mask, future information leaks into the current position's representation, and later layers use it. So we test the property directly: change a later token and check that the outputs of earlier positions did not change.

**In code.** In `labs/llm/model.py` we pass `is_causal=True` to `F.scaled_dot_product_attention`, which applies the mask inside the fused operation without building a mask matrix in memory. Models such as BERT do not use the causal mask because they do not generate text, as we will see in the next lesson.

## Work it out by hand

The third row's scores in a 4-position sentence: $[1, 2, 0, 3]$. The mask makes them $[1, 2, 0, -\infty]$. Softmax: $e^1 = 2.72$, $e^2 = 7.39$, $e^0 = 1$, sum $11.11$. The weights are $[0.24, 0.67, 0.09, 0]$. The fourth position, with its large score of 3, took nothing.

## Try it in code

```python
import torch
from torch import nn
from labs.llm.model import GPT, Config

length = 5
mask = torch.ones(length, length, dtype=torch.bool).tril()
print("causal mask (1 = may look):\n", mask.int())

torch.manual_seed(0)
model = GPT(Config(vocab=50, context=16, width=32, layers=2, heads=2)).eval()
tokens = torch.randint(0, 50, (1, 10))
changed = tokens.clone()
changed[0, 7] = (changed[0, 7] + 1) % 50                        # change only the eighth token
with torch.no_grad():
    before, after = model(tokens)[0], model(changed)[0]
print("positions 0-6 unchanged after editing token 7:", torch.allclose(before[:7], after[:7]))
print("position 7 itself changed:", not torch.allclose(before[7], after[7]))

def train(causal, steps=300):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True)
    embed, position, out = nn.Embedding(10, 32), nn.Embedding(16, 32), nn.Linear(32, 10)
    parts = nn.ModuleList([embed, position, layer, out])
    optimizer = torch.optim.Adam(parts.parameters(), 3e-3)
    generator = torch.Generator().manual_seed(0)
    for step in range(steps):
        x = torch.randint(0, 10, (64, 16), generator=generator)     # random tokens: nothing to learn
        inputs = x[:, :-1]
        future = nn.Transformer.generate_square_subsequent_mask(15) if causal else None
        logits = out(layer(embed(inputs) + position(torch.arange(15)), src_mask=future, is_causal=causal))
        loss = nn.functional.cross_entropy(logits.reshape(-1, 10), x[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

cheat, honest = train(False), train(True)
print(f"random tokens, best possible honest loss ln(10) = {torch.log(torch.tensor(10.0)):.2f}")
print("without mask: loss far below ln(10), the model copies the answer:", cheat < 1.0)
print("with mask: loss stays near ln(10):", abs(honest - 2.30) < 0.1)
```

```text
causal mask (1 = may look):
 tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1]], dtype=torch.int32)
positions 0-6 unchanged after editing token 7: True
position 7 itself changed: True
random tokens, best possible honest loss ln(10) = 2.30
without mask: loss far below ln(10), the model copies the answer: True
with mask: loss stays near ln(10): True
```

The mask is a lower triangle. In the lab model, changing the eighth token did not change the outputs of earlier positions at all. The last experiment trains on random tokens that cannot be predicted: the best honest loss is $\ln 10 = 2.30$. The model without a mask dropped to 0.16 on our machine because it copies the next token from its input, while the masked model stayed at 2.31. A suspiciously low training loss is a warning sign, not success.

## Common mistakes

- **A mask in one layer and forgotten in another.** One leak is enough to spoil everything.
- **Zeroing weights after softmax.** The row no longer sums to one.
- **An inverted mask (upper triangle).** Each position then sees only the future.
- **Celebrating a training loss near zero.** Check for leakage first.
- **Shifting the targets wrongly.** The input is tokens 0 to $n-1$, the target 1 to $n$.

## Exercises

**1.** How many cells does the mask hide in a 4-position sentence?

<details>
<summary>Solution</summary>

The cells above the diagonal: $4 \times 3 / 2 = 6$ out of 16.

</details>

**2.** Row scores $[2, 2, 5]$ with the mask hiding the third. What are the weights?

<details>
<summary>Solution</summary>

$[0.5, 0.5, 0]$: the two remaining scores are equal.

</details>

**3.** Why was the best honest loss $\ln 10$?

<details>
<summary>Solution</summary>

Because the tokens are uniformly random over 10 values, so the best prediction is probability $1/10$ for each, whose negative log is $\ln 10$.

</details>

## Summary

- The causal mask stops each position from seeing what follows it.
- We put $-\infty$ before softmax so the weight becomes exactly zero.
- We tested that changing a later token does not change earlier outputs.
- Without a mask, we measured a loss of 0.16 on random tokens: cheating, not learning.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
3. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/06-causal-masking.md) · [Previous: The complete transformer block](../10-transformers/05-transformer-block.md) · [Next: BERT, GPT and T5](../10-transformers/07-encoder-decoder.md)
<!-- /nav -->
