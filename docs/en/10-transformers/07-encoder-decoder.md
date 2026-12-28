<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/07-encoder-decoder.md) · [Previous: Causal masking](../10-transformers/06-causal-masking.md) · [Next: Efficient attention](../10-transformers/08-efficient-attention.md)
<!-- /nav -->

# BERT, GPT and T5

## What you will learn

- Three families of transformers: the encoder (BERT), the decoder (GPT) and the encoder-decoder (T5).
- The essential difference: who sees whom, and what the training objective is.
- An experiment: filling in a word in the middle, where bidirectional attention wins.

## The problem

The same block builds models with very different purposes. A model classifying messages as spam or not needs to understand the whole text at once. A model that writes must generate word after word. A model that translates reads a whole sentence and then writes another. The difference between them is not in the block, but in the mask and the training objective.

## An everyday example

Three students: the first reads a whole text then answers comprehension questions, going back to any part at will (the encoder). The second writes a story without a draft, word after word without seeing what comes next (the decoder). The third is a translator: reads the whole source, then writes the translation word by word while looking at the source (the encoder-decoder).

## The idea in a picture

```mermaid
flowchart LR
    subgraph E["Encoder BERT"]
        E1["Every position sees all"]
    end
    subgraph D["Decoder GPT"]
        D1["Every position sees the past"]
    end
    subgraph ED["Encoder-decoder T5"]
        ED1["Encoder for the input"] -->|"cross-attention"| ED2["Decoder for the output"]
    end
```

## Explanation

**The encoder (BERT, 2018).** Bidirectional attention without a mask: every word sees the whole sentence. It is trained by hiding about 15% of the words and predicting them from context on both sides (Masked Language Modeling). Excellent for understanding: classification, entity extraction and semantic search. It does not naturally generate text, because it is used to seeing the following words.

**The decoder (GPT).** A causal mask and one objective: the next token. Every text in the world is unlabelled training data. With scale it became clear that this simple objective is enough for the model to learn understanding too, so most large models today are decoder-only, including our model in module 16.

**The encoder-decoder (the original transformer and T5).** A bidirectional encoder reads the input, and a causal decoder generates the output. Each decoder block has a third attention layer, "cross-attention": queries from the decoder, keys and values from the encoder's output. T5 treated every task as text-to-text: "translate to German: ..." or "summarise: ...". It is still strong at translation and summarisation, and speech models such as Whisper use it.

## Work it out by hand

A 4-word sentence. The encoder: the whole attention matrix is allowed, 16 cells. The decoder: only the lower triangle, $4 \times 5 / 2 = 10$ cells. An encoder-decoder with input 4 and output 3: self-attention in the encoder 16, in the decoder $3 \times 4 / 2 = 6$, and cross-attention $3 \times 4 = 12$ because every output word sees every input word.

## Try it in code

```python
import torch
from torch import nn

full = torch.ones(4, 4, dtype=torch.int)
print("encoder (BERT) may look:\n", full)
print("decoder (GPT) may look:\n", full.tril())
print("cross-attention, 3 output words x 4 input words:\n", torch.ones(3, 4, dtype=torch.int))

def batch(n, generator):
    x = torch.randint(1, 10, (n, 9), generator=generator)
    target = (x[:, 3] + x[:, 5]) % 10            # the hidden word depends on both neighbours
    x[:, 4] = 0                                  # 0 is the [MASK] token
    return x, target

def fill_middle(causal):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True)
    embed, position, out = nn.Embedding(10, 32), nn.Embedding(9, 32), nn.Linear(32, 10)
    parts = nn.ModuleList([embed, position, layer, out])
    optimizer = torch.optim.Adam(parts.parameters(), 3e-3)
    future = nn.Transformer.generate_square_subsequent_mask(9) if causal else None
    run = lambda x: out(layer(embed(x) + position(torch.arange(9)), src_mask=future, is_causal=causal))[:, 4]
    generator = torch.Generator().manual_seed(0)
    for step in range(2000):
        x, y = batch(64, generator)
        loss = nn.functional.cross_entropy(run(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = batch(1000, torch.Generator().manual_seed(1))
    with torch.no_grad():
        return (run(x).argmax(1) == y).float().mean().item()

both_sides, left_only = fill_middle(False), fill_middle(True)
print("bidirectional fills the middle word:", both_sides > 0.95)
print("causal can only guess (chance is 10%):", left_only < 0.2)
```

```text
encoder (BERT) may look:
 tensor([[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]], dtype=torch.int32)
decoder (GPT) may look:
 tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
cross-attention, 3 output words x 4 input words:
 tensor([[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]], dtype=torch.int32)
bidirectional fills the middle word: True
causal can only guess (chance is 10%): True
```

The same block and the same training; the only difference is the mask. The hidden word is the sum of its two neighbours, and the right neighbour comes after it. The bidirectional model sees it and solved the task with perfect accuracy on our machine, while the causal model did not see it and stayed near chance (9%). This is why BERT excels at understanding tasks where later context matters, and why it is not suited to generation.

## Common mistakes

- **Using BERT to generate text.** It was not trained to predict from the left only.
- **Using a causal model for embeddings by taking the first token.** The first token saw nothing; take the last or the mean.
- **Forgetting cross-attention in the decoder.** It becomes a language model that ignores the input.
- **Thinking decoders cannot understand.** Current large models are decoders and understand well.
- **Masking the same words every epoch for BERT.** Random masking each time gives more examples.

## Exercises

**1.** Which family would you choose to classify customer reviews quickly on a CPU?

<details>
<summary>Solution</summary>

A small encoder such as BERT or a derivative: it reads the text fully in one pass, without generating.

</details>

**2.** How many cross-attention cells for an input of 100 tokens and an output of 20?

<details>
<summary>Solution</summary>

$20 \times 100 = 2000$ per head in each layer.

</details>

**3.** Why was the causal model's accuracy close to 10%?

<details>
<summary>Solution</summary>

Because it cannot see the right neighbour, and its sum with the left one modulo 10 is uniform, so it can only guess among 10 values.

</details>

## Summary

- The encoder sees everything and is trained by masking words: for understanding.
- The decoder sees the past and is trained on the next token: for generation, and most large models today.
- The encoder-decoder reads then writes through cross-attention: for translation and speech.
- We measured: filling the middle succeeds bidirectionally and fails causally.

## References

1. Devlin et al. (2018), [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
2. Raffel et al. (2019), [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
3. Radford et al. (2022), [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/07-encoder-decoder.md) · [Previous: Causal masking](../10-transformers/06-causal-masking.md) · [Next: Efficient attention](../10-transformers/08-efficient-attention.md)
<!-- /nav -->
