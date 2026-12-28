<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/05-new-architectures.md) · [Previous: Reproducibility](../26-research/04-reproducibility.md) · [Next: Writing and publishing](../26-research/06-writing-and-publishing.md)
<!-- /nav -->

# How to invent an architecture

## What you will learn

- How new architectures are born: from the structure of the problem, not from adding layers.
- Inductive bias: what a design assumes about the data before seeing it.
- A complete experiment: a task where a fully connected and a convolutional network fail, and a small module designed for it succeeds with a hundred times fewer parameters.

## The problem

Every famous architecture came from a question: why do current methods fail on this particular problem? Convolutional networks came because images have local patterns that repeat everywhere. Recurrent networks came because text is a sequence. Attention came because a word may depend on a very distant word. Many beginners think innovation means "adding layers and ideas". In truth the most successful ideas are the simplest: a structure that matches the shape of the problem.

## An everyday example

A key and a lock. You can try to open the lock with a huge set of general tools, and may succeed after enormous effort, or may not. Or you look at the shape of the lock itself, and make a small key that matches it, and it opens at once. A good architecture is a key designed for the shape of the problem: small, but matching.

## The idea in a picture

```mermaid
flowchart LR
    F["Failure: current models do not generalise"] --> W["Why? What is the problem's structure?"]
    W --> H["Hypothesis: the task is a distant comparison of two tokens"]
    H --> D["Design: a module comparing the first token with all tokens"]
    D --> T["Test: generalisation, parameters, ablation"]
```

## Explanation

**Inductive bias.** Every architecture carries assumptions. The fully connected network assumes nothing: every input connects to everything with its own weight. This is flexible, but needs huge data to discover the structure itself, otherwise it memorises the examples. The convolutional network assumes what matters is local (a small window) and repeated in every position. If that assumption is right, it learns quickly with little data. If it is wrong, it fails however long you train it.

**From failure to design.** Take a task: a sequence of 24 tokens, and the question "does the first token repeat anywhere later?". The fully connected network must learn the comparison for each pair of positions and each value separately. The convolutional one sees only neighbours, so it cannot compare position one with position twenty directly. The task's true structure: "compare one token with all tokens, and take the strongest". This is exactly like attention (module 10): a query comparing itself with keys. So we design a small module doing only this: an embedding, then a similarity between the first token and each token, then the maximum similarity.

**Design rules.** Start with a real, measured failure, not a pretty idea. Formulate a hypothesis about the cause. Design the smallest module that tests the hypothesis. Then compare fairly (lesson 03): the same data, the same number of training steps, on test data nobody has seen. And finally ask: does the idea work beyond the task it was designed for? Attention succeeded because "long-range comparison" is a general structure in language, not one task.

## Work it out by hand

The designed module: an embedding of 34 values × 16 dimensions = 544 numbers, then a linear layer from one number to two classes: two weights and two biases = 4. Total 548. And the fully connected network: the embedding 544, then $24 \times 16 = 384$ inputs to 128 neurons: $384 \times 128 + 128 = 49{,}280$, then $128 \times 2 + 2 = 258$. Total $50{,}082$: about 91 times larger.

## Try it in code

```python
import torch
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
LENGTH, VOCAB = 24, 34                                                # about half the sequences repeat the first token

def make_data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (n, LENGTH), generator=g)
    return x, (x[:, 1:] == x[:, :1]).any(1).long()                    # does the first token appear again?

x_train, y_train = make_data(4000, 0)
x_test, y_test = make_data(2000, 1)

class Dense(nn.Module):                                               # no assumptions: each position with its own weight
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(LENGTH * 16, 128), nn.ReLU(), nn.Linear(128, 2))
    def forward(self, x):
        return self.net(self.embed(x))

class Convolutional(nn.Module):                                       # assumption: what matters is local
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.conv = nn.Sequential(nn.Conv1d(16, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1), nn.ReLU())
        self.out = nn.Linear(64, 2)
    def forward(self, x):
        return self.out(self.conv(self.embed(x).transpose(1, 2)).max(2).values)

class FirstTokenMatch(nn.Module):                                     # assumption: the task compares one token with all
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.out = nn.Linear(1, 2)
    def forward(self, x):
        z = self.embed(x)
        similarity = (z[:, 1:] * z[:, :1]).sum(-1) / 4                # one query against all keys, like attention
        return self.out(similarity.max(1, keepdim=True).values)

def train(model, steps=600):
    optimiser = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):                                            # same steps and batches for every model: a fair comparison
        batch = torch.randint(0, len(x_train), (128,))
        optimiser.zero_grad()
        nn.functional.cross_entropy(model(x_train[batch]), y_train[batch]).backward()
        optimiser.step()
    with torch.no_grad():
        return [(model(x).argmax(1) == y).float().mean().item() for x, y in ((x_train, y_train), (x_test, y_test))]

results = {}
for design in (Dense, Convolutional, FirstTokenMatch):
    torch.manual_seed(0)
    model = design()
    results[design.__name__] = (sum(p.numel() for p in model.parameters()), *train(model))
    print(f"{design.__name__:16} {results[design.__name__][0]:6,} parameters")

dense, conv, match = results["Dense"], results["Convolutional"], results["FirstTokenMatch"]
print("\nDense memorises: train above 0.95, test below 0.6:", dense[1] > 0.95 and dense[2] < 0.6)
print("Convolutional cannot compare distant tokens: test below 0.6:", conv[2] < 0.6)
print("FirstTokenMatch generalises: test above 0.95:", match[2] > 0.95)
print(f"Dense has {dense[0] / match[0]:.0f} times the parameters of FirstTokenMatch")
```

```text
Dense            50,082 parameters
Convolutional    16,162 parameters
FirstTokenMatch     548 parameters

Dense memorises: train above 0.95, test below 0.6: True
Convolutional cannot compare distant tokens: test below 0.6: True
FirstTokenMatch generalises: test above 0.95: True
Dense has 91 times the parameters of FirstTokenMatch
```

The hand calculation matches: 548 parameters against 50,082, about 91 times. And the results tell the whole story: the fully connected network memorised nearly all training examples, but on the test it is at chance level: it learned the examples, not the rule. The convolutional one is the same: its local windows do not see the first position and a distant position together. The small module, designed for the task's structure, generalised almost perfectly, with about a hundred times fewer parameters, and in the same steps. Success did not come from size, but from matching the assumption to the problem. And this is exactly the story that made attention the foundation of transformers.

## Common mistakes

- **Adding layers instead of understanding the failure.** Size does not fix a wrong assumption.
- **Judging by training accuracy.** The fully connected network memorised 100% and learned nothing.
- **An unfair comparison.** More steps or more tuning for the new model.
- **An architecture for one task only.** Ask whether the structure is general.
- **No ablation study.** Which part of your design caused the success?

## Exercises

**1.** How many parameters in an embedding with 1,000 values and 64 dimensions?

<details>
<summary>Solution</summary>

$1{,}000 \times 64 = 64{,}000$.

</details>

**2.** What is the convolutional network's inductive bias, and when is it wrong?

<details>
<summary>Solution</summary>

That what matters is local patterns repeated in every position; it is wrong when the task depends on distant relations or on absolute position.

</details>

**3.** Why was the fully connected network's 100% training accuracy misleading?

<details>
<summary>Solution</summary>

Because it memorised 4,000 examples with 50 thousand parameters, without learning the rule, so it fell to chance on new examples.

</details>

## Summary

- A new architecture starts from a measured failure and an understanding of the problem's structure.
- Every design carries assumptions; the right assumption replaces size.
- We measured: a matching module with 548 parameters generalised, and the two bigger networks memorised without generalising.

## References

1. Battaglia et al. (2018), [Relational inductive biases, deep learning, and graph networks](https://arxiv.org/abs/1806.01261)
2. LeCun et al. (1998), [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791)
3. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/05-new-architectures.md) · [Previous: Reproducibility](../26-research/04-reproducibility.md) · [Next: Writing and publishing](../26-research/06-writing-and-publishing.md)
<!-- /nav -->
