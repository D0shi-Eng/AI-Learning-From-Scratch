<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/07-rnn-and-lstm.md) · [Previous: N-gram language models](../09-nlp/06-ngram-models.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# RNNs and LSTMs

## What you will learn

- The recurrent network (RNN): a memory passed from step to step.
- Why an RNN forgets, and how an LSTM fixes it with gates.
- A real memory experiment: when each remembers and when it fails.

## The problem

An N-gram model remembers two or three words. But a sentence's meaning can depend on a distant word: "The keys that I left on the kitchen table yesterday before the trip ... are missing." To know the verb is plural, we must remember "keys" across ten words. We need a model that reads words one after another and carries a memory with it.

## An everyday example

Reading a novel: you do not reread the book from the start with every page; you carry a summary in your head that updates with each sentence. But the summary is limited: details from chapter one fade if they were not important. A skilled reader decides what is worth remembering and what can be forgotten.

## The idea in a picture

```mermaid
flowchart LR
    X1["x₁"] --> H1["h₁"]
    H1 --> H2["h₂"]
    X2["x₂"] --> H2
    H2 --> H3["h₃"]
    X3["x₃"] --> H3
    H3 --> O["Prediction"]
```

## Explanation

**RNN.** At each step, the network takes the current word $x_t$ and the previous state $h_{t-1}$ and computes a new state: $h_t = \tanh(W x_t + U h_{t-1} + b)$. The same weights at every step. The state $h_t$ is the memory of everything read so far, compressed into a fixed-length vector.

**Forgetting.** To learn, the gradient flows back through every step, multiplied by $U$ and the derivative of $\tanh$ at each one. This is the vanishing gradient we saw in deep networks, but here the depth is the sentence length. After twenty steps, almost nothing from the first word arrives, so the network does not learn that it matters.

**LSTM.** It adds a "memory cell" $c_t$ passed from step to step by addition rather than multiplication, with three gates between 0 and 1: the forget gate decides how much of the old memory to keep, the input gate how much new to add, and the output gate how much to reveal. If the forget gate stays near 1, information and gradient pass through many steps without vanishing, as with a residual connection.

**The experiment.** A simple task that measures memory alone: the first token in the sequence is 0 or 1, then random noise of length $L$ follows, and at the end the network must say what the first token was. Guessing gives 50%. We try $L$ of 5, 20 and 50, with the same size and training.

## Work it out by hand

If each RNN step's derivative is about 0.7, then after 20 steps $0.7^{20} = 0.0008$ of the gradient arrives, and after 50 steps $0.7^{50} = 1.8 \times 10^{-8}$. In an LSTM, if the forget gate is 0.98, after 20 steps $0.98^{20} = 0.67$ of the memory remains, and after 50 steps $0.98^{50} = 0.36$. But the network must learn to keep the gate near one, which gets harder as the distance grows.

## Try it in code

```python
import torch
from torch import nn

def task(n, length, generator):
    x = torch.randint(2, 10, (n, length), generator=generator)    # noise from tokens 2 to 9
    first = torch.randint(0, 2, (n,), generator=generator)
    x[:, 0] = first
    return x, first

class Reader(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.rnn = (nn.LSTM if kind == "lstm" else nn.RNN)(16, 32, batch_first=True)
        self.out = nn.Linear(32, 2)
    def forward(self, x):
        states, _ = self.rnn(self.embed(x))
        return self.out(states[:, -1])            # decide from the last state only

results = {}
for length in (5, 20, 50):
    for kind in ("rnn", "lstm"):
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(0)
        model = Reader(kind)
        optimizer = torch.optim.Adam(model.parameters(), 3e-3)
        for step in range(600):
            x, y = task(64, length, generator)
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        x, y = task(1000, length, torch.Generator().manual_seed(1))
        with torch.no_grad():
            results[kind, length] = (model(x).argmax(1) == y).float().mean().item()

for length in (5, 20, 50):
    verdict = lambda a: "remembers" if a > 0.95 else "guesses" if a < 0.6 else "partly"
    print(f"distance {length:2}: rnn {verdict(results['rnn', length])}, lstm {verdict(results['lstm', length])}")
```

```text
distance  5: rnn remembers, lstm remembers
distance 20: rnn guesses, lstm remembers
distance 50: rnn guesses, lstm guesses
```

At distance 5 both networks remember. At distance 20 the RNN failed and fell back to guessing (48.7% on our machine), while the LSTM remembered perfectly (100%). At distance 50 both failed within 600 training steps. The LSTM extended memory a lot but did not make it unlimited. And reading word after word is slow and cannot be parallelised, because each step waits for the previous one. These two problems led to the idea of attention in the next module: letting every word look at all previous words directly.

## Common mistakes

- **Using all states instead of the last by accident.** `states` holds one state per step.
- **Forgetting `batch_first=True`.** PyTorch expects length first by default.
- **Very long sequences without gradient clipping.** Gradients may explode instead of vanishing.
- **Judging memory from a task solvable by local statistics.** Design a task that truly needs memory.
- **Thinking an LSTM remembers any distance.** We measured it failing at 50.

## Exercises

**1.** How many parameters in `nn.RNN(16, 32)`?

<details>
<summary>Solution</summary>

$W$: $32 \times 16$, $U$: $32 \times 32$, and two biases of 32: $512 + 1024 + 64 = 1600$.

</details>

**2.** And why is an LSTM of the same size four times larger?

<details>
<summary>Solution</summary>

Because it computes four things with same-shaped weights: three gates and the candidate value, so $4 \times 1600 = 6400$.

</details>

**3.** A forget gate fixed at 0.9. How much memory remains after 30 steps?

<details>
<summary>Solution</summary>

$0.9^{30} = 0.042$, about 4%.

</details>

## Summary

- An RNN reads step by step and carries a state.
- The gradient vanishes across steps, so an RNN forgets.
- An LSTM protects memory with gates and addition instead of multiplication.
- We measured: at distance 20 the RNN guesses and the LSTM remembers; at 50 both fail.

## References

1. Elman (1990), [Finding Structure in Time](https://doi.org/10.1207/s15516709cog1402_1)
2. Hochreiter & Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735)
3. Bengio, Simard & Frasconi (1994), [Learning long-term dependencies with gradient descent is difficult](https://doi.org/10.1109/72.279181)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/07-rnn-and-lstm.md) · [Previous: N-gram language models](../09-nlp/06-ngram-models.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
