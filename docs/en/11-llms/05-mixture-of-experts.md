<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/05-mixture-of-experts.md) · [Previous: KV cache](../11-llms/04-kv-cache.md) · [Next: Scaling laws](../11-llms/06-scaling-laws.md)
<!-- /nav -->

# Mixture of experts

## What you will learn

- The idea of mixture of experts: a large model of which only a part is used per token.
- The router and choosing the best one or two experts.
- An experiment: the router collapsing onto one expert, and fixing it with a balancing loss.

## The problem

A bigger model knows more, but every extra parameter is computed for every token, so cost grows with size. The idea of mixture of experts (MoE): replace the feed-forward network in each block with several "expert" networks, and a small router that picks only one or two experts per token. The model then has very many parameters, but little computation per token. Mixtral, DeepSeek-V3 and many large models today are built this way.

## An everyday example

A hospital with dozens of specialist doctors. Not every patient sees every doctor; the receptionist sends them to one or two doctors depending on their condition. The hospital has enormous expertise, but each visit costs only two doctors' time. And the well-known problem: if the receptionist started sending everyone to one famous doctor, that doctor would be swamped while the others sat idle.

## The idea in a picture

```mermaid
flowchart LR
    X["Token representation"] --> R["Router: a probability per expert"]
    R -->|"top 2"| E2["Expert 2"]
    R -->|"top 2"| E5["Expert 5"]
    R -.->|"not computed"| E1["Other experts"]
    E2 --> S["Weighted sum"]
    E5 --> S
```

## Explanation

**The router.** A small linear layer gives each token a score for each expert, then softmax. We take the top $k$ experts (usually 1 or 2), pass the token only to them, and combine their outputs with the router's weights. The router is trained with the model; nobody decides which expert handles which topic.

**Total and active parameters.** Mixtral 8×7B has about 47 billion total parameters, but with two experts out of eight, only about 13 billion are used per token. The computation resembles a 13-billion model, and the knowledge is closer to a larger one. But memory must hold all 47 billion, because any token may need any expert.

**Router collapse.** Early in training, some expert becomes slightly better by chance, so the router sends it more tokens, so it trains more, so it gets better: a feedback loop. The result is that one or two experts take everything and the rest are dead parameters. The fix is an extra balancing loss: multiply the fraction of tokens sent to each expert by the router's mean probability for it, and sum. This sum is smallest when the load is equal.

## Work it out by hand

8 experts, each a feed-forward network of 100 million parameters, with two chosen. Total expert parameters: $8 \times 100 = 800$ million, active per token: $2 \times 100 = 200$ million. The balancing loss with 4 experts and equal load: $4 \times \sum 0.25 \times 0.25 = 4 \times 0.25 = 1$. If everything went to one expert with probability 1: $4 \times 1 \times 1 = 4$.

## Try it in code

```python
import torch
from torch import nn

def data(n, generator):
    group = torch.randint(0, 4, (n,), generator=generator)
    x = torch.randn(n, 8, generator=generator)
    x[:, 0] = group.float() * 3                                  # the first feature reveals the group
    w = torch.randn(4, 8, generator=torch.Generator().manual_seed(42))
    return x, ((x * w[group]).sum(1) > 0).long()

class MoE(nn.Module):
    def __init__(self, experts=4, hidden=16):
        super().__init__()
        self.router = nn.Linear(8, experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Linear(hidden, 2)) for _ in range(experts))
    def forward(self, x):
        gate = self.router(x).softmax(-1)
        weight, chosen = gate.max(-1)                            # the single best expert per example
        out = torch.zeros(x.shape[0], 2)
        for e, expert in enumerate(self.experts):
            rows = chosen == e
            if rows.any():
                out[rows] = weight[rows, None] * expert(x[rows])
        return out, gate, chosen

def train(balance):
    torch.manual_seed(0)
    model = MoE()
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    generator = torch.Generator().manual_seed(0)
    for step in range(1500):
        x, y = data(128, generator)
        out, gate, chosen = model(x)
        share = torch.bincount(chosen, minlength=4).float() / len(chosen)
        balance_loss = 4 * (share * gate.mean(0)).sum()             # smallest when the load is equal
        loss = nn.functional.cross_entropy(out, y) + balance * balance_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = data(4000, torch.Generator().manual_seed(1))
    with torch.no_grad():
        out, _, chosen = model(x)
    return (out.argmax(1) == y).float().mean().item(), torch.bincount(chosen, minlength=4).float() / len(chosen)

model = MoE()
total = sum(p.numel() for p in model.parameters())
active = sum(p.numel() for p in model.router.parameters()) + sum(p.numel() for p in model.experts[0].parameters())
print(f"parameters: total {total}, active per example {active}")
for balance in (0.0, 0.1):
    accuracy, share = train(balance)
    print(f"balance weight {balance}: accuracy above 95%: {accuracy > 0.95} | "
          f"one expert takes over half: {share.max().item() > 0.5} | some expert unused: {share.min().item() < 0.02} | "
          f"every expert gets 15-35%: {bool(((share > 0.15) & (share < 0.35)).all())}")
```

```text
parameters: total 748, active per example 214
balance weight 0.0: accuracy above 95%: True | one expert takes over half: True | some expert unused: True | every expert gets 15-35%: False
balance weight 0.1: accuracy above 95%: True | one expert takes over half: False | some expert unused: False | every expert gets 15-35%: True
```

Each example uses 214 of 748 parameters: the router and one expert. Without a balancing loss, the router collapsed: on our machine one expert took 75% of examples, and another expert received none at all, meaning a quarter of the expert parameters were dead. With a small balancing loss, the load spread between 20% and 29% per expert, and accuracy stayed above 95% in both cases. Balance does not improve accuracy here, but it makes every parameter work, and in a real model across several GPUs it stops one GPU from becoming the bottleneck.

## Common mistakes

- **Computing MoE memory from active parameters.** All experts must be in memory.
- **Training MoE without a balancing loss.** The router collapses onto a few experts.
- **Thinking each expert specialises in a human topic.** Specialisation is usually in token patterns, not topics.
- **A balancing loss with too large a weight.** It forces an equal split that hurts quality.
- **Comparing MoE with a dense model by total parameters.** Compare compute per token and memory together.

## Exercises

**1.** 64 experts of 50 million parameters each, choosing 4. What are the total and active expert parameters?

<details>
<summary>Solution</summary>

Total $64 \times 50 = 3.2$ billion, active $4 \times 50 = 200$ million.

</details>

**2.** Compute the balancing loss for two experts with load $[0.9, 0.1]$ and mean probabilities $[0.8, 0.2]$.

<details>
<summary>Solution</summary>

$2 \times (0.9 \times 0.8 + 0.1 \times 0.2) = 2 \times 0.74 = 1.48$, above the 1 of perfect balance.

</details>

**3.** Why does collapse happen at all?

<details>
<summary>Solution</summary>

Because the expert chosen more often trains more, improves, and gets chosen even more: positive feedback.

</details>

## Summary

- MoE replaces the feed-forward network with experts and a router that picks a few.
- Many total parameters, little compute per token, memory for all.
- Without balance the router collapses; we measured one expert taking 75% and another nothing.
- The balancing loss spreads the load.

## References

1. Shazeer et al. (2017), [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
2. Fedus, Zoph & Shazeer (2021), [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
3. Jiang et al. (2024), [Mixtral of Experts](https://arxiv.org/abs/2401.04088)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/05-mixture-of-experts.md) · [Previous: KV cache](../11-llms/04-kv-cache.md) · [Next: Scaling laws](../11-llms/06-scaling-laws.md)
<!-- /nav -->
