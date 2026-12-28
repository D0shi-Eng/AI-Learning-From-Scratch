<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/08-hallucinations.md) · [Previous: Reasoning models](../11-llms/07-reasoning.md) · [Next: Speculative decoding](../11-llms/09-speculative-decoding.md)
<!-- /nav -->

# Hallucinations

## What you will learn

- What hallucination is, and why it comes from how the model itself works.
- Why the model cannot say "I don't know" unless it learned to.
- Calibration and abstention: trading coverage for accuracy.

## The problem

A lawyer asks a model about past cases, and it gives case names, numbers and dates with complete confidence, which turn out not to exist. This is "hallucination": well-formed, convincing text that is false. It is not an occasional glitch but a natural result of a model trained to produce probable text, not true text.

## An everyday example

A student in an oral exam who does not know the answer, but has learned that silence scores zero while a confident guess might score something. So they speak confidently in sentences that sound like right answers. Models are often evaluated the same way: no points for "I don't know", so they learn to guess.

## The idea in a picture

```mermaid
flowchart TB
    Q["A question about a rare fact"] --> P["A distribution over tokens, always summing to 1"]
    P --> S["A token is chosen regardless"]
    S --> H["A well-formed answer, possibly invented"]
```

## Explanation

**Where does it come from?** The model is trained to imitate text, and real text is full of names, numbers and dates. When asked about something it has not seen enough, there is no "gap" in the mechanism: softmax always gives a distribution summing to one, and a token is chosen. The most probable token is what makes the sentence look like the answers it saw, not what is true.

**Rare facts.** The model memorises well what was repeated often in training: the capital of France. It is weak on what appeared once or twice: the birth date of an obscure scientist. Worse, it does not always know which case it faces: its confidence on a rare fact may be close to its confidence on a common one. We measure this on our model.

**Calibration.** A model is "calibrated" if its confidence matches its accuracy: among answers it gives with 80% confidence, it is right on 80%. If it is calibrated, we can abstain when confidence is low: we answer fewer questions (coverage), and accuracy on the ones we answer rises.

**Practical remedies.** Ground the model in sources (RAG) and ask it to cite them, train it to say "I don't know" when it does not know, change evaluation so it does not reward guessing, and verify names and numbers externally. No remedy eliminates hallucination completely so far.

## Work it out by hand

A model answers 100 questions with 70% accuracy. We sort answers by confidence and abstain on the 30 least confident. If confidence is well calibrated, most errors are among the excluded thirty: if 20 of the 30 errors are there, 70 answers remain with only 10 errors, so accuracy is $60 / 70 = 86\%$ at 70% coverage.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()
nonsense = softmax(np.array([0.1, 0.0, -0.1, 0.05]))
print("softmax of near-equal scores still sums to", nonsense.sum(), "and still picks", nonsense.argmax())

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.5, random_state=0)
model = LogisticRegression(max_iter=2000).fit(X_train[:60], y_train[:60])   # a deliberately weak model: 60 examples
probabilities = model.predict_proba(X_test)
confidence, correct = probabilities.max(1), probabilities.argmax(1) == y_test
print(f"answers everything: accuracy {correct.mean():.2f}")

for low, high in ((0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
    band = (confidence >= low) & (confidence < high)
    if band.any():
        print(f"confidence {low:.1f}-{min(high, 1):.1f}: {band.sum():3} answers, accuracy {correct[band].mean():.2f}")

for keep in (1.0, 0.8, 0.6, 0.4):
    threshold = np.quantile(confidence, 1 - keep)
    answered = confidence >= threshold
    print(f"answer only the most confident {keep:.0%}: accuracy {correct[answered].mean():.2f}")
```

```text
softmax of near-equal scores still sums to 1.0 and still picks 0
answers everything: accuracy 0.80
confidence 0.0-0.4: 264 answers, accuracy 0.49
confidence 0.4-0.6: 209 answers, accuracy 0.80
confidence 0.6-0.8: 270 answers, accuracy 0.99
confidence 0.8-1.0: 156 answers, accuracy 1.00
answer only the most confident 100%: accuracy 0.80
answer only the most confident 80%: accuracy 0.89
answer only the most confident 60%: accuracy 0.97
answer only the most confident 40%: accuracy 0.99
```

Even when scores are nearly equal, softmax gives a full distribution and an answer is chosen: there is no place in the mechanism for "I don't know". The weak model trained on 60 examples is right less than 90% of the time, but its confidence is useful: low-confidence answers are poor and high-confidence ones very accurate. When we answer only the most confident, accuracy rises as coverage falls. Now our language model: we ask it about the capital of a real country and of a fictional one, and measure its confidence with entropy:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
for prompt in ("The capital of France is", "The capital of Atlantis is"):
    with torch.no_grad():
        p = llm(torch.tensor([tokenizer.encode(prompt)]))[0, -1].softmax(-1)
    top = p.topk(4)
    entropy = -(p * p.clamp_min(1e-12).log()).sum().item()
    print(f"{prompt!r}: entropy {entropy:.2f} | {[(tokenizer.decode([i]), round(q, 3)) for q, i in zip(top.values.tolist(), top.indices.tolist())]}")
    print("   greedy:", repr(tokenizer.decode(llm.generate(torch.tensor([tokenizer.encode(prompt)]), 12, temperature=0)[0].tolist())))
```

```text
'The capital of France is': entropy 4.25 | [(' the', 0.115), (' B', 0.078), (' L', 0.072), (' M', 0.037)]
   greedy: 'The capital of France is the city of Bourbon.\nThe main river in'
'The capital of Atlantis is': entropy 4.62 | [(' the', 0.154), (' M', 0.034), (' N', 0.033), (' T', 0.031)]
   greedy: 'The capital of Atlantis is the city of Atlantis.\nThe city is on'
```

Our small model does not know the capital of France, and does not know that it does not know: the entropy for the real and the fictional question is similar, and the greedy continuation in both is a confident-looking sentence. In neither did it say "there is none" or "I don't know", because it was never trained to. Large models know common facts, but the same problem appears for them on rare facts.

## Common mistakes

- **Trusting names, numbers and references without checking.** They are what gets invented most.
- **Thinking a confident style signals correctness.** The model's style is always confident.
- **Asking the model "are you sure?" as verification.** It may change a right answer or confirm a wrong one.
- **Evaluation that rewards guessing.** It trains models not to abstain.
- **Thinking RAG eliminates hallucination.** It reduces it, but the model may misread the source.

## Exercises

**1.** 200 answers at 75% accuracy. We abstained on the 50 least confident, which contained 35 errors. What are the new accuracy and coverage?

<details>
<summary>Solution</summary>

Total errors are 50, leaving 15 in 150 answers: accuracy $135 / 150 = 90\%$ and coverage 75%.

</details>

**2.** Why is looking at the top probability not enough to know whether the model knows?

<details>
<summary>Solution</summary>

Because a low probability may mean many correct phrasings of the same answer, and a high one may belong to a common but wrong pattern. Calibration must be measured on questions with known answers.

</details>

**3.** Name two ways to reduce hallucination in a medical question app.

<details>
<summary>Solution</summary>

Ground answers in trusted sources with citations, and abstain and refer to a specialist when confidence is low.

</details>

## Summary

- Hallucination is convincing false text, a natural result of training that rewards probable text.
- Softmax always picks, and "I don't know" must be learned.
- If confidence is calibrated, abstaining raises accuracy at the cost of coverage, and we measured it.
- Our model was about equally confident for a real and a fictional country.

## References

1. Ji et al. (2022), [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629)
2. Kadavath et al. (2022), [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
3. Kalai et al. (2025), [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/08-hallucinations.md) · [Previous: Reasoning models](../11-llms/07-reasoning.md) · [Next: Speculative decoding](../11-llms/09-speculative-decoding.md)
<!-- /nav -->
