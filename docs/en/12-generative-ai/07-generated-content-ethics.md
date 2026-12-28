<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/07-generated-content-ethics.md) · [Previous: Video generation](../12-generative-ai/06-video-generation.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Generated content and detecting it

## What you will learn

- The risks of generated content: fakes, misinformation, copyright and bias.
- Why "is this generated?" detectors do not work reliably.
- Statistical watermarks in text: how they work, and measuring their detection.

## The problem

Anyone can now generate a realistic image of an event that never happened, a voice imitating a real person, or thousands of fake articles in an hour. The practical question: how do we know content is generated? And what is the responsibility of those who build these models and those who use them? Technical tools help, but they are not a complete solution.

## An everyday example

Banknotes: nobody relies on people spotting fakes by eye. The bank adds hidden marks at printing: a security thread, a watermark, colour-shifting ink. Checking looks for these marks, not for "what a fake note looks like". A watermark in generated content applies the same idea: the generator adds it, and the checker looks for it.

## The idea in a picture

```mermaid
flowchart LR
    P["Previous token"] --> H["Hash: splits the vocabulary into green and red"]
    H --> B["The generator nudges green scores up"]
    B --> T["Text that looks normal"]
    T --> D["The checker counts green tokens: z-score"]
```

## Explanation

**The risks.** Deepfakes of real people without their consent, political and media misinformation, voice fraud, infringing the rights of artists and writers whose work models were trained on, and repeating biases in the data: a model that always draws a "doctor" as a man. Some of these are legal issues, some ethical, and laws are changing quickly in many countries.

**General detectors.** Classifiers that try to tell "did a model write this?" from the text alone. Their problem is that models keep improving, small edits fool them, and worst of all they accuse genuine human writing, especially by non-native speakers. They should never be used alone to accuse anyone.

**Watermarks.** A stronger method, but it needs the model maker's cooperation. When generating each token, we use the previous token to split the vocabulary randomly into two halves, "green" and "red", and add a small amount $\delta$ to the green scores. The text stays natural, but its share of green tokens is above one half. The checker knows the splitting rule, counts the green tokens and computes a z-score: how many standard deviations the share is from the half expected in human text.

**Provenance.** For images and video, standards such as C2PA add a digitally signed record of origin and edits to the file. Many platforms require disclosure of generated content. And the rule for you as a developer: do not generate content impersonating a real person, disclose generated content, and respect data licences.

## Work it out by hand

A 200-token text, with green being half the vocabulary. In human text we expect 100 green tokens, with standard deviation $\sqrt{200 \times 0.5 \times 0.5} = 7.07$. We found 140 green tokens: $z = (140 - 100) / 7.07 = 5.7$. The chance of this by accident in human text is below one in a hundred million. If we found 105: $z = 0.7$, no evidence.

## Try it in code

```python
import numpy as np

VOCAB, LENGTH, DELTA = 1000, 200, 2.0

def green(previous):
    return np.random.default_rng(previous).permutation(VOCAB) < VOCAB // 2   # a split that depends only on the previous token

def write(rng, watermark):
    logits = rng.normal(0, 1, VOCAB)                       # the "model's" fixed preferences for this text
    tokens = [int(rng.integers(VOCAB))]
    for _ in range(LENGTH - 1):
        scores = logits + rng.normal(0, 1, VOCAB)
        if watermark:
            scores = scores + DELTA * green(tokens[-1])
        p = np.exp(scores - scores.max())
        tokens.append(int(rng.choice(VOCAB, p=p / p.sum())))
    return tokens

def z_score(tokens):
    hits = sum(green(a)[b] for a, b in zip(tokens, tokens[1:]))
    n = len(tokens) - 1
    return (hits - n / 2) / np.sqrt(n / 4)

rng = np.random.default_rng(0)
human = [z_score(write(rng, False)) for _ in range(200)]
marked = [z_score(write(rng, True)) for _ in range(200)]
threshold = 4.0
print(f"z-score: plain texts mean {np.mean(human):.1f}, watermarked texts mean {np.mean(marked):.1f}")
print(f"threshold z > {threshold}: plain texts wrongly flagged {np.mean(np.array(human) > threshold):.0%}, watermarked texts caught {np.mean(np.array(marked) > threshold):.0%}")

edited = write(np.random.default_rng(7), True)
for share in (0.0, 0.25, 0.5):
    copy = list(edited)
    swap = np.random.default_rng(1).random(LENGTH) < share
    copy = [int(np.random.default_rng(i).integers(VOCAB)) if s else t for i, (t, s) in enumerate(zip(copy, swap))]
    print(f"after replacing {share:.0%} of the tokens: z = {z_score(copy):.1f}")
```

```text
z-score: plain texts mean -0.1, watermarked texts mean 10.7
threshold z > 4.0: plain texts wrongly flagged 0%, watermarked texts caught 100%
after replacing 0% of the tokens: z = 10.1
after replacing 25% of the tokens: z = 6.7
after replacing 50% of the tokens: z = 3.3
```

Plain texts give a z-score around zero, watermarked texts around ten. With a threshold of 4, no plain text out of two hundred was flagged, and every watermarked text was caught. But the watermark is not robust: replacing a quarter of the tokens lowers z clearly, and replacing half takes it below the detection threshold, because each replaced token breaks two pairs. Paraphrasing with another model usually erases the mark. So watermarking is one tool among several, not a guarantee.

## Common mistakes

- **Accusing someone based on a general detector.** The error rate is high and unfair to non-native speakers.
- **Thinking a watermark cannot be removed.** Paraphrasing removes it.
- **Generating images or voices of real people without consent.** Real harm, possibly a crime.
- **Ignoring training-data licences.** Authors' rights are a live legal issue.
- **Publishing generated content without disclosure.** It misleads the public and breaks many platforms' policies.

## Exercises

**1.** A 100-token text has 65 green tokens. What is the z-score?

<details>
<summary>Solution</summary>

Expected 50 and deviation $\sqrt{25} = 5$: $z = 15 / 5 = 3$.

</details>

**2.** Why does a watermark need relatively long text?

<details>
<summary>Solution</summary>

Because z grows with the square root of the length: in very short text the difference in green count is not enough to rule out chance.

</details>

**3.** What is the difference between a watermark and the C2PA standard?

<details>
<summary>Solution</summary>

The watermark is hidden statistically in the content itself, while C2PA is a signed record attached to the file documenting its origin and edits.

</details>

## Summary

- Generated content carries risks of fakes, misinformation, rights and bias.
- General detectors are unreliable and must not be used alone to accuse.
- A statistical watermark is detected with a z-score, and we measured full detection with no false accusation.
- Heavy editing weakens it, so it is a tool, not a guarantee.

## References

1. Kirchenbauer et al. (2023), [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226)
2. Liang et al. (2023), [GPT detectors are biased against non-native English writers](https://arxiv.org/abs/2304.02819)
3. C2PA, [Coalition for Content Provenance and Authenticity](https://c2pa.org/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/07-generated-content-ethics.md) · [Previous: Video generation](../12-generative-ai/06-video-generation.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
