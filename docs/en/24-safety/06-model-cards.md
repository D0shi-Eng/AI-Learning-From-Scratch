<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/06-model-cards.md) · [Previous: Interpretability](../24-safety/05-interpretability.md) · [Next: Sense, plan, act](../25-robotics-and-world-models/01-sense-plan-act.md)
<!-- /nav -->

# Model cards and responsibility

## What you will learn

- What a model card is: a short document saying what the model does, for whom, and where it fails.
- The essential sections: intended use, data, performance per slice, limitations, and risks.
- Generating a card from the measurements themselves, so the document says nothing that was not measured.

## The problem

You published a model classifying handwritten digits on a public platform. A banking company downloaded it to read cheques, and another developer used it to read licence plate numbers from cameras. The model was trained for neither, and nobody measured its performance on them. Nobody lied, but nobody said either whom the model was designed for and where it fails. Medicines come with a leaflet: the use, the dose, the side effects, and who should not take it. Models need a leaflet like it.

## An everyday example

The nutrition label on a food package: calories, ingredients, allergens and expiry date. It does not say "this food is healthy"; it gives you the numbers to decide yourself. And allergens are written clearly, because someone allergic to peanuts must know before eating, not after. A model card is a nutrition label: real numbers, and clear warnings, for whoever will use it.

## The idea in a picture

```mermaid
flowchart LR
    C["Model card"] --> U["Intended and out-of-scope use"]
    C --> D["Data: source, size and fingerprint"]
    C --> P["Performance: overall and per slice"]
    C --> L["Limitations: where it fails"]
    C --> R["Risks and ethical considerations"]
```

## Explanation

**Intended use.** The most important section, and the most neglected. It says whom the model was designed for and for what task, and also what it was explicitly not designed for: "for reading digits on scanned paper forms; not suitable for bank cheques or camera images". The second sentence protects users more than the first.

**Data and performance.** Where the training and evaluation data came from, how large it is, when it was collected, and its fingerprint (module 23). Then performance: not one number, but per important slice (module 23, lesson 06). And every number must be reproducible: which test set, and which metric. Numbers without context are marketing, not documentation.

**Limitations and risks.** Where the model fails, with measured examples: "weakest performance on the digit 8", "not tested on children's handwriting". And the risks: what happens if it errs, and who is harmed. An honest card states bad results clearly. And the best way to ensure honesty: generate the number sections automatically from the measurements themselves, so nobody can write a number nicer than the truth, and the card updates with every new version. "Datasheets for datasets" are a complementary idea for documenting datasets.

## Work it out by hand

A model with 96% overall accuracy. Per digit: the digit 1 is 99% accurate, and the digit 8 is 88%. A card that writes only "96% accuracy" hides that one in eight 8s is wrong. A good card writes: "96% overall; weakest slice: the digit 8 at 88%; not recommended when confusing 8 with 3 is costly".

## Try it in code

```python
import hashlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

digits = load_digits()
x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.3, random_state=0)
# scaling and a strict tolerance: training reaches the same solution on every machine
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, tol=1e-10)).fit(x_train, y_train)
predicted = model.predict(x_test)

per_digit = {d: (predicted[y_test == d] == d).mean() for d in range(10)}
confusion = confusion_matrix(y_test, predicted)
np.fill_diagonal(confusion, 0)
true_digit, wrong_digit = np.unravel_index(confusion.argmax(), confusion.shape)
weakest = min(per_digit, key=per_digit.get)

measured = {                                                          # every number in the card comes from here, not hand-writing
    "overall": (predicted == y_test).mean(),
    "weakest": (weakest, per_digit[weakest]),
    "strongest": max(per_digit.items(), key=lambda item: item[1]),
    "confusion": (true_digit, wrong_digit, confusion.max()),
    "train_size": len(x_train), "test_size": len(x_test),
    "fingerprint": hashlib.sha256(np.ascontiguousarray(x_train).tobytes()).hexdigest()[:12],
}

card = f"""# Model card: handwritten digit classifier
## Intended use
Reading single digits (0-9) from 8x8 grayscale scans of handwritten forms.
Out of scope: bank cheques, licence plates, camera photos, children's handwriting (not tested).
## Data
UCI handwritten digits via scikit-learn: {measured['train_size']} training and {measured['test_size']} test images, fingerprint {measured['fingerprint']}.
## Performance
Overall accuracy {measured['overall']:.1%} on the held-out test set.
Strongest digit: {measured['strongest'][0]} at {measured['strongest'][1]:.1%}. Weakest digit: {measured['weakest'][0]} at {measured['weakest'][1]:.1%}.
## Limitations
Most common error: true {measured['confusion'][0]} read as {measured['confusion'][1]} ({measured['confusion'][2]} times in the test set).
## Risks
A misread digit changes a number silently; route low-confidence predictions to a person when errors are costly."""

required = ["## Intended use", "Out of scope", "## Data", "## Performance", "Weakest", "## Limitations", "## Risks"]
missing = [section for section in required if section not in card]
print(card)
print("\nmissing sections:", missing)
```

```text
# Model card: handwritten digit classifier
## Intended use
Reading single digits (0-9) from 8x8 grayscale scans of handwritten forms.
Out of scope: bank cheques, licence plates, camera photos, children's handwriting (not tested).
## Data
UCI handwritten digits via scikit-learn: 1257 training and 540 test images, fingerprint 24306472c89c.
## Performance
Overall accuracy 95.9% on the held-out test set.
Strongest digit: 0 at 100.0%. Weakest digit: 8 at 90.2%.
## Limitations
Most common error: true 5 read as 9 (3 times in the test set).
## Risks
A misread digit changes a number silently; route low-confidence predictions to a person when errors are costly.

missing sections: []
```

The card was born directly from the measurements: the overall accuracy, the strongest and weakest digits, the exact most frequent error, and the data size and fingerprint. Not a single number was written by hand, so if the model is retrained, the card updates by itself. And the "out of scope" section explicitly warns against cheques and plates, which would have prevented both incidents in the problem. And the final check makes sure no essential section is missing: it can go into CI (module 23) so no model is published without a complete card.

## Common mistakes

- **A card with one performance number.** Show the slices and the weakest.
- **No "out of scope".** Users apply the model to what it was not designed for.
- **Hand-written numbers.** They go stale and may be embellished; generate them from measurement.
- **Hiding bad results.** The card is for the user, not for marketing.
- **A card that does not update with new versions.** An old document is worse than none.

## Exercises

**1.** Write an "out of scope" sentence for a model detecting spam in English email.

<details>
<summary>Solution</summary>

Example: "Not tested on languages other than English, nor on SMS or social platforms; not to be used to delete messages automatically without review".

</details>

**2.** Why do we put the data fingerprint in the card?

<details>
<summary>Solution</summary>

So the reader knows exactly which data produced these numbers, and can confirm two versions were measured on the same data.

</details>

**3.** Add to the check a mandatory section on "who is harmed by an error".

<details>
<summary>Solution</summary>

`"## Risks"` is already there; add a required text such as `"harmed"` to the `required` list, and write the sentence in the risks section.

</details>

## Summary

- A model card: intended and out-of-scope use, data, performance per slice, limitations, and risks.
- "Out of scope" protects users more than any other section.
- Generate the numbers from measurement, and check the card's completeness in CI.

## References

1. Mitchell et al. (2018), [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
2. Gebru et al. (2018), [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
3. Hugging Face, [Model cards](https://huggingface.co/docs/hub/model-cards)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/06-model-cards.md) · [Previous: Interpretability](../24-safety/05-interpretability.md) · [Next: Sense, plan, act](../25-robotics-and-world-models/01-sense-plan-act.md)
<!-- /nav -->
