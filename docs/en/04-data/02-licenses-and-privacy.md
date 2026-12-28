<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/02-licenses-and-privacy.md) · [Previous: Where does data come from?](../04-data/01-where-data-comes-from.md) · [Next: Cleaning data](../04-data/03-cleaning.md)
<!-- /nav -->

# Data licences and privacy

## What you will learn

- Reading a data licence and knowing what it allows.
- Recognising personal data, and why removing names is not enough.
- A checklist to go through before using any dataset.

## The problem

You found 50 thousand face photos online, downloaded them, trained a model and released it. You paid nothing and nobody stopped you. But "available to download" does not mean "allowed to use". The photos may be protected by copyright, and the people in them never agreed. Once a model has learned from them, removing their effect is hard and costly, and often means training again from the start.

## An everyday example

Your neighbour leaves a bicycle outside without a lock. You are able to take it, but it is not yours. A note on it may say "use it and bring it back" or "for children only". That written note is the **licence**. If there is no note, the default is that you do not have permission, not that permission is open.

## The idea in a picture

```mermaid
flowchart TB
    A["A dataset"] --> B{"Is there a clear licence?"}
    B -->|"no"| X["Do not use it, or ask permission"]
    B -->|"yes"| C{"Does it allow your use?"}
    C -->|"no"| X
    C -->|"yes"| D{"Does it contain personal data?"}
    D -->|"no"| Y["Use it and credit the source"]
    D -->|"yes"| E["Legal basis, minimising, protection"]
    E --> Y
```

## Explanation

**Common licences:**

| Licence | Commercial use? | Main condition |
|---|---|---|
| CC0 | yes | none |
| CC BY 4.0 | yes | credit the source and state changes |
| CC BY-SA 4.0 | yes | share adapted work under the same licence |
| CC BY-NC 4.0 | no | non-commercial, with credit |
| CC BY-ND 4.0 | yes | do not share an adapted version |
| No licence | no | all rights reserved by default |

Notice that the licence of a **collection** may differ from the rights in its **contents**. A researcher may publish a list of image links under an open licence while each image still belongs to its owner. Watch **model** licences too: some forbid certain uses, or forbid training a competing model on their output.

**Personal data** is anything that can point to a person, directly or in combination: name, phone, location, voice, face, device number. Some of it is more sensitive, such as health, religion and fingerprints.

**Removing the name is not enough.** A well-known study by Latanya Sweeney showed that postcode, birth date and sex together were enough to single out about 87% of the United States population, based on 1990 census data [2]. Replacing a name with a number is called **pseudonymisation**, and the data is still personal. True **anonymisation** means nobody can get back to the person, which is much harder.

**Laws.** Europe has the GDPR, Saudi Arabia has its Personal Data Protection Law, and many countries have similar rules. The details differ and the principles are alike: a clear purpose, as little data as possible, a limited period, protection, and a person's right to access and deletion. This lesson is education and not legal advice, so ask a specialist before a real project.

**Models remember.** Researchers were able to extract text from language models that appeared word for word in the training data, including names and phone numbers [3]. So protection starts before training: what never enters the data cannot leak from it.

**What about your own data?** If you publish a dataset you collected, give it an explicit licence and a card describing it. Without a licence nobody can use it with confidence, and without a card people will use it for things it does not suit.

**A checklist before use:**

1. What is the licence called, and did you read its text and not only its name?
2. Does it cover my purpose, whether study or product?
3. Does it contain personal data, and do I really need it?
4. Where will it be stored, who can access it, and when is it deleted?
5. Did I record the link, version and download date?

## Common mistakes

- **Thinking "educational use" excuses everything.** Exceptions differ between countries and have limits.
- **Uploading customer data to an online AI tool** without permission or a contract.
- **Mixing datasets with different licences** and publishing the result. You must meet the conditions of every one, and they may conflict.
- **Keeping everything "in case we need it".** Data you do not hold cannot leak from you.

## Exercises

**1.** A dataset is CC BY-NC. Can you use it to train a model in a product you sell?

<details>
<summary>Solution</summary>

The licence does not grant commercial use. Find another dataset, or ask the owner for a commercial licence.

</details>

**2.** You removed names from hospital records and kept birth date, district and a rare diagnosis. Is the data anonymous?

<details>
<summary>Solution</summary>

No. The three together may point to one person. Make them less precise: age in bands, region instead of district, rare diagnoses merged. Then have a specialist review it.

</details>

**3.** A friend says: "The model stores only weights and not data, so there is no privacy issue." What do you reply?

<details>
<summary>Solution</summary>

It has been shown that models can repeat parts of their training data word for word, especially what appeared many times. Weights may carry personal information, so the data must be cleaned before training and the model tested after it.

</details>

## Summary

- Available does not mean permitted, and no licence means no permission.
- Read the licence text, and separate the collection's licence from the rights in its contents.
- Removing a name does not hide an identity.
- Collect the least you need, because models can remember.

## References

1. Creative Commons, [About CC Licenses](https://creativecommons.org/share-your-work/cclicenses/)
2. Sweeney (2000), [Simple Demographics Often Identify People Uniquely](https://dataprivacylab.org/projects/identifiability/)
3. Carlini et al. (2020), [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805)
4. European Union, [GDPR text](https://eur-lex.europa.eu/eli/reg/2016/679/oj)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/02-licenses-and-privacy.md) · [Previous: Where does data come from?](../04-data/01-where-data-comes-from.md) · [Next: Cleaning data](../04-data/03-cleaning.md)
<!-- /nav -->
