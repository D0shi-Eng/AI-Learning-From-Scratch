<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/06-ngram-models.md) · [السابق: Embeddings: المعنى كموقع](../09-nlp/05-embeddings.md) · [التالي: RNN وLSTM](../09-nlp/07-rnn-and-lstm.md)
<!-- /nav -->

# نماذج N-gram

## ماذا ستتعلم

- النموذج اللغوي: احتمال الكلمة التالية.
- نماذج N-gram بالعد، والتنعيم، والحيرة.
- لماذا لا يكفي العد: مقارنة حقيقية مع نموذجنا العصبي.

## المشكلة

النموذج اللغوي يجيب عن سؤال واحد: بعد هذا النص، ما احتمال كل كلمة ممكنة؟ أبسط طريقة: نعد. كم مرة جاءت «السمك» بعد «القطة تأكل»؟ هذه الفكرة سادت عقودًا في الترجمة الآلية والتعرف على الكلام. لكنها تصطدم بجدار: كلما أطلنا السياق، صار كل سياق جديدًا لم نره أبدًا.

## مثال من الحياة

لوحة مفاتيح الهاتف تقترح الكلمة التالية. كتبت «صباح» فاقترحت «الخير»، لأنها رأت هذا التتابع كثيرًا. لكن اكتب جملة غير معتادة، فتقترح شيئًا لا علاقة له، لأنها لم ترَ هذا التتابع قط.

## الفكرة بالرسم

```mermaid
flowchart TB
    U["أحادي: P(w)"] --> B["ثنائي: P(w ∣ السابقة)"]
    B --> T["ثلاثي: P(w ∣ السابقتان)"]
    T -->|"سياق أطول = سياقات لم تُرَ"| X["تنعيم أو نموذج عصبي"]
```

## الشرح

**العد.** النموذج الثنائي يقدّر $P(w_t \mid w_{t-1}) = \text{count}(w_{t-1}, w_t) / \text{count}(w_{t-1})$. والثلاثي يشرط على كلمتين. لتوليد نص، نأخذ الكلمة الأخيرة، ونختار التالية بهذه الاحتمالات، ونكرر.

**التنعيم.** إذا لم نرَ زوجًا أبدًا، فاحتماله بالعد صفر، وجملة واحدة فيها زوج جديد تأخذ احتمالًا صفرًا كله. تنعيم الإضافة يضيف $k$ إلى كل عدد: $(\text{count} + k) / (\text{count}(w_{t-1}) + kV)$، حيث $V$ حجم المفردات. توجد طرق أذكى مثل Kneser-Ney، لكن الفكرة واحدة: نقتطع من المرئي شيئًا لغير المرئي.

**الحيرة.** نقيس النموذج بالحيرة: $\exp$ لمتوسط سالب لوغاريتم احتمال الكلمات الصحيحة في نص لم يره. الحيرة 100 تعني أن النموذج محتار كأنه يختار بين 100 كلمة متساوية. الأقل أفضل.

**مشكلة التناثر.** مع مفردات 8192 رمزًا، هناك 67 مليون زوج ممكن، و550 مليار ثلاثية. حتى مليارات الكلمات لا تغطي إلا جزءًا صغيرًا. النموذج العصبي يحل هذا بالتضمينات: يعمم من «القطة تأكل» إلى «الهرة تأكل» لأن تضمينيهما متقاربان، والعد لا يستطيع ذلك.

## احسبها بيدك

نص صغير: «القطة تأكل السمك. القطة تنام. الكلب يأكل». الكلمة «القطة» ظهرت مرتين، تبعتها «تأكل» مرة و«تنام» مرة. إذن $P(\text{تأكل} \mid \text{القطة}) = 1/2$. ومع تنعيم $k = 1$ ومفردات من 7 كلمات: $(1 + 1)/(2 + 7) = 0.22$، و$P(\text{يأكل} \mid \text{القطة}) = (0 + 1)/9 = 0.11$ بدل الصفر.

## جرّبها بالكود

```python
import math, random
from collections import Counter

text = ("the cat eats fish . the cat sleeps on the mat . the dog eats meat . "
        "the dog sleeps in the garden . a cat likes the sun . the dog likes the cat .")
train = text.split()
test = "the cat eats meat . the dog sleeps on the mat .".split()
vocabulary = sorted(set(train))
V = len(vocabulary)
unigrams, bigrams = Counter(train), Counter(zip(train, train[1:]))

def p_bigram(previous, word, k):
    return (bigrams[previous, word] + k) / (unigrams[previous] + k * V)

def perplexity(words, k):
    logs = [math.log(p_bigram(a, b, k)) for a, b in zip(words, words[1:])]
    return math.exp(-sum(logs) / len(logs))

print("P(eats | cat) =", round(p_bigram("cat", "eats", 0), 3), " P(meat | eats) =", round(p_bigram("eats", "meat", 0), 3))
print("unseen pair ('cat', 'meat') with no smoothing:", p_bigram("cat", "meat", 0))
for k in (1, 0.1, 0.01):
    print(f"k={k}: test perplexity {perplexity(test, k):.1f}")
print(f"uniform guess over {V} words: perplexity {V}")

random.seed(1)
word, sentence = "the", ["the"]
for _ in range(10):
    options = [b for (a, b) in bigrams if a == word]
    word = random.choices(options, weights=[bigrams[word, b] for b in options])[0]
    sentence.append(word)
print("generated:", " ".join(sentence))
```

```text
P(eats | cat) = 0.25  P(meat | eats) = 0.5
unseen pair ('cat', 'meat') with no smoothing: 0.0
k=1: test perplexity 7.7
k=0.1: test perplexity 3.3
k=0.01: test perplexity 2.3
uniform guess over 15 words: perplexity 15
generated: the cat . the cat sleeps on the garden . the
```

التنعيم الأصغر أفضل هنا لأن نصنا صغير جدًا ومفرداته قليلة. والنص المولد صحيح محليًا، كل زوج فيه رأيناه، لكنه بلا معنى كجملة، لأن النموذج لا يتذكر إلا كلمة واحدة. والآن التجربة الحقيقية: نماذج N-gram على 5 ملايين رمز من بيانات الوحدة 16، تقاس على بيانات التحقق نفسها التي قسنا عليها نموذج العشرة ملايين:

> تحتاج هذه الكتلة إلى ملفات على جهازك. أنشئها أولًا بأوامر درس [درّب نموذج 1M](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs the token files on the author's machine -->
```python
import math
import numpy as np
from collections import Counter

tokens = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")[:5_000_000].astype(np.int64)
valid = np.fromfile("datasets/tokens/valid.bin", dtype=np.uint16).astype(np.int64)[:200_000]
V = 8192
uni = np.bincount(tokens, minlength=V).astype(float)
bi = Counter(zip(tokens[:-1].tolist(), tokens[1:].tolist()))
tri = Counter(zip(tokens[:-2].tolist(), tokens[1:-1].tolist(), tokens[2:].tolist()))
v = valid.tolist()

def ppl(logs):
    return math.exp(-sum(logs) / len(logs))

print(f"unigram (k=1): {ppl(np.log((uni[valid] + 1) / (uni.sum() + V))):.0f}")
for k in (1, 0.01):
    print(f"bigram  (k={k}): {ppl([math.log((bi.get((a, b), 0) + k) / (uni[a] + k * V)) for a, b in zip(v, v[1:])]):.0f}")
print(f"trigram (k=0.01): {ppl([math.log((tri.get((a, b, c), 0) + 0.01) / (bi.get((a, b), 0) + 0.01 * V)) for a, b, c in zip(v, v[1:], v[2:])]):.0f}")
seen = sum((a, b, c) in tri for a, b, c in zip(v, v[1:], v[2:])) / (len(v) - 2)
print(f"validation triples ever seen in training: {seen:.0%}")
print(f"10M neural model, validation loss 3.3129: perplexity {math.exp(3.3129):.1f}")
```

```text
unigram (k=1): 12801
bigram  (k=1): 1765
bigram  (k=0.01): 954
trigram (k=0.01): 2311
validation triples ever seen in training: 25%
10M neural model, validation loss 3.3129: perplexity 27.5
```

الثنائي أفضل بكثير من الأحادي، لكن الثلاثي أسوأ من الثنائي: ثلاثة أرباع الثلاثيات في بيانات التحقق لم تظهر أبدًا في التدريب، فيعتمد النموذج على التنعيم في أغلب الحالات. السياق الأطول بالعد يزيد المشكلة بدل أن يحلها. أما نموذجنا العصبي الصغير بسياق 256 رمزًا، فحيرته أقل من الثنائي بأكثر من ثلاثين مرة.

## أخطاء شائعة

- **احتمال صفر بلا تنعيم.** جملة واحدة غير مرئية تجعل الحيرة لا نهائية.
- **حساب الحيرة على بيانات التدريب.** النموذج حفظها.
- **مقارنة الحيرة بين tokenizers مختلفة.** الرمز ليس وحدة ثابتة.
- **إطالة السياق في نموذج العد دون بيانات أكثر.** التناثر يزداد.
- **تنعيم كبير جدًا.** يسوي الاحتمالات حتى يقترب من التخمين المنتظم.

## تمارين

**1.** نموذج أعطى الكلمات الصحيحة احتمالات 0.5 و0.25 و0.125. ما الحيرة؟

<details>
<summary>الحل</summary>

متوسط سالب اللوغاريتم $(0.69 + 1.39 + 2.08)/3 = 1.39$، و$e^{1.39} = 4$.

</details>

**2.** كم ثلاثية ممكنة لمفردات من 50 ألف كلمة؟

<details>
<summary>الحل</summary>

$50000^3 = 1.25 \times 10^{14}$: لا توجد بيانات تكفي لرؤيتها كلها.

</details>

**3.** لماذا ساء الثلاثي عن الثنائي في تجربتنا الحقيقية؟

<details>
<summary>الحل</summary>

لأن أغلب سياقاته لم تُرَ، فاعتمد على التنعيم الذي يوزع الاحتمال على 8192 رمزًا تقريبًا بالتساوي، وكان الثنائي أدق في تلك الحالات.

</details>

## الخلاصة

- النموذج اللغوي يعطي احتمال الكلمة التالية.
- N-gram يعد، والتنعيم يمنع الصفر، والحيرة تقيس.
- السياق الأطول بالعد يتناثر: 25% فقط من الثلاثيات رُئيت.
- النموذج العصبي يعمم بالتضمينات، وحيرته أقل بعشرات المرات.

## المراجع

1. Shannon (1948)، [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
2. Chen & Goodman (1999)، [An empirical study of smoothing techniques for language modeling](https://doi.org/10.1006/csla.1999.0128)
3. Bengio et al. (2003)، [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/06-ngram-models.md) · [السابق: Embeddings: المعنى كموقع](../09-nlp/05-embeddings.md) · [التالي: RNN وLSTM](../09-nlp/07-rnn-and-lstm.md)
<!-- /nav -->
