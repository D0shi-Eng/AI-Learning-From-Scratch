<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/09-regularisation.md) · [السابق: تهيئة الأوزان والتطبيع](../06-neural-networks/08-initialisation-and-normalisation.md) · [التالي: تشخيص تدريب لا يعمل](../06-neural-networks/10-debugging-training.md)
<!-- /nav -->

# Dropout وتقنيات منع الحفظ

## ماذا ستتعلم

- أدوات منع الحفظ في الشبكات: Dropout وWeight decay وتوسيع البيانات.
- كتابة Dropout صحيحًا في التدريب وفي الاستخدام.
- اختيار الأداة المناسبة بدل وضعها كلها.

## المشكلة

شبكتك فيها 50,000 معامل ولديك 200 صورة فقط. تستطيع أن تحفظ كل صورة ببكسلاتها، وستفعل ذلك لأنه أسهل طريق إلى خسارة صفر. عرفت فكرة التنظيم مع كثيرات الحدود، وللشبكات العصبية أدوات إضافية تناسبها. والمهم أن تعرف متى تساعد كل أداة ومتى تضر.

## مثال من الحياة

فريق كرة يعتمد على نجم واحد. إذا غاب انهار الفريق. فيقرر المدرب أن يُخرج في كل تمرين نصف اللاعبين عشوائيًا. لا يستطيع أحد أن يعتمد على زميل بعينه، فيتعلم كل لاعب أن يكون مفيدًا وحده. وفي المباراة الرسمية يلعب الجميع. هذا هو **Dropout** تمامًا.

## الفكرة بالرسم

```mermaid
flowchart RL
    subgraph T["التدريب"]
        A["h1"] --> O["مخرج"]
        B["h2 ✗"] -.- O
        C["h3"] --> O
        D["h4 ✗"] -.- O
    end
    subgraph I["الاستخدام"]
        A2["h1"] --> P["مخرج"]
        B2["h2"] --> P
        C2["h3"] --> P
        D2["h4"] --> P
    end
```

## الشرح

**Dropout** يصفّر كل خلية باحتمال $p$ في كل خطوة تدريب. وكي لا يتغير حجم الإشارة نقسم الباقي على $1-p$ في أثناء التدريب، ثم لا نفعل شيئًا وقت الاستخدام. وتسمى هذه الصيغة Inverted dropout، وهي المستخدمة في المكتبات. القيم المعتادة بين 0.1 و0.5.

**Weight decay** يصغّر كل وزن بنسبة ضئيلة في كل خطوة، فلا يبقى كبيرًا إلا الوزن الذي تدعمه البيانات باستمرار. القيمة الشائعة مع AdamW هي 0.01 إلى 0.1.

**توسيع البيانات (Augmentation)** يصنع أمثلة جديدة من الموجودة بتغييرات **لا تغير الجواب**: إزاحة الصورة، وقصها، وتغيير إضاءتها، وعكسها أفقيًا. انتبه إلى المعنى: عكس صورة قطة يبقيها قطة، لكن قلب الرقم 6 رأسًا على عقب يجعله 9. وكثيرًا ما يكون التوسيع أقوى الأدوات لأنه يضيف معرفة حقيقية عن المسألة.

**الإيقاف المبكر** مجاني تقريبًا: راقب التحقق واحتفظ بأفضل نسخة.

**تنعيم الأجوبة (Label smoothing)** يطلب من النموذج 0.9 للصنف الصحيح بدل 1.0 ويوزع الباقي، فتقل ثقته المفرطة.

**الترتيب العملي:** أولًا بيانات أكثر أو توسيعها. ثم إيقاف مبكر. ثم Weight decay. ثم Dropout إذا بقيت فجوة. أضف أداة واحدة في كل مرة وقس أثرها.

**ومتى لا تحتاج إليها؟** عندما لا توجد فجوة بين التدريب والتحقق. نموذج لغوي ضخم يمر على كل نص مرة واحدة تقريبًا لا يجد فرصة كبيرة للحفظ، لذلك تُدرب نماذج كثيرة منها دون Dropout. وعند ضبطها على بيانات قليلة يعود مفيدًا.

## احسبها بيدك

أربع خلايا قيمها $(2, 4, 6, 8)$، و$p = 0.5$، والقناع $(1, 0, 1, 0)$. بعد التصفير والقسمة على 0.5: $(4, 0, 12, 0)$. المجموع 16 بدل 20. وفي قناع آخر $(0, 1, 0, 1)$ يصبح 24. والمتوسط على كل الأقنعة 20، وهو المجموع الأصلي.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def dropout(h, p, rng):
    return h * (rng.random(h.shape) >= p) / (1 - p)

rng = np.random.default_rng(0)
h = np.array([2.0, 4, 6, 8])
print("one mask:", dropout(h, 0.5, rng), " average of 100,000:", np.mean([dropout(h, 0.5, rng) for _ in range(100_000)], axis=0).round(1))
```

```text
one mask: [4. 0. 0. 0.]  average of 100,000: [2. 4. 6. 8.]
```

والآن 200 صورة فقط للتدريب، وشبكة كبيرة، ونقارن الأدوات. كل نتيجة متوسط خمس بذور:

```python
X, y = load_digits(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(X / 16, y, train_size=200, random_state=0, stratify=y)

def shift(images, rng):
    moved = np.zeros((len(images), 10, 10))
    moved[:, 1:9, 1:9] = images.reshape(-1, 8, 8)
    dy, dx = rng.integers(0, 3, (2, len(images)))                # إزاحة ببكسل واحد على الأكثر
    return np.stack([m[r:r + 8, c:c + 8] for m, r, c in zip(moved, dy, dx)]).reshape(-1, 64)

def train(seed, p_drop=0.0, decay=0.0, augment=False, steps=1500, rate=0.2, hidden=256):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, np.sqrt(2 / 64), (64, hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, np.sqrt(1 / hidden), (hidden, 10)), np.zeros(10)
    for _ in range(steps):
        rows = rng.integers(0, 200, 32)
        x = shift(X_train[rows], rng) if augment else X_train[rows]
        H = np.maximum(0, x @ W1 + b1)
        kept = dropout(np.ones_like(H), p_drop, rng)
        D = H * kept
        Z = D @ W2 + b2
        P = np.exp(Z - Z.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(32), y_train[rows]] -= 1; P /= 32
        G = (P @ W2.T) * kept * (H > 0)
        W2 -= rate * (D.T @ P + decay * W2); b2 -= rate * P.sum(axis=0)
        W1 -= rate * (x.T @ G + decay * W1); b1 -= rate * G.sum(axis=0)
    score = lambda X, y: ((np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(axis=1) == y).mean()
    return score(X_train, y_train), score(X_valid, y_valid)

for name, options in [("nothing", {}), ("weight decay", {"decay": 0.003}), ("dropout 0.5", {"p_drop": 0.5}), ("augmentation", {"augment": True})]:
    runs = np.array([train(seed, **options) for seed in range(5)])
    print(f"{name:13} train={runs[:, 0].mean():.3f} valid={runs[:, 1].mean():.3f} ± {runs[:, 1].std():.3f}")
```

```text
nothing       train=1.000 valid=0.931 ± 0.003
weight decay  train=1.000 valid=0.935 ± 0.002
dropout 0.5   train=1.000 valid=0.936 ± 0.001
augmentation  train=0.997 valid=0.930 ± 0.006
```

وصل التدريب إلى الكمال في كل الحالات تقريبًا، فلا يخبرك بشيء. انظر إلى عمود التحقق وإلى التذبذب بعد ±. ساعد Weight decay وDropout قليلًا، بنحو نصف نقطة مئوية. أما توسيع البيانات فلم يساعد هنا، مع أنه من أقوى الأدوات في مسائل أخرى. ربما لأن هذه الصور موضوعة في المنتصف أصلًا، فالإزاحة تضيف حالات لا تظهر في التحقق. لهذا نقيس ولا نكتفي بالسمعة.

## أخطاء شائعة

- **ترك Dropout يعمل وقت الاستخدام.** يتغير الجواب كل مرة وتقل الدقة. في PyTorch استخدم `model.eval()`.
- **نسيان القسمة على $1-p$.**
- **توسيع بيانات التحقق أو الاختبار.** نقيس على بيانات حقيقية.
- **إضافة تنظيم إلى نموذج يعاني نقص التعلم.**

## تمارين

**1.** مع $p = 0.2$، بكم تُضرب الخلايا الباقية؟

<details>
<summary>الحل</summary>

$1/0.8 = 1.25$.

</details>

**2.** أي توسيع يناسب: صور أشعة الصدر؟ وصور لافتات فيها كتابة؟

<details>
<summary>الحل</summary>

للأشعة إزاحة طفيفة وتغيير تباين خفيف، والعكس الأفقي خطر لأن القلب يصبح في الجهة الأخرى. وللافتات تغيير الإضاءة والمنظور الخفيف دون عكس، لأنه يقلب الكتابة.

</details>

**3.** خسارة التدريب مع Dropout أعلى من خسارة التحقق. هل هذا خطأ؟

<details>
<summary>الحل</summary>

ليس بالضرورة. تُحسب خسارة التدريب بنصف الشبكة، وخسارة التحقق بالشبكة كلها. قس التدريب في وضع التقييم للمقارنة.

</details>

## الخلاصة

- Dropout يطفئ خلايا عشوائية في التدريب فقط.
- توسيع البيانات يضيف معرفة، بشرط ألا يغير الجواب.
- أضف أداة واحدة وقس أثرها على عدة بذور.
- لا تنظيم دون فجوة بين التدريب والتحقق.

## المراجع

1. Srivastava et al. (2014)، [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://www.jmlr.org/papers/v15/srivastava14a.html)
2. Müller et al. (2019)، [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629)
3. Stanford CS231n، [Neural Networks Part 2: Setting up the Data and the Loss](https://cs231n.github.io/neural-networks-2/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/09-regularisation.md) · [السابق: تهيئة الأوزان والتطبيع](../06-neural-networks/08-initialisation-and-normalisation.md) · [التالي: تشخيص تدريب لا يعمل](../06-neural-networks/10-debugging-training.md)
<!-- /nav -->
