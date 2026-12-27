<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/06-network-from-scratch.md) · [السابق: الانتشار العكسي خطوة بخطوة](../06-neural-networks/05-backpropagation.md) · [التالي: المحسّنات: من SGD إلى AdamW](../06-neural-networks/07-optimizers.md)
<!-- /nav -->

# شبكة عصبية دون مكتبات

## ماذا ستتعلم

- بناء شبكة كاملة وتدريبها باستخدام NumPy فقط.
- التعرف على أرقام مكتوبة باليد بدقة عالية.
- فهم معنى الدورة والدفعة والخطوة عمليًا.

## المشكلة

لديك الآن كل القطع متفرقة: الطبقة، والتنشيط، والخسارة، والانتشار الخلفي. كثيرون يقفزون من هنا إلى مكتبة جاهزة، فتبقى الشبكة صندوقًا أسود لهم إلى الأبد. في هذا الدرس تركب القطع بنفسك في أقل من خمسين سطرًا. وبعده لن يكون PyTorch سحرًا، بل أداة تختصر ما فعلته بيدك.

## مثال من الحياة

تتعلم طفلة قراءة الأرقام من بطاقات. تعرض عليها 32 بطاقة، وتخمن، ثم تصحح لها، فتعدل فهمها قليلًا: هذه **خطوة** واحدة على **دفعة** (Batch) من 32. وعندما تمر البطاقات كلها مرة واحدة تكون قد أكملت **دورة** (Epoch). ثم تخلط البطاقات وتبدأ من جديد، كي لا تحفظ ترتيبها بدل أن تتعلم أشكالها.

## الفكرة بالرسم

```mermaid
flowchart LR
    B["دفعة عشوائية"] --> F["تمرير أمامي"]
    F --> L["خسارة"]
    L --> G["تمرير خلفي"]
    G --> U["حدّث الأوزان"]
    U --> B
    U -.->|"نهاية كل دورة"| V["قس على التحقق"]
```

## الشرح

**تصميم الشبكة.** كل صورة 8×8، أي 64 رقمًا. طبقة مخفية من 64 خلية مع ReLU، ثم 10 مخرجات. عدد المعاملات: $64 \times 64 + 64 + 64 \times 10 + 10 = 4{,}810$.

**التمرير الخلفي في خمسة أسطر.** نبدأ من تدرج Cross-Entropy، وهو الاحتمالات ناقص الجواب، ونسميه $G_2$. ثم:

1. تدرج الطبقة الثانية: $H^\top G_2$، ومجموع $G_2$ على الصفوف للانحياز.
2. نمرر اللوم إلى الطبقة المخفية: $G_1 = G_2 W_2^\top$.
3. نصفّر ما أوقفته ReLU.
4. تدرج الطبقة الأولى: $X^\top G_1$، ومجموع $G_1$ للانحياز.

**لماذا دفعات صغيرة؟** التدرج من 32 مثالًا تقدير تقريبي للتدرج الحقيقي، لكنه أرخص بأربعين مرة من تدرج 1,300 مثال، ويسمح بأربعين تحديثًا في الدورة بدل تحديث واحد. وضجيجه الخفيف مفيد أحيانًا للخروج من المواضع السيئة. وهذا هو SGD: الانحدار التدريجي العشوائي.

**قبل أن تدرب افحص التدرج.** قارن تدرجاتك المكتوبة بالفروق الصغيرة على بضعة أوزان. دقيقة واحدة هنا توفر يومًا من الحيرة، لأن التدرج الخاطئ لا يعطي رسالة خطأ، بل نموذجًا يتعلم ببطء.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16                                            # البكسل من 0 إلى 1
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=300, random_state=0, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(X_rest, y_rest, test_size=200, random_state=0, stratify=y_rest)

def init(sizes, seed=0):
    rng = np.random.default_rng(seed)
    n, h, k = sizes
    return {"W1": rng.normal(0, np.sqrt(2 / n), (n, h)), "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, k)), "b2": np.zeros(k)}

def forward(p, X):
    H = np.maximum(0, X @ p["W1"] + p["b1"])
    return H, H @ p["W2"] + p["b2"]

def loss_and_gradients(p, X, y):
    H, Z = forward(p, X)
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -np.log(P[rows, y]).mean()
    G2 = P.copy(); G2[rows, y] -= 1; G2 /= len(y)
    G1 = (G2 @ p["W2"].T) * (H > 0)
    return loss, {"W1": X.T @ G1, "b1": G1.sum(axis=0), "W2": H.T @ G2, "b2": G2.sum(axis=0)}

p = init((64, 64, 10))
loss, grads = loss_and_gradients(p, X_train[:50], y_train[:50])
worst = 0
for name, index in [("W1", (20, 3)), ("b1", (5,)), ("W2", (7, 2)), ("b2", (4,))]:
    old = p[name][index]
    sides = []
    for shift in (1e-5, -1e-5):
        p[name][index] = old + shift
        sides.append(loss_and_gradients(p, X_train[:50], y_train[:50])[0])
    p[name][index] = old
    worst = max(worst, abs((sides[0] - sides[1]) / 2e-5 - grads[name][index]))
print(f"first loss={loss:.2f} (ln 10 = {np.log(10):.2f}) gradient check passed: {worst < 1e-7}")
```

```text
first loss=2.39 (ln 10 = 2.30) gradient check passed: True
```

بدأت الخسارة قرب $\ln 10$، والتدرجات صحيحة. الآن حلقة التدريب:

```python
def accuracy(p, X, y):
    return (forward(p, X)[1].argmax(axis=1) == y).mean()

rng = np.random.default_rng(0)
batch, rate = 32, 0.3
for epoch in range(1, 41):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        loss, grads = loss_and_gradients(p, X_train[rows], y_train[rows])
        for name in p:
            p[name] -= rate * grads[name]
    if epoch in (1, 2, 5, 10, 40):
        train_loss = loss_and_gradients(p, X_train, y_train)[0]
        print(f"epoch={epoch:2} loss={train_loss:.4f} train={accuracy(p, X_train, y_train):.3f} valid={accuracy(p, X_valid, y_valid):.3f}")
print(f"test, once: {accuracy(p, X_test, y_test):.3f}")
```

```text
epoch= 1 loss=0.5444 train=0.893 valid=0.895
epoch= 2 loss=0.3097 train=0.918 valid=0.905
epoch= 5 loss=0.1531 train=0.968 valid=0.950
epoch=10 loss=0.0860 train=0.981 valid=0.965
epoch=40 loss=0.0158 train=0.999 valid=0.985
test, once: 0.973
```

كتبت شبكة تقرأ خط اليد من دون أي مكتبة تعلم عميق. لننظر إلى مثال أخطأت فيه:

```python
said = forward(p, X_test)[1].argmax(axis=1)
wrong = np.flatnonzero(said != y_test)
i = wrong[0]
print(f"{len(wrong)} mistakes in {len(y_test)}. First one: said {said[i]}, truth {y_test[i]}")
for row in X_test[i].reshape(8, 8):
    print("".join(" .:-=+*#@"[int(v * 8)] for v in row))
```

```text
8 mistakes in 300. First one: said 8, truth 1
   #+
 .#@*
.@@@:
 +##
  =@
  -@
   #:
   **
```

## أخطاء شائعة

- **نسيان خلط البيانات كل دورة.** إذا كانت مرتبة بحسب الصنف فستتأرجح الشبكة بين الأصناف.
- **بدء كل الأوزان بصفر.** تتطابق كل الخلايا وتبقى متطابقة.
- **قياس الاختبار كل دورة واختيار أفضلها.** استخدم التحقق لذلك.
- **إدخال بكسلات من 0 إلى 255 دون قسمة.** يصبح المعدل المناسب صغيرًا جدًا.

## تمارين

**1.** 1,297 مثال تدريب وحجم الدفعة 32. كم خطوة في الدورة؟ وكم في 40 دورة؟

<details>
<summary>الحل</summary>

$\lceil 1297/32 \rceil = 41$ خطوة، والأخيرة أصغر. وفي 40 دورة 1,640.

</details>

**2.** غيّر حجم الطبقة المخفية إلى 4 ثم 256. ماذا تتوقع؟

<details>
<summary>الحل</summary>

مع 4 تهبط الدقة لأن السعة لا تكفي عشرة أصناف. ومع 256 تتحسن قليلًا أو تبقى كما هي، لأن المسألة صغيرة، وتزيد المعاملات أربع مرات.

</details>

**3.** احذف `* (H > 0)` من التمرير الخلفي وشغّل فحص التدرج. ماذا يحدث؟

<details>
<summary>الحل</summary>

يفشل الفحص للأوزان `W1` و`b1`، مع أن التدريب قد يعمل بشكل سيئ دون أي رسالة. هذا بالضبط سبب وجود الفحص.

</details>

## الخلاصة

- حلقة التدريب: دفعة، تمرير أمامي، خسارة، تمرير خلفي، تحديث.
- افحص التدرج قبل التدريب.
- الدورة مرور على كل البيانات، والخطوة تحديث واحد.
- شبكة بسيطة من بضعة آلاف معامل تقرأ خط اليد.

## المراجع

1. Nielsen، [Neural Networks and Deep Learning, chapter 1](http://neuralnetworksanddeeplearning.com/chap1.html)
2. scikit-learn، [The digits dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset)
3. Stanford CS231n، [Neural Networks case study](https://cs231n.github.io/neural-networks-case-study/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/06-network-from-scratch.md) · [السابق: الانتشار العكسي خطوة بخطوة](../06-neural-networks/05-backpropagation.md) · [التالي: المحسّنات: من SGD إلى AdamW](../06-neural-networks/07-optimizers.md)
<!-- /nav -->
