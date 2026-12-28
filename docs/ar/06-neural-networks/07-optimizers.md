<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/07-optimizers.md) · [السابق: شبكة عصبية دون مكتبات](../06-neural-networks/06-network-from-scratch.md) · [التالي: تهيئة الأوزان والتطبيع](../06-neural-networks/08-initialisation-and-normalisation.md)
<!-- /nav -->

# المحسّنات: من SGD إلى AdamW

## ماذا ستتعلم

- لماذا لا يكفي الانحدار التدريجي البسيط أحيانًا.
- كتابة Momentum وRMSProp وAdam من الصفر.
- جدولة معدل التعلم: الإحماء والتناقص.

## المشكلة

تدربت شبكتك، لكنها تتقدم ببطء شديد في اتجاه، وتتأرجح في اتجاه آخر. إذا رفعت معدل التعلم تباعدت، وإذا خفضته لم تصل. المشكلة أن معدلًا واحدًا لا يناسب كل الأوزان. الحل ليس صبرًا أكثر، بل محسّن (Optimizer) يتذكر ما حدث في الخطوات السابقة.

## مثال من الحياة

كرة تتدحرج في وادٍ طويل ضيق جدرانه شديدة الانحدار وأرضه شبه مستوية. شخص يمشي خطوة خطوة في اتجاه أشد ميل سيقفز من جدار إلى جدار ولا يتقدم نحو المخرج. أما الكرة الثقيلة فلها زخم: ضربات الجدارين المتعاكسة يلغي بعضها بعضًا، والدفع الخفيف المتكرر نحو المخرج يتراكم. هذا هو Momentum.

## الفكرة بالرسم

```mermaid
flowchart TB
    G["التدرج"] --> M["متوسط الاتجاه m"]
    G --> V["متوسط المربع v"]
    M --> S["m / √v"]
    V --> S
    S --> W["خطوة مناسبة لكل وزن"]
```

## الشرح

**SGD** يطرح التدرج مضروبًا في المعدل: $w \leftarrow w - \eta g$. بسيط، وما زال ممتازًا في شبكات الصور مع Momentum.

**Momentum** يحتفظ بسرعة $m$ تجمع التدرجات السابقة مع نسيان تدريجي: $m \leftarrow \beta m + g$، ثم $w \leftarrow w - \eta m$. القيمة المعتادة $\beta = 0.9$. إذا بقي التدرج في اتجاه واحد وصلت السرعة إلى عشرة أضعافه.

**RMSProp** يعالج مشكلة أخرى: يحتفظ بمتوسط **مربع** التدرج لكل وزن، ويقسم على جذره. فالوزن ذو التدرجات الضخمة يخطو خطوات أصغر، وذو التدرجات الصغيرة يخطو خطوات أكبر.

**Adam** يجمع الفكرتين:

$$m \leftarrow \beta_1 m + (1-\beta_1) g \qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

$$w \leftarrow w - \eta \, \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

تبدأ $m$ و$v$ من الصفر، فتكونان صغيرتين جدًا في أول الخطوات. لذلك نصححهما: $\hat m = m / (1 - \beta_1^t)$ ومثلها $\hat v$. القيم المعتادة: $\beta_1 = 0.9$ و$\beta_2 = 0.999$ و$\epsilon = 10^{-8}$.

**AdamW** يفصل تصغير الأوزان (Weight decay) عن التدرج: يطرح نسبة صغيرة من الوزن مباشرة بدل إضافتها إلى الخسارة. وهو اختيار شائع جدًا لتدريب نماذج Transformer.

**جدولة المعدل.** الخطوات الكبيرة مفيدة في البداية والصغيرة في النهاية. الجدول الشائع: **إحماء** (Warmup) يرتفع خلاله المعدل من الصفر في أول الخطوات، ثم **تناقص على شكل جيب التمام** حتى يقترب من الصفر. يفيد الإحماء لأن تقديرات Adam الأولى غير موثوقة والأوزان ما زالت عشوائية.

**بأي قيمة تبدأ؟** لـAdam جرب 0.001 أو 0.0003 أولًا. ولـSGD مع Momentum جرب 0.1 ثم 0.01. ثم ابحث بمضاعفات ثلاثة تقريبًا: 0.0003 و0.001 و0.003. معدل التعلم هو أول إعداد تضبطه وأهمه.

## احسبها بيدك

أول خطوة في Adam: $g = 50$ مع $\eta = 0.001$. نحسب $m = 5$ و$v = 2.5$، وبعد التصحيح $\hat m = 50$ و$\hat v = 2500$، فالخطوة $0.001 \times 50/50 = 0.001$. ولو كان $g = 0.02$ لكانت الخطوة 0.001 أيضًا! حجم الخطوة الأولى يساوي المعدل مهما كان حجم التدرج.

## جرّبها بالكود

وادٍ ضيق: الخسارة $\frac{1}{2}(x^2 + 100y^2)$، أي أن أحد الاتجاهين أشد انحدارًا بمئة مرة.

```python
import numpy as np

def sgd(w, g, s, t, rate):
    return w - rate * g

def momentum(w, g, s, t, rate, beta=0.9):
    s["m"] = beta * s.get("m", 0) + g
    return w - rate * s["m"]

def rmsprop(w, g, s, t, rate, beta=0.99, eps=1e-8):
    s["v"] = beta * s.get("v", 0) + (1 - beta) * g ** 2
    return w - rate * g / (np.sqrt(s["v"]) + eps)

def adam(w, g, s, t, rate, b1=0.9, b2=0.999, eps=1e-8):
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g ** 2
    m, v = s["m"] / (1 - b1 ** t), s["v"] / (1 - b2 ** t)
    return w - rate * m / (np.sqrt(v) + eps)

print("Adam first step:", [round(float(-adam(0.0, g, {}, 1, 0.001)), 6) for g in (50.0, 0.02)])

steep = np.array([1.0, 100.0])
def run(step, rate, n=100):
    w, s = np.array([10.0, 1.0]), {}
    for t in range(1, n + 1):
        w = step(w, steep * w, s, t, rate)
    return 0.5 * (steep * w ** 2).sum()

for step, rate in [(sgd, 0.021), (sgd, 0.019), (momentum, 0.019), (rmsprop, 0.1), (adam, 0.3)]:
    print(f"{step.__name__:8} rate={rate:<5} loss after 100 steps={run(step, rate):.2e}")
```

```text
Adam first step: [0.001, 0.001]
sgd      rate=0.021 loss after 100 steps=9.50e+09
sgd      rate=0.019 loss after 100 steps=1.08e+00
momentum rate=0.019 loss after 100 steps=2.70e-03
rmsprop  rate=0.1   loss after 100 steps=6.98e-03
adam     rate=0.3   loss after 100 steps=1.45e-03
```

مع SGD المعدل 0.021 يتباعد، و0.019 يزحف، ولا مجال بينهما تقريبًا. وبالمعدل نفسه وصل Momentum أبعد بكثير. والآن الشبكة الحقيقية، ولكل محسّن أفضل معدل من عدة معدلات كي تكون المقارنة عادلة:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(X / 16, y, test_size=400, random_state=0, stratify=y)

def train(step, rate, steps=200, seed=0):
    rng = np.random.default_rng(seed)
    p = [rng.normal(0, np.sqrt(2 / 64), (64, 64)), np.zeros(64), rng.normal(0, 0.125, (64, 10)), np.zeros(10)]
    states = [{} for _ in p]
    def output(X):
        H = np.maximum(0, X @ p[0] + p[1])
        return H, H @ p[2] + p[3]
    def probabilities(Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        return np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    for t in range(1, steps + 1):
        rows = rng.integers(0, len(X_train), 32)
        H, Z = output(X_train[rows])
        G2 = probabilities(Z); G2[np.arange(32), y_train[rows]] -= 1; G2 /= 32
        G1 = (G2 @ p[2].T) * (H > 0)
        grads = [X_train[rows].T @ G1, G1.sum(axis=0), H.T @ G2, G2.sum(axis=0)]
        p[:] = [step(w, g, s, t, rate) for w, g, s in zip(p, grads, states)]
    P = probabilities(output(X_valid)[1])
    return -np.log(P[np.arange(len(y_valid)), y_valid] + 1e-12).mean()

grid = {sgd: (0.3, 1.0, 3.0), momentum: (0.03, 0.1, 0.3), rmsprop: (0.003, 0.01, 0.03), adam: (0.003, 0.01, 0.03)}
for step, rates in grid.items():
    results = {r: np.mean([train(step, r, seed=s) for s in range(3)]) for r in rates}
    best = min(results, key=results.get)
    print(f"{step.__name__:8} best rate={best:<5} validation loss={results[best]:.3f}   all: {[round(float(v), 3) for v in results.values()]}")
```

```text
sgd      best rate=1.0   validation loss=0.146   all: [0.193, 0.146, 2.325]
momentum best rate=0.1   validation loss=0.154   all: [0.201, 0.154, 0.263]
rmsprop  best rate=0.01  validation loss=0.140   all: [0.174, 0.14, 0.149]
adam     best rate=0.01  validation loss=0.148   all: [0.225, 0.148, 0.162]
```

لاحظ أن الفروق بعد الضبط أصغر بكثير من الفرق بين معدل جيد ومعدل سيئ للمحسّن نفسه. وأخيرًا جدول المعدل:

```python
def schedule(step, total=1000, warmup=100, top=0.001):
    if step < warmup:
        return top * (step + 1) / warmup
    return top * 0.5 * (1 + np.cos(np.pi * (step - warmup) / (total - warmup)))

print([f"{s}: {schedule(s):.5f}" for s in (0, 50, 100, 550, 999)])
```

```text
['0: 0.00001', '50: 0.00051', '100: 0.00100', '550: 0.00050', '999: 0.00000']
```

## أخطاء شائعة

- **مقارنة محسّنين بالمعدل نفسه.** لكل منهما مدى مختلف تمامًا.
- **نسيان حالة المحسّن عند حفظ التدريب واستئنافه.** يبدأ Adam من الصفر وتقفز الخسارة.
- **تطبيق Weight decay على الانحيازات ومعاملات التطبيع.** تُستثنى عادة.
- **البحث عن محسّن سحري قبل ضبط المعدل.**

## تمارين

**1.** التدرج ثابت ويساوي 1 مع $\beta = 0.9$. ما السرعة $m$ بعد خطوتين؟ وإلى أي قيمة تقترب؟

<details>
<summary>الحل</summary>

1 ثم 1.9، وتقترب من $1/(1-0.9) = 10$.

</details>

**2.** كم رقمًا إضافيًا يخزن Adam لنموذج فيه مليار معامل؟

<details>
<summary>الحل</summary>

ملياران: $m$ و$v$ لكل معامل. وبدقة `float32` ثمانية جيجابايت فوق الأوزان والتدرجات.

</details>

**3.** لماذا يتباعد SGD في الوادي إذا تجاوز المعدل 0.02؟

<details>
<summary>الحل</summary>

التحديث في الاتجاه الحاد $y \leftarrow y(1 - 100\eta)$. إذا كان $\eta > 0.02$ أصبح المعامل أصغر من $-1$، فتكبر القيمة مع كل خطوة.

</details>

## الخلاصة

- Momentum يراكم الاتجاه الثابت ويلغي التأرجح.
- RMSProp وAdam يعطيان كل وزن خطوة تناسبه.
- معدل التعلم أهم من اسم المحسّن.
- الإحماء ثم التناقص جدول شائع وفعال.

## المراجع

1. Kingma, Ba (2014)، [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
2. Loshchilov, Hutter (2017)، [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
3. Goh (2017)، [Why Momentum Really Works](https://distill.pub/2017/momentum/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/07-optimizers.md) · [السابق: شبكة عصبية دون مكتبات](../06-neural-networks/06-network-from-scratch.md) · [التالي: تهيئة الأوزان والتطبيع](../06-neural-networks/08-initialisation-and-normalisation.md)
<!-- /nav -->
