<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/05-backpropagation.md) · [السابق: دوال الخسارة](../06-neural-networks/04-loss-functions.md) · [التالي: شبكة عصبية دون مكتبات](../06-neural-networks/06-network-from-scratch.md)
<!-- /nav -->

# الانتشار العكسي خطوة بخطوة

## ماذا ستتعلم

- كيف يعرف كل وزن نصيبه من الخطأ.
- تطبيق قاعدة السلسلة على شبكة كاملة باليد.
- كتابة محرك تفاضل صغير يشبه فكرة PyTorch.

## المشكلة

في الشبكة مليون وزن، وخطأ واحد في النهاية. من المسؤول؟ تستطيع أن تحرك كل وزن قليلًا وتعيد الحساب لترى أثره، لكن ذلك يعني مليون تمرير أمامي لخطوة تدريب واحدة. الانتشار الخلفي يعطيك المليون جواب بتكلفة تمرير أمامي واحد وآخر خلفي. ومن دونه لما وُجد التعلم العميق الذي نعرفه.

## مثال من الحياة

وصل الطبق مالحًا. يقول الزبون للنادل: «مالح جدًا». يسأل النادل الطاهي: كم أثر المرق في الملوحة؟ وكم أثر الصلصة؟ ثم يسأل الطاهي من أعد المرق: كم أثر الملح الذي وضعته أنت؟ كل شخص يعرف فقط أثره في الخطوة التالية له، ويضربه في اللوم الذي وصله، ثم يمرره إلى من قبله. لا أحد يحتاج إلى أن يفهم المطبخ كله.

## الفكرة بالرسم

```mermaid
flowchart LR
    W["w"] --> M["×"]
    X["x"] --> M
    M -->|"z"| P["+"]
    B["b"] --> P
    P --> R["ReLU"]
    R --> L["الخسارة"]
    L -.->|"اللوم يعود"| R
    R -.-> P
    P -.-> M
```

## الشرح

**قاعدة السلسلة** من درس المشتقات: إذا أثر $w$ في $z$، وأثر $z$ في $L$، فإن:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w}$$

الشبكة سلسلة طويلة من العمليات البسيطة. لكل عملية **مشتقة محلية** سهلة:

| العملية | ماذا تمرر إلى الخلف |
|---|---|
| $a + b$ | التدرج نفسه إلى الاثنين |
| $a \times b$ | التدرج × الطرف الآخر |
| ReLU | التدرج إذا كان المدخل موجبًا، وإلا صفر |
| قيمة استُخدمت مرتين | نجمع التدرجين |

السطر الأخير يُنسى كثيرًا: إذا أثرت القيمة في الخسارة من طريقين فمجموع الأثرين هو أثرها.

**لماذا من الخلف إلى الأمام؟** لأن الخسارة رقم واحد والأوزان كثيرة. عندما نبدأ من الخسارة نحسب تدرج كل قيمة وسيطة مرة واحدة ونعيد استخدامه لكل ما قبلها. ولو بدأنا من الأوزان لأعدنا الحساب لكل وزن.

**للطبقات الكاملة** نكتب القاعدة بالمصفوفات. إذا كانت $Z = XW + b$، ووصلنا من الأمام $G = \partial L / \partial Z$:

$$\frac{\partial L}{\partial W} = X^\top G \qquad \frac{\partial L}{\partial b} = \sum_{\text{rows}} G \qquad \frac{\partial L}{\partial X} = G W^\top$$

لا تحفظها، بل استنتجها من الأشكال: يجب أن يكون شكل تدرج $W$ مثل شكل $W$ بالضبط، ولا توجد إلا طريقة واحدة طبيعية لضرب $X$ و$G$ تعطي ذلك.

**الثمن هو الذاكرة.** يحتاج التمرير الخلفي إلى القيم التي حسبناها في التمرير الأمامي، فيجب أن نحتفظ بها. لذلك يحتاج التدريب إلى ذاكرة أكبر بكثير من الاستخدام.

## احسبها بيدك

$x = 3$، و$w = 2$، و$b = -1$، والجواب الصحيح 4. الخلية ReLU والخسارة مربع الخطأ.

- **إلى الأمام:** $z = 6 - 1 = 5$، و$a = 5$، و$L = (5-4)^2 = 1$.
- **إلى الخلف:** $\partial L/\partial a = 2(5-4) = 2$. وReLU موجبة فيمر 2.
- $\partial L/\partial b = 2$، و$\partial L/\partial w = 2 \times x = 6$.
- **التحديث** بمعدل 0.01: $w = 1.94$ و$b = -1.02$. المخرج الجديد 4.8، والخسارة 0.64. تحسنت.

## جرّبها بالكود

هذا محرك تفاضل كامل في نحو ثلاثين سطرًا، وفكرته مأخوذة من مشروع micrograd التعليمي [2]. كل قيمة تتذكر من أين جاءت:

```python
class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = data, 0.0
        self.parents = parents                   # أزواج: (القيمة السابقة، المشتقة المحلية)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def relu(self):
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),))

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for parent, _ in v.parents:
                    visit(parent)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):                # كل قيمة بعد كل من استخدمها
            for parent, local in v.parents:
                parent.grad += v.grad * local    # += لأن القيمة قد تُستخدم مرتين

x, w, b = Value(3.0), Value(2.0), Value(-1.0)
error = (w * x + b).relu() + (-4.0)
loss = error * error
loss.backward()
print("loss", loss.data, "dw", w.grad, "db", b.grad)
```

```text
loss 1.0 dw 6.0 db 2.0
```

طابق المحرك الحساب اليدوي. والآن نجعله يحل XOR، المسألة التي هزمت الخلية الواحدة، دون أن نعطيه الأوزان:

```python
import random

def train(seed, steps=600, hidden=4):
    rng = random.Random(seed)
    new = lambda: Value(rng.uniform(-1, 1))
    layer1 = [([new(), new()], new()) for _ in range(hidden)]
    layer2 = ([new() for _ in range(hidden)], new())
    weights = [v for ws, b in layer1 + [layer2] for v in (*ws, b)]

    def predict(a, b):
        h = [(ws[0] * a + ws[1] * b + bias).relu() for ws, bias in layer1]
        return sum((w * v for w, v in zip(layer2[0], h)), layer2[1])

    data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
    for _ in range(steps):
        total = Value(0.0)
        for point, target in data:
            e = predict(*point) + (-target)
            total = total + e * e
        for v in weights:
            v.grad = 0.0
        total.backward()
        for v in weights:
            v.data -= 0.05 * v.grad
    return total.data, [round(predict(*p).data, 2) for p, _ in data]

for seed in range(4):
    loss, outputs = train(seed)
    print(f"seed={seed} loss={loss:.4f} outputs={outputs}")
```

```text
seed=0 loss=0.0000 outputs=[0.0, 1.0, 1.0, 0.0]
seed=1 loss=0.5000 outputs=[0.5, 1.0, 0.5, 0.0]
seed=2 loss=0.0000 outputs=[0.0, 1.0, 1.0, 0.0]
seed=3 loss=0.5000 outputs=[0.5, 1.0, 0.5, 0.0]
```

وجدت الشبكة الأوزان وحدها. وقد تلاحظ أن بعض البدايات لا تصل إلى الحل: خلايا ReLU ماتت أو علق التدريب. لهذا نهتم بالتهيئة وبعدد الخلايا، وهو موضوع درس قادم.

## أخطاء شائعة

- **نسيان تصفير التدرجات قبل كل خطوة.** تتراكم مع القديمة. ستقابل هذا الخطأ في PyTorch أيضًا.
- **استخدام `=` بدل `+=`** عندما تُستخدم القيمة أكثر من مرة.
- **تحديث وزن قبل أن يكتمل التمرير الخلفي.** احسب كل التدرجات أولًا.
- **كتابة مشتقة دون فحص.** قارنها بالفروق الصغيرة دائمًا.

## تمارين

**1.** $L = (a \times b) + a$ مع $a = 3$ و$b = 4$. احسب تدرج $a$ وتدرج $b$ باليد.

<details>
<summary>الحل</summary>

تدرج $a$ من طريقين: $b + 1 = 5$. وتدرج $b$ هو $a = 3$.

</details>

**2.** أضف إلى المحرك دالة `tanh`. ما المشتقة المحلية؟

<details>
<summary>الحل</summary>

بعد `t = math.tanh(self.data)` أعد `Value(t, ((self, 1 - t * t),))`.

</details>

**3.** شكل $X$ هو (32, 784) وشكل $G$ هو (32, 128). ما شكل $X^\top G$؟ وهل يطابق $W$؟

<details>
<summary>الحل</summary>

(784, 128)، وهو شكل $W$ بالضبط.

</details>

## الخلاصة

- كل عملية تضرب التدرج الذي وصلها في مشتقتها المحلية وتمرره إلى الخلف.
- نبدأ من الخسارة لأنها رقم واحد والأوزان كثيرة.
- نجمع التدرجات عندما تُستخدم القيمة أكثر من مرة.
- تطلب الطريقة حفظ القيم الوسيطة، فتزيد الذاكرة.

## المراجع

1. Rumelhart, Hinton, Williams (1986)، [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)
2. Karpathy، [micrograd](https://github.com/karpathy/micrograd)
3. Stanford CS231n، [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/05-backpropagation.md) · [السابق: دوال الخسارة](../06-neural-networks/04-loss-functions.md) · [التالي: شبكة عصبية دون مكتبات](../06-neural-networks/06-network-from-scratch.md)
<!-- /nav -->
