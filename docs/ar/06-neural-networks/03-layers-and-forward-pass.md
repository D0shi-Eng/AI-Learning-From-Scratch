<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/03-layers-and-forward-pass.md) · [السابق: دوال التنشيط](../06-neural-networks/02-activations.md) · [التالي: دوال الخسارة](../06-neural-networks/04-loss-functions.md)
<!-- /nav -->

# الطبقات والتمرير الأمامي

## ماذا ستتعلم

- تجميع الخلايا في طبقة تُكتب كضرب مصفوفات واحد.
- تتبع أشكال المصفوفات من المدخل إلى المخرج.
- حساب عدد معاملات أي شبكة وذاكرتها.

## المشكلة

كتبت خلية بحلقة `for`، ونجحت. الشبكة المتواضعة فيها آلاف الخلايا، وتمر بها آلاف الصور. حلقات متداخلة في Python ستستغرق ساعات. نحتاج إلى أن نحسب كل الخلايا وكل الأمثلة في عملية واحدة. وأكثر خطأ ستقابله في التعلم العميق هو `shapes not aligned`، وعلاجه أن تعرف شكل كل شيء قبل أن تكتبه.

## مثال من الحياة

لجنة من خمسة محكمين تقيّم متسابقين. لكل متسابق أربع درجات: الصوت، والأداء، والمظهر، والثقة. كل محكم يعطي كل درجة أهمية مختلفة ويخرج بحكم واحد. المحكمون الخمسة **طبقة**: ينظرون كلهم إلى الدرجات الأربع نفسها، ويخرج منهم خمسة أحكام. ثم تنظر لجنة ثانية إلى الأحكام الخمسة، لا إلى المتسابق، وتقرر الفائز.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["مدخل<br/>(32, 784)"] -->|"W1: (784, 128)"| H["مخفية<br/>(32, 128)"]
    H -->|"W2: (128, 10)"| O["مخرج<br/>(32, 10)"]
    O --> S["Softmax<br/>(32, 10)"]
```

## الشرح

**الطبقة** مجموعة خلايا ترى المدخل نفسه. نضع أوزان كل خلية في عمود من مصفوفة $W$، ونكتب الأمثلة صفوفًا في $X$:

$$Z = XW + b \qquad A = f(Z)$$

إذا كان لدينا 32 مثالًا في كل منها 784 رقمًا، و128 خلية، فالأشكال: $(32, 784) \times (784, 128) = (32, 128)$. الرقمان المتجاوران يجب أن يتطابقا، ثم يختفيان. والانحياز شكله $(128)$، ويُضاف إلى كل صف بقاعدة Broadcasting التي عرفتها.

**أسماء ستسمعها:** طبقة **المدخل** هي البيانات نفسها. والطبقات **المخفية** هي ما بين المدخل والمخرج. وتسمى الطبقة التي يتصل فيها كل مدخل بكل خلية **كثيفة** أو كاملة الاتصال (Dense, Fully connected, Linear). والشبكة المكونة منها MLP. و**العرض** عدد الخلايا في الطبقة، و**العمق** عدد الطبقات.

**التمرير الأمامي (Forward pass)** هو حساب المخرج من المدخل، طبقة بعد طبقة. ناتج كل طبقة هو مدخل التالية. لا يوجد تعلم هنا، بل حساب فقط. وعند استخدام النموذج بعد التدريب هذا كل ما يحدث.

**ماذا تتعلم الطبقات؟** لاحظ الباحثون في شبكات الصور أن الطبقات الأولى تلتقط أشياء بسيطة مثل الحواف، والتالية تركبها في أشكال، والأخيرة في أشياء كاملة. لم يبرمج أحد ذلك، بل ظهر من التدريب.

**عدد المعاملات** لطبقة تستقبل $n$ وتخرج $m$ هو $n \times m + m$. احسبه قبل التدريب دائمًا، لأنه يحدد الذاكرة: كل معامل بدقة `float32` يأخذ 4 بايتات. والتدريب يحتاج إلى أضعاف ذلك للتدرجات وحالة المحسّن والقيم الوسيطة.

**عميقة أم عريضة؟** أثبتت نظرية التقريب الشامل أن طبقة مخفية واحدة عريضة بما يكفي تستطيع أن تقرب أي دالة متصلة على مدى محدود. لكن النظرية لا تقول كم خلية تحتاج، ولا أن التدريب سيجد الأوزان. وعمليًا تصل الشبكات العميقة إلى نتائج أفضل بمعاملات أقل في مهام كثيرة.

## احسبها بيدك

المدخل $x = (1, 2)$، وطبقة من خليتين بدالة ReLU: أوزان الأولى $(1, 1)$ وانحيازها $-1$، وأوزان الثانية $(1, -1)$ وانحيازها 0.

- الأولى: $1 + 2 - 1 = 2$، ثم ReLU تعطي 2.
- الثانية: $1 - 2 + 0 = -1$، ثم ReLU تعطي 0.
- مخرج بأوزان $(3, 5)$ وانحياز 1: $3 \times 2 + 5 \times 0 + 1 = 7$.

## جرّبها بالكود

```python
import time
import numpy as np

def relu(z):
    return np.maximum(0, z)

def forward(X, layers):
    for i, (W, b) in enumerate(layers):
        X = X @ W + b
        if i < len(layers) - 1:                # لا تنشيط بعد طبقة المخرج
            X = relu(X)
    return X

tiny = [(np.array([[1.0, 1], [1, -1]]), np.array([-1.0, 0])), (np.array([[3.0], [5]]), np.array([1.0]))]
print("by hand:", forward(np.array([[1.0, 2.0]]), tiny))

def build(sizes, rng):
    return [(rng.normal(0, 0.1, (n, m)), np.zeros(m)) for n, m in zip(sizes, sizes[1:])]

rng = np.random.default_rng(0)
net = build([784, 128, 10], rng)
X = rng.random((32, 784))
for i, (W, b) in enumerate(net, 1):
    print(f"layer {i}: W{W.shape} b{b.shape} parameters={W.size + b.size}")
total = sum(W.size + b.size for W, b in net)
print("output", forward(X, net).shape, "total", total, f"= {total * 4 / 1024:.0f} KB in float32")
```

```text
by hand: [[7.]]
layer 1: W(784, 128) b(128,) parameters=100480
layer 2: W(128, 10) b(10,) parameters=1290
output (32, 10) total 101770 = 398 KB in float32
```

والآن الفرق بين الحلقات والمصفوفات، مع التأكد أن الناتج واحد:

```python
W, b = net[0]
def slow(X):
    return np.array([[sum(x[i] * W[i, j] for i in range(len(x))) + b[j] for j in range(W.shape[1])] for x in X])

start = time.perf_counter(); a = slow(X); loops = time.perf_counter() - start
start = time.perf_counter()
for _ in range(100):
    c = X @ W + b
matrix = (time.perf_counter() - start) / 100
print("same result:", np.allclose(a, c), " matrix is more than 100 times faster:", loops / matrix > 100)

try:
    X.T @ W
except ValueError as error:
    print("ValueError:", str(error)[:60])
```

```text
same result: True  matrix is more than 100 times faster: True
ValueError: matmul: Input operand 1 has a mismatch in its core dimension
```

## أخطاء شائعة

- **وضع التنشيط بعد طبقة المخرج** مع مهمة لا تحتاج إليه.
- **خلط الصفوف والأعمدة.** تخزن بعض المكتبات الأوزان بشكل $(m, n)$، ومنها PyTorch في `nn.Linear`. الحساب واحد والترتيب مختلف.
- **تمرير مثال واحد بشكل `(784,)`** إلى كود يتوقع دفعة. اجعله `(1, 784)`.
- **إصلاح خطأ الأشكال بتجربة `.T` عشوائيًا.** اكتب الأشكال على ورقة أولًا.

## تمارين

**1.** شبكة أحجامها 100 ← 50 ← 20 ← 3. كم معاملًا فيها؟

<details>
<summary>الحل</summary>

$5050 + 1020 + 63 = 6133$.

</details>

**2.** أشكال المدخل (64, 300) والأوزان (300, 16). ما شكل المخرج؟ وما شكل الانحياز؟

<details>
<summary>الحل</summary>

(64, 16) و(16,).

</details>

**3.** نموذج فيه 7 مليارات معامل. كم ذاكرة تحتاج أوزانه بدقة `float32`؟ و`float16`؟

<details>
<summary>الحل</summary>

28 جيجابايت، ثم 14. لذلك تُستخدم الدقة الأقل لتشغيل النماذج الكبيرة على أجهزة عادية.

</details>

## الخلاصة

- الطبقة ضرب مصفوفات زائد انحياز، ثم تنشيط.
- اكتب الأشكال قبل الكود.
- المعاملات في كل طبقة: $n \times m + m$.
- التمرير الأمامي حساب فقط، والتعلم يأتي بعده.

## المراجع

1. Nielsen، [Neural Networks and Deep Learning, chapter 2](http://neuralnetworksanddeeplearning.com/chap2.html)
2. Zeiler, Fergus (2013)، [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901)
3. Goodfellow et al.، [Deep Learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/03-layers-and-forward-pass.md) · [السابق: دوال التنشيط](../06-neural-networks/02-activations.md) · [التالي: دوال الخسارة](../06-neural-networks/04-loss-functions.md)
<!-- /nav -->
