<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/02-activations.md) · [السابق: العصبون الاصطناعي](../06-neural-networks/01-the-neuron.md) · [التالي: الطبقات والتمرير الأمامي](../06-neural-networks/03-layers-and-forward-pass.md)
<!-- /nav -->

# دوال التنشيط

## ماذا ستتعلم

- لماذا تنهار الشبكة إلى خط مستقيم من دون دالة تنشيط.
- مقارنة Sigmoid وTanh وReLU وGELU.
- مشكلتا تلاشي التدرج والخلايا الميتة، بالأرقام.

## المشكلة

كدست عشر طبقات لتحصل على نموذج قوي، فجاءت النتيجة مطابقة للانحدار الخطي. لم تخطئ في الكود، بل نسيت شيئًا صغيرًا بين الطبقات. هذا الشيء هو الفرق كله بين «شبكة عميقة» وجدول ضرب طويل ومكلف.

## مثال من الحياة

لديك مرايا مستوية. مهما وضعت منها خلف بعضها، تبقى الصورة مستقيمة الحواف، وتستطيع أن تستبدلها بمرآة أو اثنتين. لكن ضع مرآة منحنية واحدة بينها، فتبدأ الصور بالانثناء. الطبقات الخطية هي المرايا المستوية، ودالة التنشيط هي الانحناء.

## الفكرة بالرسم

```mermaid
flowchart TB
    L1["طبقة خطية"] --> A["تنشيط: انحناءة"]
    A --> L2["طبقة خطية"]
    L2 --> A2["تنشيط: انحناءة"]
    A2 --> O["شكل معقد"]
```

## الشرح

**لماذا الانهيار؟** طبقتان خطيتان متتاليتان: $W_2(W_1 x) = (W_2 W_1) x$. والمصفوفتان المضروبتان مصفوفة واحدة. فألف طبقة خطية تساوي طبقة واحدة. نضع بينهما دالة **غير خطية** كي لا يمكن دمجهما.

| الدالة | المعادلة | المدى | أين تجدها |
|---|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | من 0 إلى 1 | مخرج احتمال، وبوابات LSTM |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | من −1 إلى 1 | الشبكات المتكررة |
| ReLU | $\max(0, z)$ | من 0 فأكثر | شبكات الصور |
| GELU | $z \cdot \Phi(z)$ | من −0.17 تقريبًا فأكثر | كثير من نماذج Transformer |

الرمز $\Phi(z)$ هو احتمال أن يكون رقم من التوزيع الطبيعي أصغر من $z$. فتشبه GELU دالة ReLU لكن بزاوية ناعمة.

**تلاشي التدرج.** ميل sigmoid لا يزيد على 0.25، ويقترب من الصفر عند الأطراف. والتدرج يمر بكل الطبقات ضربًا في الميل: بعد عشر طبقات يصبح في أحسن الأحوال $0.25^{10} \approx 0.000001$ إذا كانت الأوزان حول 1. فلا تتعلم الطبقات الأولى شيئًا تقريبًا. هذه المشكلة عطلت الشبكات العميقة سنوات.

**لماذا نجحت ReLU؟** ميلها 1 بالضبط لكل قيمة موجبة، فيمر التدرج دون أن ينكمش. وحسابها أسرع: مقارنة واحدة. لكن لها عيبًا: ميلها صفر لكل قيمة سالبة. إذا أصبح مجموع خلية سالبًا مع كل الأمثلة توقفت عن التعلم، وتسمى **خلية ميتة** (Dead ReLU). سببه غالبًا معدل تعلم كبير. من الحلول Leaky ReLU التي تعطي ميلًا صغيرًا للجهة السالبة، وGELU الناعمة.

**ماذا تختار؟** في الطبقات المخفية ابدأ بـReLU أو GELU. وفي طبقة المخرج اختر بحسب المهمة: لا شيء للأرقام المستمرة، وsigmoid لنعم أو لا، وSoftmax لاختيار صنف من عدة أصناف. وفي النماذج اللغوية الحديثة سترى أيضًا SwiGLU، وسنشرحها في وحدة النماذج اللغوية.

## احسبها بيدك

$z = 2$ ثم $z = -2$:

- Sigmoid: ‏0.88 و0.12، والميل $0.88 \times 0.12 \approx 0.105$ في الحالتين.
- ReLU: ‏2 و0، والميل 1 و0.

## جرّبها بالكود

```python
import math
import numpy as np

rng = np.random.default_rng(0)
W1, W2, x = rng.normal(size=(8, 4)), rng.normal(size=(3, 8)), rng.normal(size=4)
print("two linear layers equal one:", np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x))

functions = {
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0),
}
for name, (f, slope) in functions.items():
    print(f"{name:8} f(-2)={f(-2.0):6.3f} f(2)={f(2.0):.3f} slope(2)={slope(2.0):.3f}")

def gelu(z):
    return z * 0.5 * (1 + math.erf(z / math.sqrt(2)))
print("gelu", [round(gelu(z), 3) for z in (-2, -0.75, 0, 2)])
```

```text
two linear layers equal one: True
sigmoid  f(-2)= 0.119 f(2)=0.881 slope(2)=0.105
tanh     f(-2)=-0.964 f(2)=0.964 slope(2)=0.071
relu     f(-2)= 0.000 f(2)=2.000 slope(2)=1.000
gelu [-0.046, -0.17, 0.0, 1.954]
```

والآن نمرر تدرجًا مقداره 1 إلى الخلف عبر 20 طبقة، ونقيس ما يصل إلى الطبقة الأولى:

```python
def first_layer_gradient(name, depth=20, width=100):
    f, slope = functions[name]
    scale = {"sigmoid": 1.0, "tanh": 1.0, "relu": 2.0}[name]        # تباين بداية شائع لكل دالة
    rng = np.random.default_rng(0)
    layers, a = [], rng.normal(size=width)
    for _ in range(depth):
        W = rng.normal(0, math.sqrt(scale / width), (width, width))
        z = W @ a
        layers.append((W, slope(z)))
        a = f(z)
    g = np.ones(width) / math.sqrt(width)
    for W, s in reversed(layers):
        g = W.T @ (g * s)
    return np.linalg.norm(g)

for name in functions:
    print(f"{name:8} gradient at the first layer: {first_layer_gradient(name):.1e}")

z = rng.normal(size=(1000, 50)) @ rng.normal(size=(50, 200))
for shift in (0, -20):
    print(f"bias {shift:3}: dead neurons {((z + shift) <= 0).all(axis=0).mean():.0%}")
```

```text
sigmoid  gradient at the first layer: 1.7e-13
tanh     gradient at the first layer: 1.8e-01
relu     gradient at the first layer: 6.1e+00
bias   0: dead neurons 0%
bias -20: dead neurons 20%
```

لم يصل شيء يذكر مع sigmoid، وانكمش التدرج قليلًا مع tanh، وبقي مع ReLU في الحجم المعتاد نفسه تقريبًا. وفي السطرين الأخيرين دفعنا الانحياز إلى قيمة سالبة كبيرة، كما قد يفعل معدل تعلم مفرط، فماتت خلية من كل خمس خلايا، ولم يعد يوقظها أي مثال.

## أخطاء شائعة

- **وضع ReLU في طبقة المخرج** لنموذج يجب أن يتوقع قيمًا سالبة.
- **تطبيق Softmax أو sigmoid مرتين:** مرة في النموذج ومرة داخل دالة الخسارة.
- **نسيان التنشيط بين طبقتين.** لا يظهر خطأ، بل تضيع طبقة.
- **استخدام sigmoid في طبقات مخفية كثيرة.**

## تمارين

**1.** ما أكبر قيمة لميل sigmoid؟ وعند أي $z$؟

<details>
<summary>الحل</summary>

الميل $a(1-a)$، وأكبره عند $a = 0.5$، أي $z = 0$، وقيمته 0.25.

</details>

**2.** أي تنشيط تختار لمخرج نموذج يتوقع: درجة الحرارة؟ هل الصورة قطة؟ أي رقم من 0 إلى 9؟

<details>
<summary>الحل</summary>

لا شيء، ثم sigmoid، ثم Softmax على عشرة مخرجات.

</details>

**3.** شبكة فيها ReLU، و40% من خلاياها مخرجها صفر لمثال معين. هل هذه مشكلة؟

<details>
<summary>الحل</summary>

لا، هذا طبيعي ومفيد، فلكل مثال مجموعة خلايا نشطة. المشكلة أن تكون الخلية صفرًا مع **كل** الأمثلة.

</details>

## الخلاصة

- من دون تنشيط غير خطي تساوي كل الطبقات طبقة واحدة.
- ميل sigmoid الصغير يلاشي التدرج في الشبكات العميقة.
- تحافظ ReLU على التدرج لكنها قد تموت.
- اختر تنشيط المخرج بحسب المهمة.

## المراجع

1. Glorot et al. (2011)، [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html)
2. Hendrycks, Gimpel (2016)، [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)
3. PyTorch، [Non-linear Activations](https://docs.pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/02-activations.md) · [السابق: العصبون الاصطناعي](../06-neural-networks/01-the-neuron.md) · [التالي: الطبقات والتمرير الأمامي](../06-neural-networks/03-layers-and-forward-pass.md)
<!-- /nav -->
