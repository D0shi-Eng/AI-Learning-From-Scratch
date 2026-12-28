<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/08-initialisation-and-normalisation.md) · [السابق: المحسّنات: من SGD إلى AdamW](../06-neural-networks/07-optimizers.md) · [التالي: Dropout وتقنيات منع الحفظ](../06-neural-networks/09-regularisation.md)
<!-- /nav -->

# تهيئة الأوزان والتطبيع

## ماذا ستتعلم

- لماذا تحدد أول أرقام عشوائية مصير التدريب.
- تهيئة Xavier وHe، ومن أين تأتي معادلتاهما.
- كتابة BatchNorm وLayerNorm والفرق بينهما.

## المشكلة

شبكتان متطابقتان بالبيانات نفسها والمحسّن نفسه. تتعلم الأولى خلال دقائق، ولا تتعلم الثانية أبدًا. الفرق الوحيد: بدأت أوزان الثانية أكبر قليلًا. في الشبكات العميقة يتضاعف كل خطأ صغير في الحجم مع كل طبقة، وبعد خمسين طبقة تجد أرقامك كلها أصفارًا أو `nan`.

## مثال من الحياة

لعبة الهاتف: يهمس كل شخص للذي بعده. إذا خفض كل واحد صوته 10% فلن يسمع العاشر شيئًا يذكر، ولن يسمع الخمسون أي شيء. وإذا رفعه كل واحد 10% انتهت اللعبة بصراخ يؤذي الأذن. كي تصل الرسالة سليمة يجب أن يكرر كل شخص بالمستوى نفسه الذي سمع به. التهيئة تضبط هذا المستوى في البداية، والتطبيع يعيد ضبطه في أثناء اللعب.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["أوزان صغيرة جدًا"] --> A1["الإشارة تتلاشى"]
    B["أوزان مناسبة"] --> B1["الحجم ثابت في كل طبقة"]
    C["أوزان كبيرة جدًا"] --> C1["الإشارة تنفجر"]
```

## الشرح

**من أين تأتي المعادلة؟** الخلية تجمع $n$ حاصل ضرب. وعندما تجمع $n$ رقمًا مستقلًا يتضاعف التباين $n$ مرة:

$$\text{Var}(z) = n \cdot \text{Var}(w) \cdot \text{Var}(x)$$

كي يبقى التباين كما هو نحتاج إلى $\text{Var}(w) = 1/n$. هذه فكرة **Xavier**، والصيغة الأصلية تستخدم متوسط عدد المداخل والمخارج كي تناسب التمرير الخلفي أيضًا: $2/(n_{in}+n_{out})$. ومع **ReLU** يضيع نصف الإشارة عند الصفر، فنضاعف التباين: $2/n$، وهي تهيئة **He**.

**لماذا عشوائية أصلًا؟** لو بدأت كل الخلايا بالأوزان نفسها لحصلت كلها على التدرج نفسه وبقيت نسخًا متطابقة. العشوائية تكسر هذا التماثل. أما الانحيازات فتبدأ بصفر دون مشكلة.

**التطبيع في أثناء التدريب.** التهيئة تضبط البداية فقط، والأوزان تتغير. لذلك نضع بين الطبقات عملية تعيد الأرقام إلى متوسط 0 وانحراف 1، ثم تضرب في معامل $\gamma$ وتضيف $\beta$، وكلاهما يتعلمه النموذج:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \qquad y = \gamma \hat{x} + \beta$$

السؤال: متوسط **ماذا**؟

| | BatchNorm | LayerNorm |
|---|---|---|
| يحسب المتوسط على | أمثلة الدفعة، لكل خاصية | خصائص المثال الواحد |
| يعتمد على بقية الدفعة | نعم | لا |
| وقت الاستخدام | متوسطات محفوظة من التدريب | الحساب نفسه |
| أين | شبكات الصور | نماذج Transformer |

**RMSNorm** نسخة أبسط من LayerNorm: تقسم على جذر متوسط المربعات دون طرح المتوسط. وتستخدمها نماذج لغوية حديثة كثيرة لأنها أرخص.

وهناك أداة ثالثة تساعد في العمق: **الوصلات المتبقية** (Residual connections) $y = x + f(x)$، التي تترك طريقًا مباشرًا للإشارة وللتدرج. ستراها في وحدتي الصور وTransformer.

## احسبها بيدك

طبقة لها 512 مدخلًا مع ReLU. تهيئة He: الانحراف $\sqrt{2/512} = 0.0625$. وLayerNorm للصف $(1, 2, 3)$: المتوسط 2، والتباين $2/3$، والانحراف 0.816، فالناتج $(-1.22,\ 0,\ 1.22)$.

## جرّبها بالكود

```python
import numpy as np

def signal(std, normalise=False, depth=50, width=256):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, width))
    for _ in range(depth):
        z = a @ rng.normal(0, std, (width, width))
        a = np.maximum(0, layer_norm(z) if normalise else z)
    return np.sqrt((a ** 2).mean())

def layer_norm(x, eps=1e-5):
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + eps)

def batch_norm(x, eps=1e-5):
    return (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0) + eps)

print("by hand:", layer_norm(np.array([1.0, 2, 3])).round(2))
he = np.sqrt(2 / 256)
for name, std in [("half of He", he / 2), ("Xavier", np.sqrt(1 / 256)), ("He", he), ("double He", he * 2)]:
    print(f"{name:10} size after 50 layers={signal(std):.1e}   with LayerNorm={signal(std, True):.2f}")
```

```text
by hand: [-1.22  0.    1.22]
half of He size after 50 layers=3.5e-16   with LayerNorm=0.70
Xavier     size after 50 layers=1.2e-08   with LayerNorm=0.70
He         size after 50 layers=3.9e-01   with LayerNorm=0.70
double He  size after 50 layers=4.4e+14   with LayerNorm=0.70
```

فرق الضعف في البداية أصبح فرقًا هائلًا بعد 50 طبقة. وLayerNorm جعل الحجم مستقلًا عن التهيئة تمامًا. والآن الفرق بين النوعين: هل يتغير ناتج مثال إذا تغير جيرانه في الدفعة؟

```python
rng = np.random.default_rng(0)
batch = rng.normal(3, 2, (8, 5))
other = batch.copy()
other[1:] = rng.normal(-5, 1, (7, 5))              # المثال الأول نفسه وجيران مختلفون
for f in (batch_norm, layer_norm):
    print(f"{f.__name__}: first example unchanged = {np.allclose(f(batch)[0], f(other)[0])}")
print("BatchNorm with a batch of one:", batch_norm(batch[:1]).round(2))

W = np.full((5, 4), 0.3)
z = batch @ W
print("identical neurons:", np.allclose(z, z[:, :1]), " identical gradients:", np.allclose(batch.T @ (z - 1), (batch.T @ (z - 1))[:, :1]))
```

```text
batch_norm: first example unchanged = False
layer_norm: first example unchanged = True
BatchNorm with a batch of one: [[0. 0. 0. 0. 0.]]
identical neurons: True  identical gradients: True
```

مع دفعة من مثال واحد يمحو BatchNorm كل شيء. والسطر الأخير يؤكد مشكلة التماثل: خلايا متطابقة تحصل على تدرج متطابق فلا تفترق أبدًا.

## أخطاء شائعة

- **نسيان وضع الشبكة في وضع التقييم** مع BatchNorm. يتغير الجواب بحسب من معه في الدفعة.
- **استخدام BatchNorm مع دفعات صغيرة جدًا.** التقديرات مليئة بالضجيج.
- **تهيئة كل الأوزان بالقيمة نفسها.**
- **الظن أن التطبيع يعالج معدل تعلم سيئًا.** يوسع المدى المقبول ولا يلغي الحاجة إلى الضبط.

## تمارين

**1.** طبقة لها 100 مدخل، والمدخلات تباينها 1، والأوزان تباينها 0.04. ما تباين الناتج؟ وماذا يحدث بعد 10 طبقات خطية مثلها؟

<details>
<summary>الحل</summary>

$100 \times 0.04 = 4$. وبعد عشر طبقات $4^{10} \approx 10^6$.

</details>

**2.** لماذا يناسب LayerNorm توليد النصوص كلمة كلمة أكثر من BatchNorm؟

<details>
<summary>الحل</summary>

عند التوليد تكون الدفعة غالبًا مثالًا واحدًا والأطوال مختلفة. LayerNorm لا ينظر إلا إلى المثال نفسه، فيعمل كما عمل في التدريب.

</details>

**3.** ما فائدة $\gamma$ و$\beta$ بعد أن وحدنا كل شيء؟

<details>
<summary>الحل</summary>

يعيدان للنموذج حرية اختيار الحجم والإزاحة إذا كان ذلك مفيدًا، وحتى إلغاء التطبيع إذا لزم.

</details>

## الخلاصة

- يجب أن يبقى حجم الإشارة ثابتًا عبر الطبقات.
- Xavier للدوال المتناظرة، وHe لـReLU.
- BatchNorm يعتمد على الدفعة، وLayerNorm على المثال وحده.
- العشوائية ضرورية لكسر التماثل.

## المراجع

1. He et al. (2015)، [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)
2. Ioffe, Szegedy (2015)، [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167)
3. Ba et al. (2016)، [Layer Normalization](https://arxiv.org/abs/1607.06450)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/08-initialisation-and-normalisation.md) · [السابق: المحسّنات: من SGD إلى AdamW](../06-neural-networks/07-optimizers.md) · [التالي: Dropout وتقنيات منع الحفظ](../06-neural-networks/09-regularisation.md)
<!-- /nav -->
