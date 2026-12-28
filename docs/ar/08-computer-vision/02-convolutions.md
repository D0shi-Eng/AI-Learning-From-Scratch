<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/02-convolutions.md) · [السابق: الصورة أرقام](../08-computer-vision/01-images-as-numbers.md) · [التالي: الشبكات الالتفافية](../08-computer-vision/03-cnn.md)
<!-- /nav -->

# الالتفاف والمرشحات

## ماذا ستتعلم

- الالتفاف: مرشح صغير ينزلق على الصورة.
- مرشحات الحواف والتنعيم، وحسابها يدويًا.
- الحشو والخطوة، وحجم الناتج.

## المشكلة

الشبكة العادية تعامل كل بكسل كمدخل مستقل، فلا تعرف أن البكسلين متجاوران. لو أُزيح الرقم بكسلًا واحدًا، صار نمطًا مختلفًا تمامًا بالنسبة لها. والصورة 224 × 224 الملونة تعني 150 ألف مدخل، فطبقة واحدة بألف عصبون تحتاج إلى 150 مليون وزن. نحتاج إلى عملية تنظر إلى الجيران، وتستخدم الأوزان نفسها في كل مكان.

## مثال من الحياة

عدسة مكبرة صغيرة تمررها فوق صفحة بحثًا عن كلمة. العدسة نفسها في كل مكان، وتنظر إلى جزء صغير كل مرة، وتخبرك أين وجدت ما تبحث عنه. المرشح هو العدسة، والناتج خريطة تقول أين ظهر النمط.

## الفكرة بالرسم

```mermaid
flowchart TB
    I["الصورة 8 × 8"] -->|"نافذة 3 × 3 تنزلق"| K["ضرب في المرشح وجمع"]
    K --> O["خريطة 6 × 6: أين ظهر النمط"]
```

## الشرح

**العملية.** نضع مرشحًا صغيرًا، مثلًا 3 × 3 أرقام، فوق زاوية الصورة، ونضرب كل رقم فيه في البكسل تحته، ونجمع التسعة، فيخرج رقم واحد. ثم نزيح المرشح بكسلًا ونكرر. الناتج صورة جديدة تسمى خريطة السمات. القيمة كبيرة حيث تشبه المنطقة المرشح.

**مرشحات مشهورة.** مرشح التنعيم يأخذ متوسط الجيران، فيمحو الضجيج والتفاصيل. مرشح Sobel الأفقي يطرح العمود الأيسر من الأيمن، فيكون كبيرًا عند الحواف العمودية حيث يتغير الضوء من اليسار إلى اليمين. في الشبكات الالتفافية لا نكتب المرشحات باليد: الشبكة تتعلمها.

**الحجم والحشو والخطوة.** صورة بعرض $W$ ومرشح بعرض $k$ يعطيان ناتجًا بعرض $W - k + 1$: الصورة تصغر. الحشو (padding) يضيف أصفارًا حول الصورة، فحشو $p = (k-1)/2$ يحافظ على الحجم. والخطوة (stride) $s$ تعني إزاحة المرشح $s$ بكسلات، فيصغر الناتج. القاعدة العامة: $\lfloor (W + 2p - k)/s \rfloor + 1$.

**لماذا ينجح.** المرشح نفسه في كل مكان (مشاركة الأوزان)، فمرشح 3 × 3 له تسعة أوزان فقط مهما كبرت الصورة. وينظر إلى الجيران فقط (الاتصال المحلي). وإذا أُزيحت الصورة، أُزيحت الخريطة معها. في الحقيقة تحسب المكتبات «الارتباط المتقاطع» دون قلب المرشح، لكن الاسم الشائع التفاف.

## احسبها بيدك

منطقة 3 × 3 من صورة: الصف الأول $[0, 0, 9]$، والثاني $[0, 0, 9]$، والثالث $[0, 0, 9]$: حافة بين ظلام يسار وضوء يمين. مرشح Sobel الأفقي: $[-1, 0, 1]$ ثم $[-2, 0, 2]$ ثم $[-1, 0, 1]$. الناتج $(-1 \cdot 0 + 1 \cdot 9) + (-2 \cdot 0 + 2 \cdot 9) + (-1 \cdot 0 + 1 \cdot 9) = 9 + 18 + 9 = 36$. وفي منطقة متجانسة، كل البكسلات 9، يكون الناتج $9 - 9 + 18 - 18 + 9 - 9 = 0$.

## جرّبها بالكود

```python
import numpy as np
import torch
from sklearn.datasets import load_digits

def convolve(image, kernel, padding=0, stride=1):
    image = np.pad(image, padding)
    k = kernel.shape[0]
    size = (image.shape[0] - k) // stride + 1
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            window = image[i * stride:i * stride + k, j * stride:j * stride + k]
            out[i, j] = (window * kernel).sum()
    return out

region = np.array([[0, 0, 9]] * 3)
sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
print("edge region:", convolve(region, sobel)[0, 0], " flat region:", convolve(np.full((3, 3), 9), sobel)[0, 0])

image = load_digits().images[0]
edges = convolve(image, sobel, padding=1)
print("output sizes: no padding", convolve(image, sobel).shape, "padding 1", edges.shape, "stride 2", convolve(image, sobel, 1, 2).shape)
for row in edges.astype(int):
    print(" ".join(f"{v:4d}" for v in row))

torch_out = torch.nn.functional.conv2d(torch.tensor(image)[None, None], torch.tensor(sobel, dtype=torch.float64)[None, None], padding=1)
print("same as PyTorch conv2d:", np.allclose(torch_out[0, 0].numpy(), edges))
weights_dense = (8 * 8) * (8 * 8)
print(f"weights for 8x8 -> 8x8: dense layer {weights_dense}, one 3x3 filter {sobel.size}")
```

```text
edge region: 36.0  flat region: 0.0
output sizes: no padding (6, 6) padding 1 (8, 8) stride 2 (4, 4)
   0   23   41    5  -24  -23  -17   -5
   3   46   42  -17   -3  -11  -42  -18
  10   55    9  -45   26   19  -45  -29
  16   47  -14  -47   34   32  -36  -32
  18   39  -18  -38   38   30  -38  -31
  15   44  -10  -32   40   10  -45  -22
   8   45   15  -14   13  -24  -36   -7
   2   26   29    4  -19  -30  -12    0
same as PyTorch conv2d: True
weights for 8x8 -> 8x8: dense layer 4096, one 3x3 filter 9
```

الخريطة موجبة على الحافة اليسرى للصفر حيث يزداد الضوء، وسالبة على اليمنى حيث يقل، وصفر تقريبًا في المناطق المتجانسة. ودالتنا الصغيرة تطابق `conv2d` في PyTorch. والمرشح الواحد بتسعة أوزان مقابل 4096 للطبقة الكاملة.

## أخطاء شائعة

- **نسيان الحشو.** الصورة تصغر مع كل طبقة حتى تختفي.
- **حساب حجم الناتج بالتخمين.** استخدم القاعدة.
- **ظن أن المرشحات تُكتب باليد في الشبكات.** الشبكة تتعلمها.
- **خلط الالتفاف الرياضي بما تحسبه المكتبات.** المكتبات لا تقلب المرشح.
- **مرشح بعدد قنوات خاطئ.** مرشح الصورة الملونة شكله 3 × k × k.

## تمارين

**1.** صورة 32 × 32، ومرشح 5 × 5، وحشو 2، وخطوة 1. ما حجم الناتج؟

<details>
<summary>الحل</summary>

$(32 + 4 - 5)/1 + 1 = 32$.

</details>

**2.** طبّق مرشح التنعيم 3 × 3 (كل خانة $1/9$) على منطقة نصفها 0 ونصفها 9: الأعمدة $[0, 9, 9]$.

<details>
<summary>الحل</summary>

المجموع $3 \times (0 + 9 + 9) = 54$، مقسومًا على 9 يساوي 6: الحافة صارت ناعمة.

</details>

**3.** كم وزنًا في طبقة التفاف تأخذ 3 قنوات وتخرج 16 بمرشحات 3 × 3 مع الانحياز؟

<details>
<summary>الحل</summary>

$16 \times 3 \times 3 \times 3 + 16 = 448$.

</details>

## الخلاصة

- الالتفاف مرشح صغير ينزلق ويضرب ويجمع.
- مشاركة الأوزان والاتصال المحلي يوفران الأوزان ويحترمان الجيرة.
- حجم الناتج $\lfloor (W + 2p - k)/s \rfloor + 1$.
- Sobel يكشف الحواف، والتنعيم يمحو الضجيج، والشبكة تتعلم مرشحاتها.

## المراجع

1. Dumoulin & Visin (2016)، [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
2. Goodfellow, Bengio & Courville (2016)، [Deep Learning, chapter 9: Convolutional Networks](https://www.deeplearningbook.org/contents/convnets.html)
3. PyTorch، [torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/02-convolutions.md) · [السابق: الصورة أرقام](../08-computer-vision/01-images-as-numbers.md) · [التالي: الشبكات الالتفافية](../08-computer-vision/03-cnn.md)
<!-- /nav -->
