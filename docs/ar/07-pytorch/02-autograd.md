<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/02-autograd.md) · [السابق: الموترات](../07-pytorch/01-tensors.md) · [التالي: بناء النماذج بـ nn.Module](../07-pytorch/03-modules.md)
<!-- /nav -->

# الاشتقاق التلقائي

## ماذا ستتعلم

- ترك PyTorch يحسب كل التدرجات عنك.
- معنى `requires_grad` و`backward` و`no_grad`.
- التأكد من نتيجته بمحركك الذي كتبته سابقًا.

## المشكلة

كتبت خمسة أسطر للتمرير الخلفي لشبكة من طبقتين، واحتجت إلى فحص كي تثق بها. تخيل نموذجًا فيه مئة طبقة من عشرة أنواع. لا أحد يشتق ذلك بيده. نحتاج إلى أداة تراقب الحسابات الأمامية، ثم تطبق قاعدة السلسلة وحدها. هذه الأداة هي **Autograd**.

## مثال من الحياة

تمشي في متاهة وتفرد خلفك خيطًا. لا تحتاج إلى خريطة كي تعود: اتبع الخيط إلى الخلف. ينشر Autograd هذا الخيط في أثناء التمرير الأمامي، فيسجل كل عملية ومدخلاتها. وعندما تستدعي `backward()` يتبعه من الخسارة إلى كل وزن. وبعد العودة يُرمى الخيط، ويُفرد خيط جديد في الخطوة التالية.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["w<br/>requires_grad"] --> M["MulBackward"]
    X["x"] --> M
    M --> A["AddBackward"]
    B["b<br/>requires_grad"] --> A
    A --> P["PowBackward"]
    P --> L["loss"]
    L -.->|"backward()"| W
    L -.-> B
```

## الشرح

**الفكرة هي نفسها** التي كتبتها في صنف `Value`: كل نتيجة تتذكر آباءها ومشتقتها المحلية. الفرق أن PyTorch يعمل على Tensors كاملة ويعرف مشتقات مئات العمليات.

**أربع قواعد تكفيك:**

1. ضع `requires_grad=True` على ما تريد تدرجه. أوزان الطبقات الجاهزة مضبوطة على ذلك.
2. استدع `loss.backward()` على **رقم واحد**. تظهر التدرجات في `.grad` بشكل الوزن نفسه.
3. التدرجات **تتراكم**. يضيف كل استدعاء إلى `.grad` ولا يستبدلها، فصفّرها قبل كل خطوة.
4. ضع التحديث والتقييم داخل `torch.no_grad()`، كي لا يُسجل ما لا يحتاج إلى تدرج، فتوفر الذاكرة والوقت.

**لماذا التراكم وليس الاستبدال؟** لأن القيمة المستخدمة مرتين تحتاج إلى جمع تدرجيها، كما رأيت. وللتراكم فائدة ثانية: إذا لم تتسع الذاكرة لدفعة من 64 فمرر أربع دفعات من 16 ثم حدّث مرة واحدة. وهذا اسمه **تجميع التدرجات** (Gradient accumulation).

**متى يُرمى الخيط؟** بعد `backward()` تحذف PyTorch القيم الوسيطة لتوفر الذاكرة. لذلك يعطي استدعاء ثانٍ على الخسارة نفسها خطأ، ويجب أن تحسبها من جديد.

**القطع المتعمد.** `x.detach()` تعطي القيمة نفسها مقطوعة عن الخيط، فلا يمر التدرج منها. تفيدك عند حفظ قيمة للعرض، وعندما يكون أحد النموذجين معلمًا لا نريد تدريبه.

## احسبها بيدك

$L = (wx + b - y)^2$ مع $w=2$ و$x=3$ و$b=-1$ و$y=4$. الخطأ $5 - 4 = 1$، فيكون $\partial L/\partial w = 2 \times 1 \times 3 = 6$ و$\partial L/\partial b = 2$. هذه أرقام درس الانتشار الخلفي نفسها.

## جرّبها بالكود

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-1.0, requires_grad=True)

def loss():
    return (w * 3 + b - 4) ** 2

value = loss()
value.backward()
print("loss", value.item(), "dw", w.grad.item(), "db", b.grad.item(), "| recorded:", value.grad_fn.name())

loss().backward()
print("second call without zeroing: dw", w.grad.item())
w.grad = None
loss().backward()
print("after zeroing: dw", w.grad.item())

with torch.no_grad():
    print("recorded inside no_grad?", loss().requires_grad)
print("detached passes no gradient:", (w * 3).detach().requires_grad)
```

```text
loss 1.0 dw 6.0 db 2.0 | recorded: PowBackward0
second call without zeroing: dw 12.0
after zeroing: dw 6.0
recorded inside no_grad? False
detached passes no gradient: False
```

الآن نعيد كتابة شبكة NumPy: التمرير الأمامي فقط، والباقي على Autograd. ونقارنه بالمعادلات التي اشتققناها بأيدينا:

```python
torch.manual_seed(0)
X, y = torch.randn(32, 64, dtype=torch.float64), torch.randint(0, 10, (32,))
W1 = (torch.randn(64, 16, dtype=torch.float64) * 0.17).requires_grad_()
W2 = (torch.randn(16, 10, dtype=torch.float64) * 0.25).requires_grad_()

H = (X @ W1).relu()
torch.nn.functional.cross_entropy(H @ W2, y).backward()

with torch.no_grad():
    G2 = (H @ W2).softmax(dim=1)
    G2[torch.arange(32), y] -= 1
    G2 /= 32
    G1 = (G2 @ W2.T) * (H > 0)
    print("W2 matches:", torch.allclose(W2.grad, H.T @ G2), " W1 matches:", torch.allclose(W1.grad, X.T @ G1))
```

```text
W2 matches: True  W1 matches: True
```

تطابق كامل. وأخيرًا تجميع التدرجات: أربع دفعات صغيرة تساوي دفعة كبيرة إذا قسمنا الخسارة على عددها.

```python
full = W1.grad.clone()
W1.grad = None
for part_x, part_y in zip(X.chunk(4), y.chunk(4)):
    small = torch.nn.functional.cross_entropy((part_x @ W1).relu() @ W2, part_y)
    (small / 4).backward()
print("4 small batches equal 1 large:", torch.allclose(W1.grad, full))
```

```text
4 small batches equal 1 large: True
```

## أخطاء شائعة

- **نسيان تصفير التدرجات.** أشهر خطأ في PyTorch، ولا يعطي أي رسالة.
- **جمع الخسارة للعرض هكذا: `total += loss`.** يبقى الخيط كله في الذاكرة حتى تمتلئ. استخدم `loss.item()`.
- **التقييم دون `no_grad`.** يعمل لكنه يستهلك ذاكرة بلا فائدة.
- **تعديل Tensor في مكانه وهو مطلوب للتمرير الخلفي.** يظهر `RuntimeError` يذكر `inplace operation`.

## تمارين

**1.** استدعيت `backward()` ثلاث مرات على الخسارة نفسها (بحسابها كل مرة) دون تصفير، والتدرج الصحيح 6. ما قيمة `.grad`؟

<details>
<summary>الحل</summary>

18. وكأنك ضاعفت معدل التعلم ثلاث مرات.

</details>

**2.** لماذا يظهر خطأ إذا استدعيت `backward()` على Tensor شكله (32,)؟

<details>
<summary>الحل</summary>

لأن التدرج معرّف لرقم واحد. خذ `.mean()` أو `.sum()` أولًا.

</details>

**3.** استخدم Autograd لتجد مشتقة $x^3 - 2x$ عند $x = 2$.

<details>
<summary>الحل</summary>

`x = torch.tensor(2.0, requires_grad=True); (x**3 - 2*x).backward(); x.grad` تعطي 10، وهي $3 \times 4 - 2$.

</details>

## الخلاصة

- يسجل Autograd العمليات ثم يطبق قاعدة السلسلة.
- تتراكم التدرجات، فصفّرها كل خطوة.
- استخدم `no_grad` للتقييم و`detach` للقطع.
- تجميع التدرجات يحاكي دفعة أكبر من ذاكرتك.

## المراجع

1. PyTorch، [Automatic Differentiation with torch.autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
2. PyTorch، [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
3. Paszke et al. (2019)، [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/02-autograd.md) · [السابق: الموترات](../07-pytorch/01-tensors.md) · [التالي: بناء النماذج بـ nn.Module](../07-pytorch/03-modules.md)
<!-- /nav -->
