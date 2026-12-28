<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/03-modules.md) · [السابق: الاشتقاق التلقائي](../07-pytorch/02-autograd.md) · [التالي: حلقة التدريب الكاملة](../07-pytorch/04-training-loop.md)
<!-- /nav -->

# بناء النماذج بـ nn.Module

## ماذا ستتعلم

- بناء نموذج بصنف يرث من `nn.Module`.
- ما الذي تسجله PyTorch تلقائيًا، وما الذي يضيع.
- تركيب قطع صغيرة في نماذج كبيرة.

## المشكلة

لدى شبكتك ستة Tensors تمررها إلى كل دالة. في نموذج من مئة طبقة ستصبح مئات، وعليك أن تجمعها للمحسّن، وتنقلها إلى البطاقة، وتحفظها، وتبدل بعضها بين وضع التدريب ووضع التقييم. إذا نسيت واحدًا فلن يتدرب ولن يخبرك أحد. نحتاج إلى حاوية تعرف كل ما في داخلها.

## مثال من الحياة

مكعبات تركيب. تركب عدة قطع فتصنع عجلة، وأربع عجلات مع هيكل تصنع سيارة، وعدة سيارات تصنع قطارًا. وكل مركّب يعامل كقطعة واحدة. إذا قلت للقطار «اطل كل قطعك بالأحمر» وصل الأمر إلى كل مكعب في داخله. `nn.Module` هو هذه الفكرة، والأوامر هي `.to(device)` و`.parameters()` و`.eval()`.

## الفكرة بالرسم

```mermaid
flowchart RL
    M["Classifier (nn.Module)"] --> B1["Block 1"]
    M --> B2["Block 2"]
    M --> H["head: Linear"]
    B1 --> L1["Linear"]
    B1 --> N1["LayerNorm"]
    B2 --> L2["Linear"]
    B2 --> N2["LayerNorm"]
```

## الشرح

**الشكل الثابت.** كل نموذج صنف فيه دالتان: `__init__` تنشئ القطع، و`forward` تقول كيف تمر البيانات فيها. ثم تستدعي النموذج مثل دالة: `model(x)`. لا تستدع `forward` مباشرة، لأن الاستدعاء العادي ينفذ أيضًا الأدوات المرتبطة بالنموذج (Hooks).

**ما يُسجل تلقائيًا:** كل `nn.Module` أو `nn.Parameter` تضعه في `self.شيء`. أما القائمة العادية `[...]` فلا يُنظر في داخلها! استخدم `nn.ModuleList`. هذا خطأ صامت خطير سنراه في الكود.

**المعاملات والمخازن:** `nn.Parameter` يتعلم. وأما `register_buffer` فلقيم يجب أن تُحفظ وتنتقل مع النموذج لكنها لا تتعلم، مثل متوسطات BatchNorm وقناع الانتباه.

**وضعان:** `model.train()` و`model.eval()` يغيران سلوك Dropout وBatchNorm فقط. ولا علاقة لهما بحساب التدرجات، فذلك عمل `no_grad`. تحتاج إلى الاثنين عند التقييم.

**الأوامر التي تصل إلى كل القطع.** لأن النموذج يعرف كل ما في داخله، يكفيك سطر واحد لكل عمل: `model.to(device)` ينقله كله، و`model.parameters()` تعطي المحسّن كل ما يتعلم، و`model.state_dict()` تجمع الأوزان والمخازن في قاموس تحفظه، و`print(model)` يعرض شجرة القطع. تعوّد أن تطبع النموذج وعدد معاملاته قبل أول تدريب: كثير من الأخطاء تظهر هناك.

**وللطبقات أسماء.** كل معامل له اسم يدل على مكانه، مثل `blocks.0.norm.weight`. يفيدك الاسم عندما تريد أن تجمد جزءًا أو تعطيه معدل تعلم مختلفًا.

**قسّم النموذج إلى كتل.** إذا كتبت الطبقات نفسها مرتين فاصنع منها كتلة لها اسم. يصبح الكود أقصر وأوضح، وتختبر الكتلة وحدها، وتغير التصميم كله في مكان واحد فقط. هكذا تُبنى نماذج Transformer: كتلة واحدة مكررة عشرات المرات.

**متى يكفي `nn.Sequential`؟** عندما تمر البيانات في خط مستقيم. إذا احتجت إلى فرع أو وصلة متبقية فاكتب صنفًا.

## جرّبها بالكود

```python
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, width, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.inner = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width), nn.Dropout(p))

    def forward(self, x):
        return x + self.inner(self.norm(x))            # وصلة متبقية

class Classifier(nn.Module):
    def __init__(self, inputs, width, classes, depth):
        super().__init__()
        self.enter = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, classes)
        self.register_buffer("scale", torch.tensor(1 / 16))

    def forward(self, x):
        x = self.enter(x * self.scale)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

torch.manual_seed(0)
model = Classifier(64, 32, 10, depth=2)
x = torch.randint(0, 17, (5, 64)).float()
print("output", tuple(model(x).shape), "parameters", sum(p.numel() for p in model.parameters()))
for name, child in model.named_children():
    print(f"  {name:7} {sum(p.numel() for p in child.parameters())}")
print("buffers", [name for name, _ in model.named_buffers()])
```

```text
output (5, 10) parameters 10922
  enter   2080
  blocks  8512
  head    330
buffers ['scale']
```

احسب عدد المعاملات بيدك وقارنه. ثم انظر إلى الخطأ الصامت وإلى أثر الوضعين:

```python
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(8, 8) for _ in range(3)]          # قائمة عادية
        self.head = nn.Linear(8, 2)

print("registered in the broken model:", [n for n, _ in Broken().named_parameters()])

model.train()
print("train mode, same answer twice:", torch.equal(model(x), model(x)))
model.eval()
print("eval mode, same answer twice:", torch.equal(model(x), model(x)))
print("eval still records gradients:", model(x).requires_grad)
```

```text
registered in the broken model: ['head.weight', 'head.bias']
train mode, same answer twice: False
eval mode, same answer twice: True
eval still records gradients: True
```

ثلاث طبقات اختفت من النموذج: لن يراها المحسّن، ولن تنتقل إلى البطاقة، ولن تُحفظ.

## أخطاء شائعة

- **نسيان `super().__init__()`.** يظهر خطأ عند إسناد أول طبقة.
- **وضع الطبقات في قائمة أو قاموس عادي.** استخدم `ModuleList` أو `ModuleDict`.
- **إنشاء طبقة داخل `forward`.** تُنشأ بأوزان جديدة عشوائية في كل استدعاء ولا تتعلم.
- **الظن أن `eval()` يوقف التدرجات.**

## تمارين

**1.** احسب باليد معاملات `Block` عندما يكون العرض 32.

<details>
<summary>الحل</summary>

LayerNorm: ‏64. والأولى $32 \times 64 + 64 = 2112$، والثانية $64 \times 32 + 32 = 2080$. المجموع 4,256، وللكتلتين 8,512 كما طُبع.

</details>

**2.** كيف تجمد طبقة `enter` كي لا تتدرب؟

<details>
<summary>الحل</summary>

`model.enter.requires_grad_(False)`. تفيد هذه الطريقة عند ضبط نموذج مدرب مسبقًا.

</details>

**3.** اكتب شبكة درس NumPy (64 ← 64 ← 10) في سطر واحد.

<details>
<summary>الحل</summary>

`nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))`، وفيها 4,810 معاملات.

</details>

## الخلاصة

- النموذج صنف: `__init__` للقطع و`forward` للمسار.
- تُسجل القطع الموضوعة في `self` فقط، لا في قائمة عادية.
- تتعلم المعاملات، وتُحفظ المخازن دون تعلم.
- `eval()` و`no_grad()` شيئان مختلفان، وتحتاج إليهما معًا.

## المراجع

1. PyTorch، [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
2. PyTorch، [torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
3. PyTorch، [Modules notes](https://docs.pytorch.org/docs/stable/notes/modules.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/03-modules.md) · [السابق: الاشتقاق التلقائي](../07-pytorch/02-autograd.md) · [التالي: حلقة التدريب الكاملة](../07-pytorch/04-training-loop.md)
<!-- /nav -->
