<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/07-saving-and-reproducibility.md) · [السابق: بطاقة الرسوميات والدقة المختلطة](../07-pytorch/06-gpu-and-mixed-precision.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# حفظ النماذج وإعادة النتائج

## ماذا ستتعلم

- حفظ نموذج بطريقة آمنة تستطيع أن تفتحها بعد سنة.
- استئناف تدريب انقطع وكأن شيئًا لم يحدث.
- ما الذي تستطيع أن تعيده بالضبط، وما الذي لا تستطيع.

## المشكلة

انقطعت الكهرباء في الساعة التاسعة من تدريب مدته عشر ساعات. حفظت الأوزان كل ساعة، فأكملت منها، لكن الخسارة قفزت فجأة. نسيت حالة Adam، وموضع الجدول، ومولد الأرقام العشوائية. وبعد شهر أردت أن تعيد أفضل نتيجة لك فلم تعرف أي إعدادات أنتجتها. الحفظ الصحيح أكثر من ملف أوزان.

## مثال من الحياة

توقفت عن قراءة رواية. إذا وضعت علامة عند الصفحة فقط فقد تنسى من هو القاتل المشتبه به. القارئ المنظم يكتب مع العلامة: من الشخصيات، وماذا حدث، وماذا توقعت. نقطة الحفظ (Checkpoint) الكاملة هي العلامة والملاحظات معًا: تكمل منها وكأنك لم تتوقف.

## الفكرة بالرسم

```mermaid
flowchart TD
    C["نقطة حفظ كاملة"] --> M["أوزان النموذج ومخازنه"]
    C --> O["حالة المحسّن"]
    C --> S["موضع الجدول ورقم الخطوة"]
    C --> R["مولد العشوائية"]
    C --> G["الإعدادات وبصمة البيانات ورقم commit"]
```

## الشرح

**احفظ `state_dict` لا الكائن كله.** `torch.save(model)` يخزن مسار الصنف في كودك، فإذا غيرت اسم الملف تعذر الفتح. أما `model.state_dict()` فقاموس أسماء وأرقام، يفتح في أي كود يبني الشكل نفسه.

**الأمان.** تعتمد `torch.save` على صيغة pickle، وهي تستطيع أن تنفذ كودًا عند الفتح. ملف أوزان من غريب قد يكون برنامجًا خبيثًا. الحماية: افتح دائمًا بـ`weights_only=True`، وهو الافتراضي في الإصدارات الحديثة، ولا توقفه لملف لا تثق بمصدره. وللنشر استخدم صيغة **safetensors** التي لا تحتوي إلا أرقامًا.

**اكتب الملف بأمان.** إذا انقطعت الكهرباء في أثناء الكتابة ضاع الملف القديم والجديد معًا. اكتب إلى اسم مؤقت أولًا ثم أعد تسميته، فإعادة التسمية تحدث دفعة واحدة. واحتفظ بآخر نقطتين أو ثلاث وبأفضل واحدة.

**إعادة النتائج.** ثلاثة مستويات:

1. **على الجهاز نفسه والإصدار نفسه:** ثبت البذور، فتحصل غالبًا على الأرقام نفسها على المعالج. وعلى البطاقة قد تحتاج أيضًا إلى `torch.use_deterministic_algorithms(True)`، وثمنها بعض البطء.
2. **على جهاز آخر أو إصدار آخر:** لا تعدك PyTorch بأرقام متطابقة، حتى مع البذرة نفسها.
3. **علميًا:** النتيجة الجيدة تتكرر **بمعناها** مع بذور مختلفة. هذا أهم من تطابق الخانات. شغّل ثلاث بذور على الأقل واكتب المتوسط والتشتت.

**دوّن مع كل تجربة:** الإعدادات، والبذرة، وبصمة البيانات، ورقم commit، وإصدارات المكتبات، ونوع الجهاز. ملف JSON صغير يكفي.

## جرّبها بالكود

ندرب 20 خطوة متصلة، ثم نقارن: 10 خطوات، فحفظ، ففتح في نموذج جديد، ثم 10 أخرى.

```python
import os
from pathlib import Path
import torch
from torch import nn

def new():
    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    return model, optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

def train(model, optimizer, scheduler, steps):
    for _ in range(steps):
        x = torch.randn(16, 8)
        loss = ((model(x) - x.sum(dim=1, keepdim=True)) ** 2).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
    return loss.item()

def save(path, model, optimizer, scheduler):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "random": torch.get_rng_state()}, temporary)
    os.replace(temporary, path)

def load(path, model, optimizer, scheduler, everything=True):
    c = torch.load(path, weights_only=True)
    model.load_state_dict(c["model"])
    if everything:
        optimizer.load_state_dict(c["optimizer"]); scheduler.load_state_dict(c["scheduler"]); torch.set_rng_state(c["random"])

torch.manual_seed(0); parts = new(); straight = train(*parts, 20)

path = Path("checkpoint.pt")
torch.manual_seed(0); parts = new(); train(*parts, 10); save(path, *parts)

torch.manual_seed(99); parts = new(); load(path, *parts); resumed = train(*parts, 10)
torch.manual_seed(99); parts = new(); load(path, *parts, everything=False); careless = train(*parts, 10)
print(f"straight={straight:.4f} resumed={resumed:.4f} identical: {straight == resumed}")
print(f"weights only={careless:.4f} identical: {straight == careless}")
```

```text
straight=9.6492 resumed=9.6492 identical: True
weights only=5.5844 identical: False
```

الاستئناف الكامل طابق التدريب المتصل حتى آخر خانة، والاستئناف بالأوزان وحدها سار في طريق مختلف. خسارته هنا أقل مصادفة، لأن معدل التعلم عاد إلى بدايته العالية. المهم أنها لم تعد التجربة نفسها. والآن الحماية من ملف خبيث:

```python
class Trap:
    def __reduce__(self):
        return print, ("!! code from the file is running !!",)

torch.save({"weights": Trap()}, "stranger.pt")
try:
    torch.load("stranger.pt", weights_only=True)
except Exception as error:
    print("refused:", type(error).__name__)

def score(seed):
    torch.manual_seed(seed)
    return train(*new(), 200)
runs = torch.tensor([score(seed) for seed in range(5)])
print(f"5 seeds: {runs.mean():.2f} ± {runs.std():.2f}")
```

```text
refused: UnpicklingError
5 seeds: 0.11 ± 0.04
```

رفضت PyTorch الملف قبل أن تنفذ الكود الذي فيه. مثالنا يطبع جملة فقط، وملف المهاجم قد يفعل أي شيء يستطيعه حسابك على الجهاز.

## أخطاء شائعة

- **حفظ الأوزان وحدها ثم توقع استئناف سلس.**
- **فتح ملف من الإنترنت مع `weights_only=False`.**
- **حفظ على الملف نفسه مباشرة** في أثناء التدريب.
- **الاكتفاء ببذرة واحدة** والقول إن النتيجة «قابلة للإعادة».

## تمارين

**1.** ماذا تحتاج من نقطة الحفظ إذا أردت استخدام النموذج فقط دون تدريبه؟

<details>
<summary>الحل</summary>

أوزان النموذج ومخازنه، والإعدادات التي بنت شكله. وللنصوص تحتاج إلى Tokenizer أيضًا. لا حاجة إلى حالة المحسّن.

</details>

**2.** نموذج فيه 100 مليون معامل. ما حجم ملف الأوزان بـ`float32`؟ وحجم نقطة كاملة مع Adam؟

<details>
<summary>الحل</summary>

400 ميجابايت، ونحو 1.2 جيجابايت لأن Adam يحفظ رقمين لكل معامل.

</details>

**3.** حققت بذرة 7 دقة 92%، والبذور الأربع الأخرى 88% و89% و87% و89%. ماذا تكتب؟

<details>
<summary>الحل</summary>

المتوسط 89.0% والانحراف 1.9% على خمس بذور. نشر 92% وحدها اختيار للحظ.

</details>

## الخلاصة

- احفظ النموذج والمحسّن والجدول والعشوائية معًا.
- اكتب إلى ملف مؤقت ثم أعد تسميته.
- لا تفتح ملفات غريبة إلا بـ`weights_only=True`.
- تطابق المعنى عبر البذور أهم من تطابق الخانات.

## المراجع

1. PyTorch، [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
2. PyTorch، [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
3. Hugging Face، [Safetensors](https://huggingface.co/docs/safetensors/index)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/07-saving-and-reproducibility.md) · [السابق: بطاقة الرسوميات والدقة المختلطة](../07-pytorch/06-gpu-and-mixed-precision.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
