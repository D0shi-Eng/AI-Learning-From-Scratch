<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/07-distillation.md) · [السابق: DPO: الضبط بالتفضيلات](../17-fine-tuning/06-dpo.md) · [التالي: النسيان والتعلم المستمر](../17-fine-tuning/08-continual-learning.md)
<!-- /nav -->

# التقطير

## ماذا ستتعلم

- التقطير: تدريب نموذج صغير على توزيعات نموذج كبير، لا على الإجابات الصحيحة وحدها.
- دور درجة الحرارة في كشف ما يعرفه المعلم.
- تجربة حقيقية: طالب بمليون معامل يتعلم من معلم بعشرة ملايين.

## المشكلة

النموذج الكبير أدق لكنه أبطأ وأغلى. والنموذج الصغير رخيص لكنه أضعف. عندما ندرب الصغير على النص، يرى لكل موضع رمزًا صحيحًا واحدًا فقط. أما النموذج الكبير فيعطي لكل موضع توزيعًا كاملًا: هذا الرمز محتمل جدًا، وذاك محتمل قليلًا، والثالث مستبعد. هذه معلومات إضافية مجانية. التقطير يستعملها.

## مثال من الحياة

طالب يتعلم من كتاب الحلول يرى الجواب النهائي فقط. وطالب آخر يجلس مع معلم يقول: «الجواب ب، لكن ج كان قريبًا لهذا السبب، و أ خطأ واضح». الثاني يتعلم أكثر من المسألة نفسها، لأنه يعرف أي الأخطاء قريبة من الصواب.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["نص"] --> T["المعلم 10M مجمد"]
    X --> S["الطالب 1M"]
    T -->|"توزيع ÷ T"| K["KL"]
    S -->|"توزيع ÷ T"| K
    Y["الرمز الصحيح"] --> H["خسارة عادية"]
    S --> H
    K --> L["الخسارة = مزيج الاثنين"]
    H --> L
```

## الشرح

**الأهداف اللينة.** نمرر النص نفسه في المعلم والطالب. ثم نطلب من الطالب أن يقترب توزيعه من توزيع المعلم، ونقيس المسافة بينهما بـKL، وهي صفر عندما يتطابق التوزيعان. هذه تسمى الأهداف اللينة، مقابل الهدف الصلب وهو الرمز الصحيح وحده.

**درجة الحرارة.** نقسم الـlogits على $T$ قبل softmax في الاثنين. عند $T = 1$ يعطي المعلم أغلب الاحتمال لرمز أو رمزين، فتبدو بقية الرموز أصفارًا. وعند $T = 2$ يصبح التوزيع أنعم، فتظهر الفروق بين الرموز المستبعدة، وهي ما يسميه هنتون «المعرفة المظلمة». ونضرب الخسارة في $T^2$ لأن القسمة على $T$ تصغر التدرجات بهذا المقدار.

**المزج.** الخسارة النهائية $(1 - m) \cdot$ الخسارة العادية $+ m \cdot$ خسارة التقطير. جربنا $m = 0$ (تدريب عادي)، و$m = 0.5$، و$m = 1$ (تقطير وحده).

**النتيجة.** المزج بالنصف أعطى أفضل خسارة تحقق في البذرتين، بفارق نحو 0.1 عن التدريب العادي، وهو أكبر من الفرق بين البذور. والتقطير وحده لم يتفوق على التدريب العادي. تفسير معقول: معلمنا نفسه ضعيف، فخسارته 3.3، فتوزيعه فيه أخطاء ينقلها، والرمز الصحيح يصححها. وفي النماذج الكبيرة يكون المعلم أقوى بكثير، فيفيد التقطير أكثر، وهكذا صُنعت نماذج مثل DistilBERT.

**الثمن.** كل خطوة تقطير تمرر الدفعة في المعلم أيضًا. في تجربتنا صار التدريب أبطأ مرتين إلى ثلاث، لأن المعلم أكبر من الطالب عشر مرات. والأزمنة متذبذبة لأن نموذجًا آخر كان يشارك البطاقة. يمكن حساب توزيعات المعلم مرة واحدة وحفظها، لكن حجمها ضخم: 8192 رقمًا لكل رمز.

## احسبها بيدك

المعلم يعطي ثلاثة رموز الـlogits $[4, 2, 0]$. عند $T = 1$: $e^4 = 54.6$، و$e^2 = 7.4$، و$e^0 = 1$، والمجموع 63، فالاحتمالات $[0.87, 0.12, 0.02]$. عند $T = 2$ تصبح الـlogits $[2, 1, 0]$، والاحتمالات $[0.67, 0.24, 0.09]$. الرمز الثالث صار مرئيًا: احتماله أربعة أضعاف ونصف، والطالب يتعلم الآن أنه أقل استبعادًا من رموز أخرى صفرية.

## جرّبها بالكود

```python
import torch
from torch.nn import functional as F
from labs.llm.finetune import distillation_loss

teacher = torch.tensor([[4.0, 2.0, 0.0]])
for t in (1, 2, 4):
    print(f"T={t}:", [round(p, 2) for p in F.softmax(teacher / t, -1)[0].tolist()])

students = {"copies the teacher": torch.tensor([[4.0, 2.0, 0.0]]),
            "right top, wrong order below": torch.tensor([[4.0, 0.0, 2.0]]),
            "confident in the wrong token": torch.tensor([[0.0, 4.0, 2.0]])}
for name, student in students.items():
    hard = F.cross_entropy(student, torch.tensor([0]))
    print(f"{name:30} hard loss={hard.item():.2f} distillation loss={distillation_loss(student, teacher).item():.2f}")
```

```text
T=1: [0.87, 0.12, 0.02]
T=2: [0.67, 0.24, 0.09]
T=4: [0.51, 0.31, 0.19]
copies the teacher             hard loss=0.14 distillation loss=0.00
right top, wrong order below   hard loss=0.14 distillation loss=0.62
confident in the wrong token   hard loss=4.14 distillation loss=3.98
```

لاحظ الطالب الثاني: الخسارة العادية تكاد لا تفرق بينه وبين الأول، لأن الرمز الصحيح في القمة عند الاثنين. أما خسارة التقطير فتعاقبه لأنه رتب الرمزين الآخرين بعكس المعلم. والآن التجربة الحقيقية: طالب بحجم 1M يتدرب 1500 خطوة ثلاث مرات، ببذرتين لكل مرة.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, numpy as np, torch
from pathlib import Path
from torch.nn import functional as F
from labs.llm.finetune import distillation_loss
from labs.llm.model import GPT, SIZES
from labs.llm.report import load
from labs.llm.train import Plan, evaluate, rate

data = Path("datasets/tokens")
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
teacher, _ = load("runs/10m/best.pt", "cuda")
plan = Plan(steps=1500, top=3e-3, warmup=100)
for mix in (0.0, 0.5, 1.0):
    for seed in (0, 1):
        torch.manual_seed(seed)
        student = GPT(SIZES["1m"]).cuda()
        optimizer = torch.optim.AdamW(student.parameters(), lr=plan.top, betas=(0.9, 0.95), weight_decay=0.1)
        rng, start = np.random.default_rng(seed), time.perf_counter()
        for step in range(plan.steps):
            for group in optimizer.param_groups:
                group["lr"] = rate(step, plan)
            chunk = torch.from_numpy(np.stack([text[s:s + 129] for s in rng.integers(0, len(text) - 129, 64)]).astype(np.int64)).cuda()
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(x).float().flatten(0, 1)
                loss = F.cross_entropy(logits, y.flatten())
                if mix:
                    with torch.no_grad():
                        soft = teacher(x).float().flatten(0, 1)
                    loss = (1 - mix) * loss + mix * distillation_loss(logits, soft)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); optimizer.step()
        print(f"mix={mix} seed={seed} validation loss={evaluate(student, valid, 128, 'cuda'):.3f} seconds={time.perf_counter() - start:.0f}")
```

```text
mix=0.0 seed=0 validation loss=4.799 seconds=49
mix=0.0 seed=1 validation loss=4.805 seconds=49
mix=0.5 seed=0 validation loss=4.695 seconds=133
mix=0.5 seed=1 validation loss=4.706 seconds=89
mix=1.0 seed=0 validation loss=4.832 seconds=64
mix=1.0 seed=1 validation loss=4.872 seconds=64
```

## أخطاء شائعة

- **نسيان الضرب في $T^2$.** تصبح خسارة التقطير صغيرة جدًا مقارنة بالخسارة العادية.
- **معلم غير مجمد.** يتغير المعلم أثناء التدريب ويضيع الحساب. ضعه في `no_grad`.
- **معلم ومفردات مختلفة.** التوزيعان لا يمكن مقارنتهما إلا على المفردات نفسها.
- **الحكم على التقطير بمعلم ضعيف.** قد لا يفيد هنا ويفيد مع معلم أقوى.
- **تجاهل التكلفة.** التقطير يبطئ كل خطوة بقدر حجم المعلم.

## تمارين

**1.** احسب احتمالات المعلم $[4, 2, 0]$ عند $T = 4$.

<details>
<summary>الحل</summary>

الـlogits $[1, 0.5, 0]$، والأسس $[2.72, 1.65, 1]$، والمجموع 5.37، فالاحتمالات $[0.51, 0.31, 0.19]$.

</details>

**2.** لماذا لا نرفع $T$ إلى 100؟

<details>
<summary>الحل</summary>

يصبح التوزيع شبه متساوٍ، فيضيع الفرق بين الرمز الصحيح والخاطئ، ولا يبقى ما يتعلمه الطالب.

</details>

**3.** المعلم أكبر من الطالب عشر مرات. لماذا صار التدريب أبطأ مرات قليلة لا إحدى عشرة؟

<details>
<summary>الحل</summary>

المعلم يمر أماميًا فقط دون تدرجات، والمرور الأمامي نحو ثلث تكلفة خطوة التدريب. $10 / 3 \approx 3.3$ زائد خطوة الطالب نفسها، ثم تكاليف ثابتة كمصفوفة المفردات.

</details>

## الخلاصة

- التقطير يدرب الطالب على توزيع المعلم كاملًا.
- درجة الحرارة تنعم التوزيع فتظهر المعرفة المظلمة، ونضرب في $T^2$.
- في تجربتنا أعطى مزج النصف أفضل نتيجة، والتقطير وحده لم يتفوق مع معلم ضعيف.
- الثمن مرور المعلم في كل خطوة.

## المراجع

1. Hinton et al. (2015)، [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
2. Sanh et al. (2019)، [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108)
3. Gu et al. (2023)، [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/07-distillation.md) · [السابق: DPO: الضبط بالتفضيلات](../17-fine-tuning/06-dpo.md) · [التالي: النسيان والتعلم المستمر](../17-fine-tuning/08-continual-learning.md)
<!-- /nav -->
