<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/05-distributed-training.md) · [السابق: السحابة والتكلفة](../20-infrastructure/04-cloud-and-cost.md) · [التالي: الطاقة والمراقبة](../20-infrastructure/06-energy-and-monitoring.md)
<!-- /nav -->

# التدريب الموزع

## ماذا ستتعلم

- توازي البيانات (DDP): كل بطاقة نسخة كاملة، وتُجمع التدرجات.
- تقسيم الحالة (ZeRO وFSDP)، وتوازي الموترات والمراحل.
- تجميع التدرجات: دفعة كبيرة بذاكرة صغيرة.

## المشكلة

نموذج 7 مليارات يحتاج إلى 112 جيجابايت للتدريب قبل التفعيلات، ولا توجد بطاقة واحدة بهذا الحجم. وحتى لو اتسع، فشهر من الحساب على بطاقة واحدة طويل جدًا. الحل توزيع العمل على عدة بطاقات. لكن البطاقات تحتاج إلى التواصل، والتواصل بطيء مقارنة بالحساب. كل طريقة توزيع موازنة بين ما توفره من ذاكرة وما تكلفه من اتصال.

## مثال من الحياة

تصحيح ألف ورقة امتحان. الطريقة الأولى: كل مصحح يأخذ ربع الأوراق ومعه نموذج الإجابة كاملًا، وفي النهاية يجمعون الدرجات: هذا توازي البيانات. الثانية: نموذج الإجابة ضخم، فيأخذ كل مصحح ربعه ويحتفظ بالباقي عند زملائه يستعيره عند الحاجة: هذا FSDP. الثالثة: كل مصحح يصحح سؤالًا واحدًا ويمرر الورقة لزميله: هذا توازي المراحل.

## الفكرة بالرسم

```mermaid
flowchart TB
    B["الدفعة مقسمة على 4 بطاقات"] --> G1["GPU 0"] & G2["GPU 1"] & G3["GPU 2"] & G4["GPU 3"]
    G1 & G2 & G3 & G4 --> R["all-reduce: متوسط التدرجات"]
    R --> U["كل بطاقة تحدّث نسختها بالتدرج نفسه"]
```

## الشرح

**توازي البيانات.** كل بطاقة تحمل النموذج كاملًا وتأخذ جزءًا من الدفعة. بعد المرور الخلفي، تتبادل البطاقات التدرجات وتأخذ متوسطها (all-reduce)، فتحدّث كل منها نسختها بالتدرج نفسه وتبقى النسخ متطابقة. الناتج رياضيًا مثل التدريب بالدفعة الكاملة على بطاقة واحدة. هذا ما يفعله `DistributedDataParallel` في PyTorch، ويشغّل الاتصال بالتوازي مع الحساب.

**ZeRO وFSDP.** في توازي البيانات كل بطاقة تكرر الجزء الثابت كاملًا: 16 بايتًا لكل معامل. ZeRO يقسمه: كل بطاقة تحفظ جزءًا من حالة المحسّن، ثم من التدرجات، ثم من الأوزان نفسها، وتستعير الباقي عند الحاجة. مع 8 بطاقات تصغر الذاكرة نحو 8 مرات، مقابل اتصال أكثر. `FullyShardedDataParallel` في PyTorch تطبيق لهذه الفكرة.

**توازي الموترات والمراحل.** توازي الموترات يقسم كل مصفوفة على عدة بطاقات، فكل بطاقة تضرب جزءًا، ويحتاج إلى اتصال سريع جدًا داخل الجهاز الواحد. توازي المراحل يضع طبقات مختلفة على بطاقات مختلفة، ويمرر دفعات صغيرة متتابعة كخط إنتاج كي لا تنتظر البطاقات. النماذج الضخمة تجمع الثلاثة معًا.

**تجميع التدرجات.** بلا بطاقات إضافية: نقسم الدفعة الكبيرة إلى أجزاء صغيرة، ونجمع تدرجاتها، ونحدّث مرة واحدة. الناتج مثل الدفعة الكبيرة، والذاكرة ذاكرة الجزء الصغير، والثمن الوقت: الأجزاء تُحسب واحدًا بعد الآخر. إنه توازي بيانات على بطاقة واحدة عبر الزمن بدل المكان.

## احسبها بيدك

all-reduce بطريقة الحلقة على $p$ بطاقات: كل بطاقة ترسل وتستقبل نحو $2(p-1)/p$ من حجم التدرجات. نموذج 7 مليارات بتدرجات bfloat16 حجمها 14 جيجابايت، على 8 بطاقات: كل بطاقة ترسل $2 \times 7/8 \times 14 = 24.5$ جيجابايت في كل خطوة. برابط سرعته 400 جيجابايت في الثانية تستغرق نحو 0.06 ثانية، وبشبكة عادية سرعتها 1.25 جيجابايت في الثانية (10 جيجابت) نحو 20 ثانية. لهذا تحتاج البطاقات إلى روابط سريعة.

## جرّبها بالكود

```python
import copy
import torch
from labs.llm.model import GPT, Config

torch.manual_seed(0)
model = GPT(Config(vocab=100, context=16, width=32, layers=2, heads=4))
tokens = torch.randint(0, 100, (8, 17))
x, y = tokens[:, :-1], tokens[:, 1:]

def gradients(m):
    return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])

full = copy.deepcopy(model)
full(x, y)[1].backward()
reference = gradients(full)

# توازي بيانات محاكى: 4 «بطاقات» كل منها جزء من الدفعة، ثم متوسط التدرجات
workers = [copy.deepcopy(model) for _ in range(4)]
for worker, part_x, part_y in zip(workers, x.chunk(4), y.chunk(4)):
    worker(part_x, part_y)[1].backward()
averaged = torch.stack([gradients(w) for w in workers]).mean(0)
print("data parallel equals full batch:", torch.allclose(averaged, reference, atol=1e-6))

# تجميع التدرجات: الأجزاء نفسها على نسخة واحدة، كل خسارة مقسومة على 4
single = copy.deepcopy(model)
for part_x, part_y in zip(x.chunk(4), y.chunk(4)):
    (single(part_x, part_y)[1] / 4).backward()
print("accumulation equals full batch:", torch.allclose(gradients(single), reference, atol=1e-6))

size_gb, cards = 14, 8
print(f"ring all-reduce traffic per card per step: {2 * (cards - 1) / cards * size_gb:.1f} GB")
```

```text
data parallel equals full batch: True
accumulation equals full batch: True
ring all-reduce traffic per card per step: 24.5 GB
```

الطرق الثلاث تعطي التدرج نفسه حتى فروق التقريب. لاحظ قسمة الخسارة على عدد الأجزاء في التجميع: بدونها يصبح التدرج أربعة أضعاف. والآن الذاكرة الفعلية على البطاقة: دفعة 128 مباشرة، ودفعة 128 بتجميع أربعة أجزاء من 32.

> تحتاج هذه الكتلة إلى ملفات على جهازك. أنشئها أولًا بأوامر درس [درّب نموذج 1M](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card -->
```python
import numpy as np, torch
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)

def peak(batch, parts):
    torch.manual_seed(0)
    model = GPT(SIZES["10m"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        for _ in range(parts):
            chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, batch // parts)]).astype(np.int64)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(chunk[:, :-1], chunk[:, 1:])
            (loss / parts).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return torch.cuda.max_memory_allocated() / 2 ** 20

print(f"batch 128 at once:          {peak(128, 1):5.0f} MiB")
print(f"batch 128 as 4 parts of 32: {peak(128, 4):5.0f} MiB")
```

```text
batch 128 at once:           5965 MiB
batch 128 as 4 parts of 32:  1647 MiB
```

الدفعة نفسها بنحو ربع الذاكرة. هذا ما يسمح بتدريب دفعات كبيرة على بطاقة صغيرة، وهو أول ما تجربه قبل التفكير في عدة بطاقات.

## أخطاء شائعة

- **نسيان قسمة الخسارة في التجميع.** معدل التعلم يتضاعف فعليًا.
- **بذرة واحدة لكل البطاقات في تقسيم البيانات.** كل بطاقة ترى البيانات نفسها.
- **حفظ النموذج من كل البطاقات.** احفظ من بطاقة واحدة فقط.
- **توازي الموترات عبر شبكة بطيئة.** الاتصال يأكل كل الكسب.
- **التوزيع قبل استنفاد الحلول البسيطة.** التجميع والدقة المختلطة وحفظ نقاط التفعيل أولًا.

## تمارين

**1.** دفعة مطلوبة 512 والبطاقة تتسع لـ64. كم جزءًا تجمع؟

<details>
<summary>الحل</summary>

$512 / 64 = 8$ أجزاء، وتقسم كل خسارة على 8.

</details>

**2.** كم ذاكرة للجزء الثابت لكل بطاقة لنموذج 7 مليارات مع ZeRO الكامل على 16 بطاقة؟

<details>
<summary>الحل</summary>

$112 / 16 = 7$ جيجابايت لكل بطاقة، بدل 112.

</details>

**3.** لماذا يطابق توازي البيانات تدريب الدفعة الكاملة؟

<details>
<summary>الحل</summary>

لأن تدرج متوسط الخسارة على الدفعة يساوي متوسط تدرجات أجزائها المتساوية، والتحديث واحد على كل النسخ.

</details>

## الخلاصة

- توازي البيانات: نسخة كاملة لكل بطاقة ومتوسط التدرجات.
- ZeRO وFSDP يقسمان الحالة لتوفير الذاكرة مقابل اتصال.
- توازي الموترات والمراحل للنماذج التي لا تتسع.
- تجميع التدرجات: الدفعة نفسها بربع الذاكرة في قياسنا.

## المراجع

1. Li et al. (2020)، [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)
2. Rajbhandari et al. (2019)، [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
3. Shoeybi et al. (2019)، [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
4. Huang et al. (2018)، [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/05-distributed-training.md) · [السابق: السحابة والتكلفة](../20-infrastructure/04-cloud-and-cost.md) · [التالي: الطاقة والمراقبة](../20-infrastructure/06-energy-and-monitoring.md)
<!-- /nav -->
