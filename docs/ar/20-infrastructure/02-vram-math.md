<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/02-vram-math.md) · [السابق: CPU وGPU وTPU](../20-infrastructure/01-cpu-gpu-tpu.md) · [التالي: تجهيز CUDA](../20-infrastructure/03-cuda-setup.md)
<!-- /nav -->

# حساب ذاكرة البطاقة

## ماذا ستتعلم

- حساب ذاكرة التدريب: الأوزان والتدرجات وحالة المحسّن والتفعيلات.
- لماذا تأخذ التفعيلات أغلب الذاكرة، وكيف يخفضها حفظ نقاط التفعيل (checkpointing).
- تقدير ذاكرة التدريب والضبط والتشغيل لنموذج بسبعة مليارات معامل.

## المشكلة

أشهر خطأ في التعلم العميق: «CUDA out of memory». يظهر بعد دقائق من التحميل، ويضيع وقتًا في تجارب عشوائية: صغّر الدفعة، ثم صغّرها مرة أخرى. الحساب المسبق للذاكرة يخبرك قبل التشغيل هل يتسع النموذج، وما الذي يأخذ المساحة، وأي تقنية توفرها.

## مثال من الحياة

رحلة بالسيارة. الحقائب الثابتة معروفة الحجم: الأوزان والتدرجات وحالة المحسّن. لكن هناك أيضًا مشتريات الطريق، وكميتها تزيد مع عدد الركاب وطول الرحلة: هذه التفعيلات، وتزيد مع حجم الدفعة وطول النص. إذا امتلأت السيارة، تستطيع أن تترك بعض المشتريات وتعيد شراءها عند الحاجة: هذا حفظ نقاط التفعيل.

## الفكرة بالرسم

```mermaid
flowchart RL
    W["الأوزان: 4 بايت لكل معامل"]
    G["التدرجات: 4"]
    A["Adam: زخم وتباين 8"]
    X["التفعيلات: × الدفعة × الطول × الطبقات"]
    W & G & A --> F["ثابت: 16 بايت لكل معامل"]
    X --> V["متغير: يكبر مع الدفعة"]
```

## الشرح

**الجزء الثابت.** في التدريب بالدقة المختلطة مع AdamW: الأوزان بـfloat32 أربعة بايتات، والتدرجات أربعة، وحالة Adam، أي الزخم والتباين، ثمانية. المجموع 16 بايتًا لكل معامل، قبل أي تفعيلات. نموذج بسبعة مليارات معامل يحتاج إذن إلى 112 جيجابايت للجزء الثابت وحده.

**التفعيلات.** في المرور الأمامي يحفظ PyTorch مخرجات كل طبقة، لأن المرور الخلفي يحتاجها لحساب التدرجات. حجمها يتناسب مع الدفعة × الطول × العرض × عدد الطبقات، ويضاف إليها الـlogits: الدفعة × الطول × المفردات. في نموذجنا المفردات 8192 والعرض 320 فقط، فالـlogits وحدها أكبر من تفعيلات طبقة كاملة بخمس وعشرين مرة.

**حفظ نقاط التفعيل.** لا نحفظ تفعيلات داخل الكتل، بل مدخل كل كتلة فقط. في المرور الخلفي نعيد حساب الكتلة من مدخلها. الثمن نحو ثلث حساب إضافي، والتوفير يكبر مع عدد الطبقات. لكنه لا يمس الـlogits، فإذا كانت هي الأكبر، كما في نموذجنا، يبقى التوفير محدودًا.

**الضبط والتشغيل.** الضبط الكامل يحتاج إلى الذاكرة نفسها كالتدريب. LoRA لا تحتاج إلى تدرجات ولا حالة محسّن إلا لمعاملاتها القليلة، فالأوزان بـbfloat16 تكفي: بايتان لكل معامل. وQLoRA نصف بايت تقريبًا. والتشغيل يحتاج إلى الأوزان وذاكرة الـKV cache من الوحدة السابقة.

## احسبها بيدك

نموذجنا 10.1 مليون معامل: الجزء الثابت $10.1 \times 10^6 \times 16 = 162$ مليون بايت. الـlogits لدفعة 32 وطول 256: $32 \times 256 \times 8192 = 67$ مليون رقم. بـbfloat16 داخل autocast ثم نسخة float32 للخسارة وتدرجاتها: نحو $67 \times 10^6 \times (2 + 4 + 4) = 671$ مليون بايت. هذا وحده أكبر من أربعة أضعاف الجزء الثابت.

## جرّبها بالكود

```python
def training_memory_gb(params, bytes_per_param=16):
    return params * bytes_per_param / 1e9

def run_memory_gb(params, bits, layers, kv_heads, head_width, context, batch=1):
    weights = params * bits / 8
    cache = 2 * layers * kv_heads * head_width * 2 * context * batch
    return weights / 1e9, cache / 1e9

seven_b = 7e9
print(f"full training or tuning, AdamW mixed precision: {training_memory_gb(seven_b):.0f} GB + activations")
print(f"LoRA, frozen bf16 base: {training_memory_gb(seven_b, 2):.0f} GB + small adapters + activations")
print(f"QLoRA, NF4 base: {training_memory_gb(seven_b, 4.5 / 8):.1f} GB + small adapters + activations")
for bits in (16, 8, 4.5):
    w, kv = run_memory_gb(seven_b, bits, layers=32, kv_heads=8, head_width=128, context=8192)
    print(f"running at {bits:>4} bits: weights {w:.1f} GB + KV cache {kv:.1f} GB at 8k context")

ours = 10_101_760
logits = 32 * 256 * 8192
print(f"our model: fixed part {ours * 16 / 1e6:.0f} MB, logits at batch 32 about {logits * 10 / 1e6:.0f} MB")
```

```text
full training or tuning, AdamW mixed precision: 112 GB + activations
LoRA, frozen bf16 base: 14 GB + small adapters + activations
QLoRA, NF4 base: 3.9 GB + small adapters + activations
running at   16 bits: weights 14.0 GB + KV cache 1.1 GB at 8k context
running at    8 bits: weights 7.0 GB + KV cache 1.1 GB at 8k context
running at  4.5 bits: weights 3.9 GB + KV cache 1.1 GB at 8k context
our model: fixed part 162 MB, logits at batch 32 about 671 MB
```

التشغيل بأربعة بتات يجعل نموذج سبعة مليارات يتسع في بطاقة بثمانية جيجابايتات، أما تدريبه الكامل فيحتاج إلى عدة بطاقات كبيرة. والآن نقيس ذروة الذاكرة الحقيقية لنموذجنا بثلاثة أحجام دفعة، مع حفظ نقاط التفعيل وبدونه:

> تحتاج هذه الكتلة إلى ملفات على جهازك. أنشئها أولًا بأوامر درس [درّب نموذج 1M](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card -->
```python
import numpy as np, torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)

def peak_memory(batch, use_checkpoint):
    torch.manual_seed(0)
    model = GPT(SIZES["10m"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, batch)]).astype(np.int64)).cuda()
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.tokens(x) + model.positions(torch.arange(256, device="cuda"))
            for block in model.blocks:
                h = checkpoint(block, h, use_reentrant=False) if use_checkpoint else block(h)
            loss = F.cross_entropy(model.head(model.norm(h)).flatten(0, 1).float(), y.flatten())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return torch.cuda.max_memory_allocated() / 2 ** 20

for batch in (8, 32, 128):
    print(f"batch {batch:3}: peak {peak_memory(batch, False):5.0f} MiB, with checkpointing {peak_memory(batch, True):5.0f} MiB")
```

```text
batch   8: peak   485 MiB, with checkpointing   355 MiB
batch  32: peak  1481 MiB, with checkpointing   985 MiB
batch 128: peak  5455 MiB, with checkpointing  3513 MiB
```

الذاكرة تكبر مع الدفعة تقريبًا خطيًا، والجزء الثابت صغير بجانبها. حفظ نقاط التفعيل وفر نحو الثلث فقط، لأن الـlogits، التي لا يمسها، هي الجزء الأكبر عندنا. في النماذج الكبيرة بعشرات الطبقات العريضة يكون التوفير أكبر بكثير.

## أخطاء شائعة

- **حساب الأوزان فقط.** التدريب يحتاج إلى أربعة أضعافها على الأقل قبل التفعيلات.
- **نسيان الـlogits.** مع مفردات كبيرة قد تكون أكبر جزء.
- **نسيان ذاكرة PyTorch المحجوزة.** المحجوز أكبر من المستخدم، وnvidia-smi يعرض المحجوز.
- **تكبير الدفعة لتسريع التدريب حتى تمتلئ الذاكرة.** استخدم تجميع التدرجات بدلًا من ذلك، كما في الدرس الخامس.
- **إهمال ما يستخدمه برنامج آخر على البطاقة نفسها.**

## تمارين

**1.** نموذج بمليار معامل. كم ذاكرة للجزء الثابت في التدريب الكامل؟ وهل يتسع في بطاقة 16 جيجابايت؟

<details>
<summary>الحل</summary>

16 جيجابايت للجزء الثابت وحده، فلا يتسع مع أي تفعيلات. الحل: محسّن بثمانية بتات، أو LoRA، أو عدة بطاقات.

</details>

**2.** ما حجم الـlogits لدفعة 8 وطول 4096 ومفردات 128 ألفًا بـfloat32؟

<details>
<summary>الحل</summary>

$8 \times 4096 \times 128{,}000 \times 4 = 16.8$ جيجابايت. لهذا تحسب المكتبات الحديثة الخسارة على أجزاء دون تكوين الـlogits كاملة.

</details>

**3.** لماذا وفر حفظ نقاط التفعيل الثلث فقط في نموذجنا؟

<details>
<summary>الحل</summary>

لأنه يوفر تفعيلات الكتل، والـlogits أكبر منها كلها وتبقى محفوظة.

</details>

## الخلاصة

- الجزء الثابت في التدريب 16 بايتًا لكل معامل مع AdamW.
- التفعيلات تكبر مع الدفعة والطول، والـlogits قد تكون أكبرها.
- حفظ نقاط التفعيل يعيد الحساب ليوفر الذاكرة.
- LoRA وQLoRA والتكميم تغير الحساب كله، فاحسب قبل التشغيل.

## المراجع

1. Rajbhandari et al. (2019)، [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
2. Chen et al. (2016)، [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)
3. Korthikanti et al. (2022)، [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
4. PyTorch، [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/02-vram-math.md) · [السابق: CPU وGPU وTPU](../20-infrastructure/01-cpu-gpu-tpu.md) · [التالي: تجهيز CUDA](../20-infrastructure/03-cuda-setup.md)
<!-- /nav -->
