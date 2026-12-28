<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/06-serving-throughput.md) · [السابق: التقليم](../19-optimization/05-pruning.md) · [التالي: CPU وGPU وTPU](../20-infrastructure/01-cpu-gpu-tpu.md)
<!-- /nav -->

# سرعة الخدمة والدفعات

## ماذا ستتعلم

- ذاكرة المفاتيح والقيم (KV cache): لماذا لا نعيد حساب النص كله لكل رمز.
- الفرق بين زمن الاستجابة والإنتاجية، ودور الدفعات.
- حساب ذاكرة الـKV cache، وفكرة PagedAttention والدفعات المستمرة.

## المشكلة

دالة `generate` في نموذجنا تمرر النص كله في النموذج لتوليد كل رمز جديد. لتوليد 200 رمز بعد سؤال من 16 رمزًا، نحسب الانتباه لـ16 موضعًا، ثم 17، ثم 18، حتى 216. أغلب هذا الحساب تكرار: مفاتيح الرموز السابقة وقيمها لا تتغير. وفي الخدمة الحقيقية تصل طلبات كثيرة في الوقت نفسه، والسؤال ليس سرعة طلب واحد بل عدد الرموز في الثانية لكل المستخدمين.

## مثال من الحياة

كاتب يملي رسالة على سكرتير. لو أعاد السكرتير كتابة الرسالة من أولها مع كل كلمة جديدة، لصار العمل أبطأ كلما طالت. السكرتير الذكي يحتفظ بما كتب ويضيف الكلمة الجديدة فقط. ولو كان عنده عشرة كتّاب، يكتب لهم معًا كلمة لكل واحد في كل دورة، فينجز أكثر في الساعة، وإن تأخرت كل رسالة قليلًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["السؤال كله مرة واحدة"] -->|"احفظ k وv لكل طبقة"| C["KV cache"]
    N["الرمز الجديد وحده"] --> A["انتباه مع كل ما في الذاكرة"]
    C --> A
    A -->|"أضف k وv الجديدين"| C
    A --> O["الرمز التالي"]
```

## الشرح

**الذاكرة.** في الانتباه، كل رمز يحسب استعلامًا $q$ ويقارنه بمفاتيح $k$ كل الرموز السابقة، ثم يأخذ متوسط قيمها $v$. مفاتيح الرموز السابقة وقيمها لا تتغير عندما يأتي رمز جديد، لأن النموذج سببي. فنحفظها في ذاكرة لكل طبقة، ونمرر الرمز الجديد وحده: يحسب $q, k, v$ لنفسه، ويضيف $k, v$ إلى الذاكرة، ويحسب انتباهه مع الذاكرة كلها. الحساب لكل رمز يصبح ثابتًا تقريبًا بدل أن يكبر مع طول النص.

**ثمن الذاكرة.** الذاكرة تكبر مع الطول وعدد الطلبات: لكل رمز، في كل طبقة، مفتاح وقيمة بعرض النموذج. في النماذج الكبيرة تصبح هذه الذاكرة أكبر من الأوزان نفسها عند السياقات الطويلة. لهذا ظهرت تقنيات مثل GQA، حيث تتشارك عدة رؤوس استعلام مفتاحًا وقيمة واحدة، فتصغر الذاكرة عدة مرات.

**زمن الاستجابة والإنتاجية.** زمن الاستجابة: كم ينتظر المستخدم الواحد لكل رمز. الإنتاجية: كم رمزًا ينتج الخادم في الثانية لكل المستخدمين. توليد رمز واحد لطلب واحد لا يشغل البطاقة: أغلب الوقت ينتظر قراءة الأوزان من الذاكرة أو تعليمات Python. فإذا جمعنا طلبات كثيرة في دفعة واحدة، نقرأ الأوزان مرة ونستخدمها لكل الطلبات، فتكبر الإنتاجية كثيرًا ويزيد زمن كل خطوة قليلًا.

**الخوادم الحديثة.** vLLM يحفظ الذاكرة في صفحات صغيرة ثابتة الحجم كذاكرة نظام التشغيل (PagedAttention)، فلا يحجز لكل طلب مساحة السياق الأقصى، فيتسع لطلبات أكثر. والدفعات المستمرة تُدخل طلبًا جديدًا في الدفعة فور انتهاء آخر، بدل انتظار انتهاء الدفعة كلها.

## احسبها بيدك

ذاكرة نموذجنا: 6 طبقات، وعرض 320، ومفتاح وقيمة، وbfloat16 ببايتين: $6 \times 2 \times 320 \times 2 = 7{,}680$ بايتًا لكل رمز. لسياق 256 رمزًا ودفعة 32: $7680 \times 256 \times 32 = 63$ مليون بايت. ونموذج بثمانية مليارات معامل، 32 طبقة، و8 رؤوس مفاتيح بعرض 128 (GQA): $32 \times 2 \times 8 \times 128 \times 2 = 131{,}072$ بايتًا لكل رمز، فسياق 8192 لطلب واحد يحتاج إلى 1.07 جيجابايت.

## جرّبها بالكود

```python
import torch
from labs.llm.model import GPT, Config
from labs.llm.serve import generate_cached

torch.manual_seed(0)
model = GPT(Config(vocab=200, context=64, width=64, layers=2, heads=4)).eval()
prompt = torch.randint(0, 200, (3, 8))
print("same tokens as plain generation:", torch.equal(generate_cached(model, prompt, 40), model.generate(prompt, 40, temperature=0)))

prompt_length, steps = 16, 200
without = sum(prompt_length + i for i in range(steps))
with_cache = prompt_length + (steps - 1)
print(f"positions passed through the model for {steps} tokens: without cache={without:,} with cache={with_cache}")
```

```text
same tokens as plain generation: True
positions passed through the model for 200 tokens: without cache=23,100 with cache=215
```

الذاكرة لا تغير الناتج: الرموز نفسها بالضبط. لكنها تخفض المواضع المحسوبة لتوليد 200 رمز من أكثر من 22 ألفًا إلى 215. والآن السرعة الفعلية على البطاقة بثلاثة أحجام للدفعة:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, torch
from labs.llm.report import load
from labs.llm.serve import generate_cached

model, _ = load("runs/10m/best.pt", "cuda")
model.eval()
for batch in (1, 8, 32):
    prompt = torch.randint(0, 8192, (batch, 16), device="cuda")
    for name, run in (("plain", lambda: model.generate(prompt, 200, temperature=0)), ("cache", lambda: generate_cached(model, prompt, 200))):
        run()
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f"batch={batch:2} {name}: {batch * 200 / seconds:7.0f} tokens/s  {seconds * 1000 / 200:.2f} ms per step")
```

```text
batch= 1 plain:     614 tokens/s  1.63 ms per step
batch= 1 cache:     545 tokens/s  1.83 ms per step
batch= 8 plain:    2658 tokens/s  3.01 ms per step
batch= 8 cache:    4710 tokens/s  1.70 ms per step
batch=32 plain:     787 tokens/s  40.65 ms per step
batch=32 cache:   18094 tokens/s  1.77 ms per step
```

نتيجة غير متوقعة لأول وهلة: بدفعة واحدة لم تسرع الذاكرة التوليد. نموذجنا صغير جدًا، فالبطاقة لا تنشغل بالحساب أصلًا، وأغلب الوقت تعليمات Python وتشغيل النوى، والذاكرة تضيف عمليات دمج. مع الدفعات الكبيرة يصبح الحساب هو الأهم، فتظهر فائدة الذاكرة بوضوح: مع الذاكرة تكبر الإنتاجية مع حجم الدفعة وزمن الخطوة ثابت تقريبًا. وبدونها انهارت دفعة 32، لأن كل خطوة تعيد حساب 32 نصًا كاملًا. في النماذج الكبيرة والسياقات الطويلة تظهر فائدة الذاكرة حتى بطلب واحد.

## أخطاء شائعة

- **قياس السرعة دون مزامنة البطاقة.** البطاقة تعمل بلا انتظار، فيقاس زمن الإرسال لا الحساب.
- **القياس في أول تشغيل.** يشمل التسخين وتجميع النوى. شغّل مرة قبل القياس.
- **الخلط بين زمن الاستجابة والإنتاجية.** الدفعات الكبيرة ترفع الثانية وقد تسيء الأولى.
- **نسيان ذاكرة الـKV cache في حساب الذاكرة.** قد تتجاوز الأوزان في السياقات الطويلة.
- **ذاكرة بلا حد للسياق.** تتجاوز جدول المواضع وينهار النموذج.

## تمارين

**1.** نموذج بـ40 طبقة وعرض 5120 دون GQA، بـbfloat16. كم ذاكرة لكل رمز؟ ولسياق 4096؟

<details>
<summary>الحل</summary>

$40 \times 2 \times 5120 \times 2 = 819{,}200$ بايت لكل رمز، و$3.4$ جيجابايت لسياق 4096.

</details>

**2.** كم يوفر GQA إذا تشاركت كل ثمانية رؤوس استعلام مفتاحًا واحدًا؟

<details>
<summary>الحل</summary>

الذاكرة تصغر ثماني مرات، لأن عدد رؤوس المفاتيح والقيم صار ثُمن رؤوس الاستعلام.

</details>

**3.** لماذا ترفع الدفعات الإنتاجية أكثر مما ترفع زمن الخطوة؟

<details>
<summary>الحل</summary>

لأن الأوزان تُقرأ من الذاكرة مرة واحدة لكل خطوة مهما كان عدد الطلبات، وقراءتها هي الجزء الأبطأ في التوليد.

</details>

## الخلاصة

- الـKV cache يحفظ مفاتيح الرموز السابقة وقيمها، فيمر الرمز الجديد وحده.
- الذاكرة تكبر مع الطول والدفعة والطبقات، وGQA يصغرها.
- الدفعات ترفع الإنتاجية، وزمن الاستجابة يزيد قليلًا.
- في نموذجنا الصغير لم تفد الذاكرة بدفعة واحدة، وأفادت بوضوح مع الدفعات.

## المراجع

1. Pope et al. (2022)، [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
2. Kwon et al. (2023)، [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
3. Ainslie et al. (2023)، [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
4. Yu et al. (2022)، [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/06-serving-throughput.md) · [السابق: التقليم](../19-optimization/05-pruning.md) · [التالي: CPU وGPU وTPU](../20-infrastructure/01-cpu-gpu-tpu.md)
<!-- /nav -->
