<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/04-kv-cache.md) · [السابق: نافذة السياق](../11-llms/03-context-window.md) · [التالي: خليط الخبراء MoE](../11-llms/05-mixture-of-experts.md)
<!-- /nav -->

# KV Cache

## ماذا ستتعلم

- لماذا يعيد التوليد البسيط حساب النص كله لكل رمز جديد.
- كيف تحفظ ذاكرة المفاتيح والقيم (KV cache) العمل السابق.
- حجم هذه الذاكرة في النماذج الحقيقية، ولماذا يقلصها GQA.

## المشكلة

لتوليد الرمز رقم 500، يقرأ النموذج الرموز الـ499 السابقة. ولتوليد الرمز 501، يقرأ 500. التوليد البسيط يعيد حساب كل شيء في كل خطوة، فالعمل الكلي يكبر بمربع طول الجواب. لكن الرموز السابقة لم تتغير، ومفاتيحها وقيمها في كل طبقة هي نفسها. لماذا نحسبها مرة أخرى؟

## مثال من الحياة

كاتب يكتب رسالة طويلة، وقبل كل كلمة جديدة يعيد قراءة الرسالة كلها من أولها ليفهمها من جديد. الأذكى أن يحتفظ بملاحظات عن كل ما كتبه، فيقرأ الملاحظات ويضيف الكلمة الجديدة، ثم يضيف ملاحظتها هي.

## الفكرة بالرسم

```mermaid
flowchart LR
    N["رمز جديد"] --> Q["q وk وv للرمز الجديد فقط"]
    C[("الذاكرة: k وv لكل الرموز السابقة في كل طبقة")] --> A["انتباه q الجديد على كل k وv"]
    Q --> A
    Q -->|"أضف k وv"| C
    A --> O["الرمز التالي"]
```

## الشرح

**ما الذي يتكرر؟** في كل طبقة، كل رمز ينتج مفتاحًا وقيمة. مع القناع السببي، تمثيل الرمز 10 لا يعتمد على ما بعده، فمفتاحه وقيمته لا يتغيران حين نضيف رموزًا جديدة. فقط الرمز الجديد يحتاج إلى حساب: استعلامه، ومفتاحه، وقيمته، ثم انتباهه على كل المفاتيح والقيم المحفوظة.

**المرحلتان.** أولًا مرحلة «الملء المسبق» (prefill): يمر النموذج على السؤال كله مرة واحدة بالتوازي ويملأ الذاكرة. ثم مرحلة «فك الترميز» (decode): رمز واحد في كل خطوة، يقرأ الذاكرة ويضيف إليها. الأولى محدودة بالحساب، والثانية بقراءة الذاكرة، ولهذا تقيس خوادم النماذج الزمن حتى أول رمز منفصلًا عن سرعة التوليد.

**الثمن: الذاكرة.** لكل رمز، لكل طبقة، نحفظ مفتاحًا وقيمة بعرض الرؤوس كلها. الحجم: $2 \times \text{طبقات} \times \text{رؤوس المفاتيح} \times \text{عرض الرأس} \times \text{الطول} \times \text{بايتات}$. في نموذج بحجم Llama 3 8B وسياق طويل، تصير الذاكرة جيجابايتات لكل محادثة، وهي ما يحد عدد المستخدمين على بطاقة واحدة.

**GQA.** في الانتباه بمجموعات الاستعلام، تتشارك عدة رؤوس استعلام رأس مفتاح وقيمة واحدًا. Llama 3 8B فيه 32 رأس استعلام و8 رؤوس مفاتيح فقط، فالذاكرة أصغر أربع مرات، والجودة تكاد لا تتأثر. وقد كتبنا `generate_cached` في الوحدة 19 وقسنا أثره على سرعة الخدمة؛ هنا نفهم لماذا يعطي النتيجة نفسها بالضبط.

## احسبها بيدك

جواب من 1000 رمز بعد سؤال من 100. بلا ذاكرة، الخطوة $i$ تعالج $100 + i$ رمزًا: المجموع $\sum_{i=0}^{999} (100 + i) = 100{,}000 + 499{,}500 = 599{,}500$ رمز. بالذاكرة: 100 في الملء المسبق، ثم رمز واحد لكل خطوة: $100 + 1000 = 1100$. أقل بنحو 545 مرة في عدد الرموز المعالجة عبر الطبقات الخطية.

## جرّبها بالكود

```python
import torch
from labs.llm.model import GPT, Config
from labs.llm.serve import generate_cached

torch.manual_seed(0)
model = GPT(Config(vocab=200, context=128, width=64, layers=3, heads=4)).eval()
prompt = torch.randint(0, 200, (1, 20))
with torch.no_grad():
    plain = model.generate(prompt, 30, temperature=0)
cached = generate_cached(model, prompt, 30)
print("cached generation gives exactly the same tokens:", torch.equal(plain, cached))

prompt_length, answer = 100, 1000
without = sum(prompt_length + i for i in range(answer))
print(f"tokens processed for a {answer}-token answer: without cache {without:,}, with cache {prompt_length + answer:,}")

def cache_gib(layers, kv_heads, head_width, length, bytes_per_value=2):
    return 2 * layers * kv_heads * head_width * length * bytes_per_value / 2 ** 30

print(f"our 10M model, 256 tokens, fp32: {cache_gib(6, 5, 64, 256, 4) * 2 ** 10:.1f} MiB")
print(f"Llama-3-8B-like, 8192 tokens, bf16, 32 key heads (no GQA): {cache_gib(32, 32, 128, 8192):.1f} GiB")
print(f"Llama-3-8B-like, 8192 tokens, bf16, 8 key heads (GQA):     {cache_gib(32, 8, 128, 8192):.1f} GiB")
print(f"same with GQA at 128k tokens: {cache_gib(32, 8, 128, 131072):.1f} GiB, more than the 16 GB of weights")
```

```text
cached generation gives exactly the same tokens: True
tokens processed for a 1000-token answer: without cache 599,500, with cache 1,100
our 10M model, 256 tokens, fp32: 3.8 MiB
Llama-3-8B-like, 8192 tokens, bf16, 32 key heads (no GQA): 4.0 GiB
Llama-3-8B-like, 8192 tokens, bf16, 8 key heads (GQA):     1.0 GiB
same with GQA at 128k tokens: 16.0 GiB, more than the 16 GB of weights
```

الذاكرة لا تغير النتيجة: التوليد بها وبدونها يعطي الرموز نفسها حرفيًا. والعد يوضح التوفير: أكثر من نصف مليون رمز مقابل 1100. والحساب الأخير يوضح الثمن: في نموذج بحجم 8 مليارات، 8192 رمزًا تحتاج 4 GiB بلا GQA و1 GiB معه، وبسياق 128 ألفًا تصير الذاكرة 16 GiB، أكبر من أوزان النموذج نفسها. لهذا تهتم خوادم مثل vLLM بإدارة هذه الذاكرة بدقة.

## أخطاء شائعة

- **نسيان تحديث الموضع مع الذاكرة.** الرمز الجديد موضعه بعد كل ما في الذاكرة، لا صفر.
- **تطبيق القناع السببي على رمز واحد جديد.** يرى كل ما سبقه، فلا قناع إلا في الملء المسبق.
- **تقدير ذاكرة البطاقة بالأوزان فقط.** أضف ذاكرة KV لكل محادثة متزامنة.
- **ظن أن الذاكرة تقريب.** النتيجة مطابقة.
- **الاحتفاظ بالذاكرة بعد تغيير بداية النص.** أي تغيير مبكر يبطل كل ما بعده.

## تمارين

**1.** كم حجم ذاكرة KV لنموذج بـ24 طبقة و4 رؤوس مفاتيح بعرض 128، وسياق 4096، بدقة bf16؟

<details>
<summary>الحل</summary>

$2 \times 24 \times 4 \times 128 \times 4096 \times 2 = 201{,}326{,}592$ بايت، أي 192 MiB.

</details>

**2.** لماذا تتسع بطاقة لمستخدمين أكثر مع GQA؟

<details>
<summary>الحل</summary>

لأن ذاكرة كل محادثة أصغر بنسبة رؤوس الاستعلام إلى رؤوس المفاتيح، والأوزان مشتركة بين الجميع.

</details>

**3.** ما الفرق بين الزمن حتى أول رمز وسرعة التوليد؟

<details>
<summary>الحل</summary>

الأول زمن الملء المسبق على السؤال كله، ويطول مع طول السؤال. والثاني رموز في الثانية في مرحلة فك الترميز.

</details>

## الخلاصة

- التوليد البسيط يعيد حساب الماضي لكل رمز.
- KV cache يحفظ مفاتيح وقيم الماضي، فيُحسب الرمز الجديد وحده.
- النتيجة مطابقة، وتحققنا من ذلك.
- الثمن ذاكرة تكبر مع الطول، وGQA يقلصها.

## المراجع

1. Pope et al. (2022)، [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
2. Kwon et al. (2023)، [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
3. Ainslie et al. (2023)، [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/04-kv-cache.md) · [السابق: نافذة السياق](../11-llms/03-context-window.md) · [التالي: خليط الخبراء MoE](../11-llms/05-mixture-of-experts.md)
<!-- /nav -->
