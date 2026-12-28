<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/04-gguf-and-llama-cpp.md) · [السابق: GPTQ وAWQ](../19-optimization/03-gptq-and-awq.md) · [التالي: التقليم](../19-optimization/05-pruning.md)
<!-- /nav -->

# GGUF وllama.cpp

## ماذا ستتعلم

- ما ملف GGUF وما في داخله: بيانات وصفية، ووصف المصفوفات، والبيانات.
- أسماء أنواع التكميم في llama.cpp مثل Q4_K_M وQ8_0.
- كتابة نموذجنا في ملف GGUF وقراءة رأس ملف حقيقي.

## المشكلة

النموذج المكمم يحتاج إلى برنامج يشغله. llama.cpp أشهرها: مكتوب بـC وC++، ويعمل على المعالج والبطاقات من كل الشركات، ويقرأ النماذج من ملف واحد بصيغة GGUF. الملف الواحد يحمل كل ما يلزم: الأوزان المكممة، والـtokenizer، وإعدادات البنية. حين تحمّل نموذجًا مثل «gemma-4-12B-it-Q4_K_M.gguf» فأنت تحمّل هذه الصيغة. هذا الدرس يفتحها ويبين ما بداخلها.

## مثال من الحياة

كتاب له صفحة فهرس في أوله: العنوان والمؤلف وعدد الفصول، ثم جدول يقول أين يبدأ كل فصل وكم صفحة فيه. القارئ يقرأ الفهرس أولًا ثم يقفز مباشرة إلى الفصل الذي يريده. رأس GGUF هو الفهرس، والبرنامج يقرأ المصفوفة من موضعها مباشرة دون قراءة الملف كله.

## الفكرة بالرسم

```mermaid
flowchart TB
    M["GGUF · الإصدار 3 · عدد المصفوفات والمفاتيح"] --> K["مفاتيح: البنية والسياق والـtokenizer"]
    K --> T["لكل مصفوفة: الاسم والأبعاد والنوع والموضع"]
    T --> D["البيانات، كل مصفوفة على حد 32 بايت"]
```

## الشرح

**البنية.** يبدأ الملف بالبايتات `GGUF` ثم رقم الإصدار وعدد المصفوفات وعدد المفاتيح. بعدها مفاتيح وقيم: نصوص وأرقام ومصفوفات، مثل `general.architecture` و`llama.context_length`، ومفردات الـtokenizer كاملة. ثم لكل مصفوفة: اسمها وعدد أبعادها والأبعاد ونوعها وموضعها من بداية منطقة البيانات. ثم البيانات نفسها، كل مصفوفة تبدأ عند مضاعف لـ32 بايتًا كي يقرأها المعالج بكفاءة.

**القراءة دون نسخ.** لأن كل مصفوفة لها موضع ثابت، يربط llama.cpp الملف بالذاكرة مباشرة (memory mapping): نظام التشغيل يحمّل الصفحات عند الحاجة. لهذا يبدأ نموذج بعشرات الجيجابايتات العمل في ثوانٍ، ويتشارك برنامجان الملف نفسه دون نسختين.

**أسماء التكميم.** `Q8_0`: ثمانية بتات، مقياس لكل 32 وزنًا. `Q4_0`: أربعة بتات بمقياس لكل 32. الأنواع التي تنتهي بـK مثل `Q4_K` تستخدم كتلًا كبيرة من 256 وزنًا مقسمة إلى كتل صغيرة، ومقاييس الكتل الصغيرة نفسها مكممة، فتقترب الكلفة من 4.5 بت للوزن بدقة أفضل. واللاحقة `_S` و`_M` و`_L` تعني خلطة: بعض المصفوفات الحساسة، مثل مصفوفة الإخراج وبعض طبقات الانتباه، تُحفظ ببتات أكثر. `Q4_K_M` الاختيار الشائع: توازن جيد بين الحجم والجودة.

**llama.cpp مع نموذجنا.** llama.cpp يدعم بنى محددة يعرفها، مثل Llama وQwen وGemma. نموذجنا بنية خاصة بنا، فلا يشغله llama.cpp دون إضافة البنية إلى كوده. لذلك نكتب له ملفًا بالصيغة الصحيحة ونقرؤه بأنفسنا، ونقرأ رأس ملف حقيقي من نموذج تضمين صغير موجود على الجهاز. وهذه هي الأوامر المعتادة لنموذج مدعوم، من داخل مجلد [llama.cpp](https://github.com/ggml-org/llama.cpp) بعد بنائه:

```bash
# تحويل نموذج Hugging Face إلى GGUF ثم تكميمه
python convert_hf_to_gguf.py path/to/model --outfile model-f16.gguf --outtype f16
./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
# تشغيل خادم متوافق مع OpenAI مع 99 طبقة على البطاقة
./llama-server -m model-Q4_K_M.gguf -ngl 99 -c 4096 --port 8080
```

## احسبها بيدك

مصفوفة $4096 \times 4096$ بـ`Q8_0`: كل 32 وزنًا كتلة فيها 32 بايتًا للأعداد ومقياس بـ16 بت، أي 34 بايتًا، فالكلفة $34 \times 8 / 32 = 8.5$ بت للوزن. عدد الكتل $16.8 \times 10^6 / 32 = 524{,}288$، والحجم $524{,}288 \times 34 = 17.8$ مليون بايت، مقابل 33.6 مليونًا بـ16 بت.

## جرّبها بالكود

```python
import os, tempfile
import numpy as np
import torch
from labs.llm.gguf import read_header, write
from labs.llm.model import GPT, Config

torch.manual_seed(0)
config = Config(vocab=300, context=32, width=48, layers=2, heads=4)
model = GPT(config)
tensors = {name: p.detach().numpy() for name, p in model.state_dict().items() if name != "head.weight"}
meta = {"general.architecture": "course-gpt", "course-gpt.context_length": config.context,
        "course-gpt.embedding_length": config.width, "course-gpt.block_count": config.layers}
path = os.path.join(tempfile.mkdtemp(), "course.gguf")
write(path, meta, tensors)

version, meta_back, info = read_header(path)
print("version:", version, "keys:", len(meta_back), "tensors:", len(info))
print("metadata:", meta_back)
for name, shape, kind, offset in info[:4]:
    print(f"  {name:28} shape={shape} type={kind} offset={offset}")
print("all offsets aligned to 32:", all(offset % 32 == 0 for *_, offset in info))
print("file size:", os.path.getsize(path), "bytes for", sum(t.size for t in tensors.values()), "numbers")
```

```text
version: 3 keys: 4 tensors: 28
metadata: {'general.architecture': 'course-gpt', 'course-gpt.context_length': 32, 'course-gpt.embedding_length': 48, 'course-gpt.block_count': 2}
  tokens.weight                shape=(48, 300) type=F32 offset=0
  positions.weight             shape=(48, 32) type=F32 offset=57600
  blocks.0.norm1.weight        shape=(48,) type=F32 offset=63744
  blocks.0.norm1.bias          shape=(48,) type=F32 offset=63936
all offsets aligned to 32: True
file size: 292096 bytes for 72576 numbers
```

لاحظ أن الأبعاد معكوسة: مصفوفة الرموز في PyTorch بحجم 300 × 48، وفي GGUF تُكتب 48 ثم 300، لأن ggml يبدأ بالبعد الذي يتغير أسرع في الذاكرة. والآن رأس ملف حقيقي: نموذج التضمين `multilingual-e5-small` بتكميم `Q8_0`، نقرأ رأسه فقط دون تحميل أوزانه.

> تحتاج هذه الكتلة إلى ملف GGUF على جهازك. ضع مساره في `path`، ويصلح أي ملف GGUF مع تغيير أسماء المفاتيح.

<!-- skip: needs a GGUF file on the author's machine -->
```python
import os
from collections import Counter
from labs.llm.gguf import read_header

path = "multilingual-e5-small-Q8_0.gguf"
version, meta, info = read_header(path)
print(f"version={version} keys={len(meta)} tensors={len(info)} size={os.path.getsize(path) / 1e6:.1f} MB")
for key in ("general.architecture", "bert.block_count", "bert.context_length", "bert.embedding_length", "bert.attention.head_count", "tokenizer.ggml.model"):
    print(f"  {key} = {meta[key]}")
print("  tokenizer.ggml.tokens =", meta["tokenizer.ggml.tokens"][-1])
print("types:", dict(Counter(kind for *_, kind, _ in info)))
for name, shape, kind, offset in info[:3]:
    print(f"  {name:22} shape={shape} type={kind} offset={offset}")
```

```text
version=3 keys=33 tensors=197 size=132.4 MB
  general.architecture = bert
  bert.block_count = 12
  bert.context_length = 511
  bert.embedding_length = 384
  bert.attention.head_count = 12
  tokenizer.ggml.model = t5
  tokenizer.ggml.tokens = ... 250037 items
types: {'F32': 124, 'Q8_0': 73}
  position_embd.weight   shape=(384, 511) type=F32 offset=0
  token_embd.weight      shape=(384, 250037) type=Q8_0 offset=784896
  token_embd_norm.bias   shape=(384,) type=F32 offset=102800000
```

النموذج بنية BERT باثنتي عشرة طبقة، والمفردات 250 ألف رمز محفوظة كاملة داخل الملف. المصفوفات الكبيرة بـ`Q8_0`، والصغيرة مثل التحيزات ومعاملات التطبيع بـ`F32`، لأن تكميمها لا يوفر شيئًا يذكر وقد يضر. ومصفوفة الرموز وحدها 250037 × 384، أي 96 مليون رقم، وهي أكبر جزء في هذا النموذج.

## أخطاء شائعة

- **تحميل ملف GGUF لبنية لا يدعمها إصدار llama.cpp عندك.** يفشل التحميل برسالة «unknown architecture».
- **اختيار أقل تكميم دائمًا.** Q2_K يوفر الحجم ويضر الجودة كثيرًا في النماذج الصغيرة.
- **نسيان أن الأبعاد معكوسة** عند الكتابة أو القراءة.
- **تكميم التحيزات ومعاملات التطبيع.** صغيرة وحساسة، فتبقى F32.
- **ملف من مصدر مجهول.** الصيغة لا تحمل كودًا، لكن تحقق من البصمة والمصدر.

## تمارين

**1.** كم بتًا لكل وزن في `Q4_0` (أربعة بتات ومقياس 16 بت لكل 32 وزنًا)؟

<details>
<summary>الحل</summary>

$4 + 16 / 32 = 4.5$ بت.

</details>

**2.** لماذا تبدأ كل مصفوفة عند مضاعف لـ32 بايتًا؟

<details>
<summary>الحل</summary>

كي يقرأها المعالج بتعليمات المتجهات الواسعة دون قراءة غير محاذاة، وكي يعمل ربط الملف بالذاكرة مباشرة.

</details>

**3.** نموذج 8 مليارات معامل بـ`Q4_K_M` حجمه نحو 4.9 جيجابايت. كم بتًا للوزن في المتوسط؟

<details>
<summary>الحل</summary>

$4.9 \times 8 / 8 = 4.9$ بت تقريبًا، أكثر من 4.5 لأن بعض المصفوفات محفوظة ببتات أكثر.

</details>

## الخلاصة

- GGUF ملف واحد: مفاتيح وصفية، ووصف المصفوفات بمواضعها، ثم البيانات محاذاة على 32 بايتًا.
- llama.cpp يربط الملف بالذاكرة فيبدأ بسرعة.
- Q8_0 وQ4_0 وأنواع K، واللاحقة S وM وL تعني خلطة بتات.
- كتبنا نموذجنا بالصيغة، وقرأنا رأس نموذج حقيقي.

## المراجع

1. ggml، [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
2. ggml-org، [llama.cpp](https://github.com/ggml-org/llama.cpp)
3. Wang et al. (2022)، [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/04-gguf-and-llama-cpp.md) · [السابق: GPTQ وAWQ](../19-optimization/03-gptq-and-awq.md) · [التالي: التقليم](../19-optimization/05-pruning.md)
<!-- /nav -->
