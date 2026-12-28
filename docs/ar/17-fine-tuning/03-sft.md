<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/03-sft.md) · [السابق: جهّز بيانات التعليمات](../17-fine-tuning/02-instruction-data.md) · [التالي: LoRA من الصفر](../17-fine-tuning/04-lora.md)
<!-- /nav -->

# SFT: الضبط بالتعليمات

## ماذا ستتعلم

- تدريب النموذج على أمثلة التعليمات: الضبط الكامل.
- قياس الدقة لكل مهمة قبل الضبط وبعده.
- اختيار معدل التعلم وعدد الخطوات للضبط.

## المشكلة

عندنا نموذج يعرف اللغة، و4000 مثال بقالب ثابت وقناع. الضبط الكامل (SFT) يكمل تدريب كل الأوزان على هذه الأمثلة. يبدو بسيطًا، لكن له إعدادات تختلف عن التدريب المسبق: البيانات أصغر بكثير، فمعدل التعلم الكبير يمحو ما تعلمه النموذج، والخطوات الكثيرة تجعله يحفظ الأمثلة.

## مثال من الحياة

جراح ماهر ينتقل إلى تخصص قريب. لا يعود إلى كلية الطب، بل يتدرب أسابيع على العمليات الجديدة، بحذر كي لا ينسى مهارته الأصلية. معدل التعلم الصغير هو هذا الحذر.

## الفكرة بالرسم

```mermaid
flowchart TB
    B["نموذج 10M"] -->|"600 خطوة، معدل 0.0001"| S["نموذج مضبوط"]
    D["4000 مثال بقناع"] --> S
    S --> A["دقة على 300 مثال جديد"]
```

## الشرح

**الحلقة.** هي حلقة التدريب نفسها مع فرقين: الدفعة تأتي من الأمثلة لا من ملف الرموز، والخسارة مقنّعة. الدالة `tune` في `labs/llm/finetune.py` تختار 32 مثالًا عشوائيًا في كل خطوة، وتبني الدفعة بالحشو والقناع، وتحسب الخسارة على الجواب، وتحدث.

**معدل التعلم.** في التدريب المسبق استخدمنا 0.0015 للعشرة ملايين. للضبط الكامل نستخدم 0.0001، أي أقل بخمس عشرة مرة. القاعدة العملية أن يكون معدل الضبط بين عُشر وجزء من ثلاثين من معدل التدريب المسبق. ولا نحتاج إلى إحماء طويل، لأن الأوزان في منطقة جيدة أصلًا.

**عدد الخطوات.** 600 خطوة بدفعة 32 تعني أن النموذج رأى كل مثال نحو خمس مرات. الجواب قصير والمهمة محدودة، فالتعلم سريع. لو زدنا كثيرًا لانخفضت خسارة التدريب ولم تتحسن الدقة على الأمثلة الجديدة.

**القياس.** نولد الجواب بأعلى احتمال (درجة حرارة صفر) حتى رمز النهاية، ثم نقارنه بالجواب الصحيح حرفًا بحرف. ونحسب الدقة لكل مهمة ولكل لغة سؤال، لأن المتوسط قد يخفي مهمة فاشلة خلف مهمة سهلة.

## احسبها بيدك

قبل الضبط يعطي النموذج الرمز «English» بعد `### A` احتمالًا ضئيلًا، فقد رأى `### A` نادرًا أو لم يره في ويكيبيديا. لو كان الاحتمال $10^{-4}$ لكانت خسارته $-\ln 10^{-4} = 9.2$. بعد الضبط، إذا صار الاحتمال 0.98، فالخسارة $-\ln 0.98 = 0.02$. هذا ما سنراه: خسارة الضبط تنزل من عدة وحدات إلى قرب الصفر.

## جرّبها بالكود

نجرب الحلقة كاملة على نموذج صغير جدًا يتدرب من الصفر على المهمة نفسها، كي تعمل عند أي قارئ على المعالج.

```python
import torch
from labs.llm.finetune import accuracy, make_tasks, tune
from labs.llm.model import GPT, Config
from labs.llm.tokenizer import Tokenizer

sentences = {"ar": ["القطة تجلس على السجادة الحمراء قرب النافذة الكبيرة", "يحب الأطفال اللعب في الحديقة بعد المدرسة كل يوم"],
             "en": ["The cat sits on the red carpet near the big window", "Children like playing in the garden after school every day"]}
train, test = make_tasks(sentences, 400, seed=0), make_tasks(sentences, 40, seed=1)
tok = Tokenizer.train("\n".join(q + " " + a for q, a in train) + "\n### Q\n### A\n", 400)

torch.manual_seed(0)
model = GPT(Config(vocab=tok.size, context=64, width=64, layers=2, heads=4))
print("before:", accuracy(model, tok, test))
loss = tune(model, list(model.parameters()), train, tok, steps=300, lr=3e-3, batch_size=16)
score = accuracy(model, tok, test)
# النموذج الصغير يتذبذب كثيرًا بين المعالجات، فنطبع أحكامًا لا أرقامًا
print("training loss below 0.1:", loss < 0.1)
print("test accuracy between 40% and 80%:", 0.4 < score < 0.8)
```

```text
before: 0.0
training loss below 0.1: True
test accuracy between 40% and 80%: True
```

النموذج الصغير، المدرب من الصفر على 400 مثال من أربع جمل، حفظ أمثلة التدريب فنزلت خسارته تحت 0.1، لكن دقته على الأمثلة الجديدة بقيت بين 40% و80%: لا يعرف لغة يبني عليها. والآن النموذج الحقيقي الذي يعرف اللغتين، على البطاقة وبالنصوص الحقيقية:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, torch
from pathlib import Path
from labs.llm.finetune import accuracy, by_task, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
model, _ = load("runs/10m/best.pt", "cuda")
print("before:", accuracy(model, tok, test, "cuda"))
torch.manual_seed(0)
start = time.perf_counter()
loss = tune(model, list(model.parameters()), train, tok, steps=600, lr=1e-4, device="cuda")
print(f"after: loss={loss:.3f} accuracy={accuracy(model, tok, test, 'cuda'):.3f} seconds={time.perf_counter() - start:.0f}")
print(by_task(model, tok, test, "cuda"))
```

```text
before: 0.0
after: loss=0.016 accuracy=0.837 seconds=28
{'count-ar': 0.71, 'count-en': 0.68, 'language-ar': 1.0, 'language-en': 0.99}
```

من صفر إلى أكثر من 80% في أقل من نصف دقيقة. مهمة اللغة شبه كاملة في اللغتين، والعد أصعب بوضوح، وهذا ما توقعناه: النموذج عرف اللغتين من التدريب المسبق، لكنه لم يتعلم العد. والنتائج على البطاقة تتغير قليلًا من تشغيل إلى آخر، فسنكرر المقارنات المهمة بعدة بذور في الدرس القادم.

## أخطاء شائعة

- **معدل تعلم التدريب المسبق.** يمحو ما تعلمه النموذج في خطوات قليلة.
- **الحكم من خسارة الضبط.** تنزل إلى الصفر حتى مع الحفظ. قِس الدقة على أمثلة جديدة.
- **مقارنة الجواب بعد قصه بطريقة مختلفة عن التدريب.** المسافات وعلامة النهاية تغير النتيجة.
- **تشغيل واحد للمقارنة.** الفروق الصغيرة قد تكون ضجيجًا.
- **نسيان `model.eval()` عند القياس** إذا كان في النموذج إسقاط.

## تمارين

**1.** لماذا نقيس بدرجة حرارة صفر؟

<details>
<summary>الحل</summary>

كي يكون الجواب نفسه في كل مرة، فنقيس ما يعرفه النموذج لا حظ السحب العشوائي.

</details>

**2.** الدقة 99% على مهمة اللغة و72% على العد. ماذا تفعل لتحسين العد؟

<details>
<summary>الحل</summary>

أمثلة عد أكثر وأكثر تنوعًا، أو تقسيم الجواب إلى خطوات مثل ترقيم الكلمات قبل العدد، أو نموذج أكبر. ثم تقيس العد وحده لترى الأثر.

</details>

**3.** 4000 مثال ودفعة 32 و600 خطوة. كم مرة رأى النموذج كل مثال؟

<details>
<summary>الحل</summary>

$600 \times 32 / 4000 = 4.8$ مرة في المتوسط.

</details>

## الخلاصة

- SFT يكمل تدريب كل الأوزان على أمثلة مقنّعة.
- معدل التعلم أصغر من التدريب المسبق بعشر إلى ثلاثين مرة.
- قِس الدقة على أمثلة جديدة، لكل مهمة ولغة.
- نموذجنا انتقل من 0% إلى أكثر من 80%، والعد أصعب من اللغة.

## المراجع

1. Ouyang et al. (2022)، [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
2. Chung et al. (2022)، [Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416)
3. Hugging Face، [TRL: SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/03-sft.md) · [السابق: جهّز بيانات التعليمات](../17-fine-tuning/02-instruction-data.md) · [التالي: LoRA من الصفر](../17-fine-tuning/04-lora.md)
<!-- /nav -->
