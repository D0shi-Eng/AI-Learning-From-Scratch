<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/09-train-1m.md) · [السابق: اكتب المدرّب](../16-train-from-scratch/08-write-the-trainer.md) · [التالي: درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md)
<!-- /nav -->

# درّب نموذج 1M

## ماذا ستتعلم

- تشغيل المشروع كاملًا من النص إلى نموذج يولد كلامًا.
- تدريب نموذج المليون معامل على البيانات الحقيقية وقراءة سجله.
- الحكم على النتيجة بالأرقام: مقارنة بالـBigram ولكل لغة وحدها.

## المشكلة

كل الأجزاء جاهزة: البيانات المنظفة، والـTokenizer، والنموذج، والمدرّب. حان وقت التشغيل الأول. نبدأ بالحجم الأصغر لسببين: يتدرب في أقل من دقيقتين فتكتشف الأخطاء بسرعة، ويعطيك أول نقطة على منحنى الحجم. والسؤال الذي يجيب عنه هذا الدرس: هل تعلم النموذج شيئًا حقيقيًا، أم أنه يبدو كذلك فقط؟

## مثال من الحياة

قبل أن يطير الطيار رحلة طويلة بطائرة جديدة، يجري رحلة قصيرة حول المطار. لا يريد منها الوصول إلى مكان، بل التأكد أن كل جهاز يعمل كما يتوقع. وبعد الهبوط يقرأ سجل الرحلة، لا انطباعه عنها. تدريب نموذج 1M هو تلك الرحلة القصيرة.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["ويكيبيديا"] -->|"prepare"| T["29 مليون رمز"]
    T -->|"train --size 1m"| C["best.pt"]
    C --> E["خسارة لكل لغة"]
    C --> G["عينات"]
    B["Bigram"] --> E
```

## الشرح

**أمران فقط.** التجهيز ثم التدريب. نفّذهما من مجلد الدورة بعد [تنزيل البيانات](02-collect-a-corpus.md)، ويلزم للتدريب بهذه السرعة بطاقة NVIDIA و[PyTorch مع CUDA](../20-infrastructure/03-cuda-setup.md):

```bash
python -m labs.llm.prepare datasets/wikipedia datasets/tokens
python -m labs.llm.train --data datasets/tokens --size 1m --steps 3000 --batch 64 --out runs/1m
```

التجهيز استغرق نحو دقيقة، وأنتج 28.8 مليون رمز للتدريب و290 ألفًا للتحقق. والتدريب 3000 خطوة بدفعة 64 جملة من 128 رمزًا، أي 24.6 مليون رمز، وهذا قريب من قاعدة Chinchilla لنموذج بمليون معامل (20 مليونًا). البيانات في `datasets/` والنقاط في `runs/`، وGit يتجاهل المجلدين. وإذا توقف التدريب فأعد الأمر نفسه ليكمل من آخر نقطة، أما البدء من الصفر فيحتاج إلى مجلد `--out` جديد.

**اقرأ السجل.** كل 250 خطوة يكتب المدرّب سطرًا: الخطوة، وخسارة آخر دفعة، وخسارة التحقق، وطول التدرج، ومعدل التعلم، والثواني. علامات التدريب السليم: خسارة التحقق تنزل مع خسارة التدريب، والفرق بينهما صغير، وطول التدرج مستقر لا يقفز.

**قارن بالـBigram.** نموذج Bigram يعدّ في بيانات التدريب كم مرة جاء كل رمز بعد كل رمز، ويتنبأ من ذلك فقط. هذا خط أساسي قوي نسبيًا، وبناؤه يأخذ ثواني. إذا لم يتفوق عليه المحول فهو لم يتعلم شيئًا من السياق الأطول. ونحسب كل لغة وحدها، لأن المتوسط يخفي لغة ضعيفة خلف لغة قوية.

**ثم اقرأ العينات.** بعد الأرقام لا قبلها. نولد بدرجة حرارة 0.8 وأفضل 50 رمزًا، ونثبت البذرة كي تتكرر العينات.

## احسبها بيدك

الخسارة 4.23 على الإنجليزية تعني أن النموذج يعطي الرمز الصحيح في المتوسط احتمالًا قدره $e^{-4.23} \approx 0.015$. هذا يبدو صغيرًا، لكن قارنه بالتخمين: $1/8192 \approx 0.00012$، أي أن النموذج أفضل منه بنحو 120 مرة. والـBigram بخسارة 4.74 يعطي $e^{-4.74} \approx 0.0087$، فالمحول أفضل منه بنحو 1.7 مرة.

## جرّبها بالكود

أولًا المشروع كاملًا على نص صغير يعمل عند أي قارئ في ثوانٍ: Tokenizer ثم ترميز ثم تدريب ثم توليد. النص مكرر، فالمطلوب هنا أن يحفظه النموذج، وهو أول سؤال في قائمة الفحص من الدرس الأخير: إذا لم يستطع النموذج أن يحفظ نصًا صغيرًا ففي الكود خطأ.

```python
import numpy as np
import torch
from labs.llm.tokenizer import Tokenizer
from labs.llm.model import Config
from labs.llm.train import Plan, fit

text = ("الشمس نجم في مركز المجموعة الشمسية. تدور الأرض حول الشمس مرة كل سنة. القمر يدور حول الأرض.\n"
        "The Sun is a star at the centre of the Solar System. The Earth goes around the Sun once a year. The Moon goes around the Earth.\n") * 40
tok = Tokenizer.train(text, 400)
ids = np.array(tok.encode(text), dtype=np.uint16)
config = Config(vocab=tok.size, context=48, width=64, layers=2, heads=4)
model, history = fit(ids, ids[:600], config, Plan(steps=200, batch=16, top=3e-3, warmup=20, every=50), log=lambda line: None)
print("tokens:", len(ids), " loss by step:", [round(h["valid"], 2) for h in history])
model.eval()
for prompt in ("تدور الأرض", "The Moon"):
    out = model.generate(torch.tensor([tok.encode(prompt)]), 15, temperature=0)
    print(repr(tok.decode(out[0].tolist())))
```

```text
tokens: 2080  loss by step: [0.28, 0.04, 0.02, 0.02]
'تدور الأرض حول الشمس مرة كل سنة. القمر يدور حول الأرض.\nThe Sun is'
'The Moon goes around the Earth.\nالشمس نجم في مركز المجموعة الشمسية. تدور الأرض'
```

النموذج أكمل الجملتين كما هما في النص. الكود سليم. والآن النتائج الحقيقية. الكتل التالية تحتاج إلى البيانات والنقاط المحفوظة على جهازك.

<!-- skip: needs the trained checkpoint -->
```python
import json, torch
history = json.loads(torch.load("runs/1m/last.pt", weights_only=True, map_location="cpu")["history"])
for row in history[::2] + [history[-1]]:
    print({k: row[k] for k in ("step", "train", "valid", "norm", "lr")})
print(f"seconds={history[-1]['seconds']} tokens={3000 * 64 * 128 / 1e6:.1f}M")
```

```text
{'step': 250, 'train': 5.8623, 'valid': 5.7992, 'norm': 0.409, 'lr': 0.002982}
{'step': 750, 'train': 5.0069, 'valid': 5.0873, 'norm': 0.539, 'lr': 0.00268}
{'step': 1250, 'train': 4.8044, 'valid': 4.8154, 'norm': 0.624, 'lr': 0.002082}
{'step': 1750, 'train': 4.5732, 'valid': 4.6662, 'norm': 0.695, 'lr': 0.001361}
{'step': 2250, 'train': 4.5054, 'valid': 4.5605, 'norm': 0.708, 'lr': 0.000723}
{'step': 2750, 'train': 4.4403, 'valid': 4.4932, 'norm': 0.762, 'lr': 0.00035}
{'step': 3000, 'train': 4.4248, 'valid': 4.4792, 'norm': 0.808, 'lr': 0.0003}
seconds=85.4 tokens=24.6M
```

<!-- skip: needs the prepared data and the trained checkpoint -->
```python
import numpy as np
from pathlib import Path
from labs.llm.report import bigram_loss, load, language_losses, samples, tokenizer_of

data = Path("datasets/tokens")
train = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, step = load("runs/1m/best.pt")
print("parameters:", model.count(), " best step:", step)
print("bigram:", {lang: round(bigram_loss(train, np.fromfile(data / f"valid_{lang}.bin", dtype=np.uint16), 8192), 3) for lang in ("ar", "en")})
print("model: ", language_losses(model, data))
for text in samples(model, tokenizer_of(data), ["كانت مدينة بغداد", "The city of London"]):
    print(repr(text))
```

```text
parameters: 977120  best step: 3000
bigram: {'ar': 5.428, 'en': 4.742}
model:  {'ar': 5.104, 'en': 4.23}
'كانت مدينة بغداد لتاريخ عام 1854.\nتوفي ماريا في عام 1824 قبل الميلاد في عام 1916.\nالمطالب في عام 1846، عين جيل وثيقا في جامعة كولومب'
"The city of London's Singrian Squan. The town was built on June 29, 1796.\nThe city is on the Mainte. The districts in the area of the"
```

النموذج تفوق على الـBigram في اللغتين: 5.10 مقابل 5.43 في العربية، و4.23 مقابل 4.74 في الإنجليزية. والفرق بين خسارة التدريب وخسارة التحقق صغير، فلا حفظ. أما العربية فأصعب: البيانات العربية ربع البيانات فقط، والكلمة العربية تتنوع أشكالها أكثر. والعينات تشبه ويكيبيديا في شكلها: تواريخ، وأسماء أماكن، وتراكيب مثل «توفي في عام». لكنها بلا معنى متماسك، فهي تقول إن شخصًا توفي في عام قبل الميلاد ثم في عام 1916. هذا ما توقعناه في الدرس الأول من نموذج بمليون معامل: يتعلم شكل اللغة لا معرفتها.

## أخطاء شائعة

- **قراءة العينات قبل الأرقام.** جملة جميلة واحدة تقنعك بنموذج سيئ.
- **المتوسط وحده.** يخفي أن العربية متأخرة كثيرًا عن الإنجليزية.
- **مقارنة نماذج بـTokenizers مختلفة.** الخسارة لكل رمز لا تُقارن إذا اختلفت الرموز. قارن بالخسارة لكل حرف أو لكل بايت.
- **التدريب الطويل قبل التشغيل القصير.** دقيقتان على 1M تكشفان ما لا تكشفه ساعة من الانتظار.
- **نسيان تثبيت بذرة التوليد.** لن تستطيع مقارنة العينات بين نموذجين.

## تمارين

**1.** حول خسارة العربية 5.10 إلى خسارة لكل حرف، علمًا أن الرمز العربي فيه 2.88 حرف في المتوسط.

<details>
<summary>الحل</summary>

$5.10 / 2.88 = 1.77$ لكل حرف. وللإنجليزية $4.23 / 3.18 = 1.33$. الفرق أقل مما يبدو في الخسارة لكل رمز، لكن العربية ما زالت أصعب.

</details>

**2.** لماذا لا نطلب من نموذج 1M أن يكمل «عاصمة فرنسا هي» إكمالًا صحيحًا؟

<details>
<summary>الحل</summary>

لأن الحقائق تحتاج إلى سعة تحفظها. مليون معامل، ثلثاها في جدول الرموز، تكفي بالكاد لتعلم الإملاء والتراكيب الشائعة.

</details>

**3.** اقترح تغييرًا واحدًا في البيانات يحسن العربية دون تغيير النموذج.

<details>
<summary>الحل</summary>

زيادة نصيب العربية في البيانات، مثلًا بأخذ ملفات عربية أكثر من ويكيبيديا، أو بتقليل الإنجليزية حتى تتساوى اللغتان. ثم قِس اللغتين مرة أخرى، لأن الإنجليزية قد تسوء.

</details>

## الخلاصة

- أمران يكفيان: التجهيز ثم التدريب، والنتائج في مجلدين يتجاهلهما Git.
- اختبر الكود بحفظ نص صغير قبل التدريب الحقيقي.
- تفوق نموذج 1M على الـBigram في اللغتين، والعربية أصعب.
- العينات تحاكي شكل ويكيبيديا بلا معنى متماسك.

## المراجع

1. Karpathy، [nanoGPT](https://github.com/karpathy/nanoGPT)
2. Eldan & Li (2023)، [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
3. Holtzman et al. (2020)، [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/09-train-1m.md) · [السابق: اكتب المدرّب](../16-train-from-scratch/08-write-the-trainer.md) · [التالي: درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md)
<!-- /nav -->
