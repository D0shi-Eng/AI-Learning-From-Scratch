<!-- nav -->
[الفهرس](README.md) · [English](../../en/13-audio/03-speech-recognition.md) · [السابق: المخطط الطيفي](../13-audio/02-spectrograms.md) · [التالي: تحويل النص إلى كلام](../13-audio/04-text-to-speech.md)
<!-- /nav -->

# التعرف على الكلام

## ماذا ستتعلم

- مشكلة التعرف على الكلام: صوت طويل مقابل نص قصير، بلا محاذاة بينهما.
- خسارة CTC: كيف تتعلم الشبكة دون أن نخبرها متى قيل كل حرف.
- بناء نظام تعرف كامل على تسلسلات نغمات لوحة الهاتف، وقياس معدل الخطأ.

## المشكلة

ثانيتان من الكلام تعطيان 200 عمود في المخطط الطيفي، والجملة المقابلة قد تكون 20 حرفًا. أي الأعمدة تقابل أي حرف؟ لا نعرف: المتحدثون يطيلون بعض الأصوات ويختصرون غيرها، ويتوقفون. وتعليم ملايين الساعات يدويًا بمواضع كل حرف مستحيل. نريد أن نعطي النموذج الصوت والنص فقط، ويكتشف المحاذاة وحده.

## مثال من الحياة

تسمع شخصًا يملي رقم هاتف: «خمسة... ثلاثة ثلاثة... سبعة». بعض الأرقام قالها بسرعة وبعضها ببطء، وتوقف بين بعضها. تكتب «5337» دون أن تهتم بالتوقيت. لكن انتبه إلى «ثلاثة ثلاثة»: يجب أن تعرف أنهما رقمان لا رقم واحد طويل. CTC يحل هذه المشكلة بالضبط.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["الصوت"] --> S["مخطط طيفي: T عمود"]
    S --> N["الشبكة: توزيع على الرموز + «فراغ» لكل عمود"]
    N --> G["أفضل رمز لكل عمود: 5 5 _ 3 _ 3 3 _ 7"]
    G --> C["دمج المكرر وحذف الفراغ: 5337"]
```

## الشرح

**الفكرة.** الشبكة تخرج لكل عمود في المخطط توزيعًا على الحروف، مع رمز إضافي اسمه «الفراغ». لتحويل المخرج إلى نص: ندمج الرموز المتكررة المتجاورة ثم نحذف الفراغات. فـ`55_3_337_` تصير `5337`. الفراغ بين الثلاثتين هو ما يجعلهما رقمين؛ بدونه تندمجان.

**الخسارة.** طرق كثيرة جدًا تعطي النص نفسه: `5_337`، و`55_3__37`، و`_5_33_37` وغيرها. خسارة CTC تجمع احتمالات كل هذه الطرق، وتقول للشبكة: ارفع مجموعها. لا نحدد طريقًا معينًا، فالشبكة تختار المحاذاة الأنسب وحدها. وحساب المجموع على عدد هائل من الطرق يتم بكفاءة بالبرمجة الديناميكية، كما في خوارزمية المسافة بين كلمتين.

**القياس.** نقيس الأنظمة بمعدل خطأ الكلمات (WER) أو الحروف (CER): عدد الإبدالات والحذف والإضافات اللازمة لتحويل الناتج إلى النص الصحيح، مقسومًا على طول النص الصحيح. أنظمة اليوم تصل إلى أقل من 5% WER على الكلام الإنجليزي الواضح، وأعلى بكثير على اللهجات والضجيج.

**الأنظمة الحديثة.** wav2vec 2.0 يتعلم تمثيلات الكلام من ساعات كثيرة بلا نص، ثم يُضبط بـCTC على قليل من النص المكتوب. وWhisper محول مشفر-مفكك (الوحدة 10) دُرب على 680 ألف ساعة، ويولد النص رمزًا بعد رمز بدل CTC، ويدعم العربية ولغات كثيرة. تجربتنا تستعمل CTC على مهمة صغيرة يمكن تدريبها على المعالج في ثوانٍ: نغمات أزرار الهاتف.

**مهمتنا.** كل زر في لوحة الهاتف يصدر نغمتين معًا (نظام DTMF): واحدة من أربع منخفضة وواحدة من ثلاث عالية. نولد تسلسلات أزرار بأطوال وتوقفات عشوائية وضجيج قوي، ونطلب من الشبكة أن تكتب الأزرار. هذا كلام مبسط جدًا، لكنه يحمل المشكلة كاملة: صوت طويل، ونص قصير، ومحاذاة مجهولة، وأزرار مكررة متتالية.

## احسبها بيدك

الشبكة اختارت لسبعة أعمدة: `4 4 _ _ 4 1 1`. ندمج المتكرر: `4 _ 4 1`. نحذف الفراغ: `441`. والنص الصحيح `4411`. المسافة: حرف واحد محذوف، فـCER $= 1 / 4 = 25\%$. ولو اختارت `4 _ 4 1 _ 1 _` لأعطت `4411` تمامًا.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn

RATE, KEYS, BLANK = 8000, "123456789*0#", 12
LOW, HIGH = (697, 770, 852, 941), (1209, 1336, 1477)          # ترددات أزرار الهاتف

def utterance(rng, length):
    keys = "".join(rng.choice(list(KEYS), length))
    parts = []
    for key in keys:
        i, t = KEYS.index(key), np.arange(int(rng.integers(400, 1200))) / RATE
        parts += [np.zeros(int(rng.integers(160, 480))),
                  (np.sin(2 * np.pi * LOW[i // 3] * t) + np.sin(2 * np.pi * HIGH[i % 3] * t)) * rng.uniform(0.3, 1.0)]
    audio = np.concatenate(parts + [np.zeros(240)])
    return audio + rng.normal(0, 0.3, len(audio)), keys

def features(audio, window=256, hop=128):
    frames = np.lib.stride_tricks.sliding_window_view(audio, window)[::hop] * np.hanning(window)
    spec = np.log(np.abs(np.fft.rfft(frames, axis=1))[:, 10:100] ** 2 + 1e-3)       # من 312 إلى 3125 هرتز
    return torch.tensor((spec - spec.mean()) / spec.std(), dtype=torch.float32)

def greedy(logits):
    out, previous = [], None
    for symbol in logits.argmax(-1).tolist():
        if symbol != previous and symbol != BLANK:            # ادمج المكرر واحذف الفراغ
            out.append(KEYS[symbol])
        previous = symbol
    return "".join(out)

def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]

print("collapse rule: '44__411' ->", repr(greedy(torch.eye(13)[[3, 3, 12, 12, 3, 0, 0]])), "| '4_41_1_' ->", repr(greedy(torch.eye(13)[[3, 12, 3, 0, 12, 0, 12]])))
torch.manual_seed(0)
model = nn.Sequential(nn.Conv1d(90, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 13, 1))
run = lambda x: model(x.transpose(1, 2)).transpose(1, 2)
test = [utterance(np.random.default_rng(100 + i), 5) for i in range(100)]

def error_rate():
    with torch.no_grad():
        errors = sum(edit_distance(greedy(run(features(a)[None])[0]), k) for a, k in test)
    return errors / sum(len(k) for _, k in test)

print(f"untrained: character error rate above 90%: {error_rate() > 0.9}")
optimizer, ctc, rng = torch.optim.Adam(model.parameters(), 3e-3), nn.CTCLoss(blank=BLANK), np.random.default_rng(0)
for step in range(800):
    audios, texts = zip(*(utterance(rng, int(rng.integers(3, 8))) for _ in range(32)))
    feats = [features(a) for a in audios]
    lengths = torch.tensor([len(f) for f in feats])
    log_probs = run(nn.utils.rnn.pad_sequence(feats, batch_first=True)).log_softmax(-1).transpose(0, 1)
    targets = torch.tensor([KEYS.index(c) for text in texts for c in text])
    loss = ctc(log_probs, targets, lengths, torch.tensor([len(t) for t in texts]))   # لا محاذاة: الصوت والنص فقط
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
audio, keys = test[0]
print(f"one test clip: {len(audio)} samples, {len(features(audio))} columns, {len(keys)} keys")
print(f"after 800 steps: character error rate below 2%: {error_rate() < 0.02}")
print("first test clip decoded correctly:", greedy(run(features(audio)[None])[0]) == keys)
```

```text
collapse rule: '44__411' -> '441' | '4_41_1_' -> '4411'
untrained: character error rate above 90%: True
one test clip: 5849 samples, 44 columns, 5 keys
after 800 steps: character error rate below 2%: True
first test clip decoded correctly: True
```

قاعدة الدمج تعمل كما في الحساب اليدوي: بلا فراغ بين الواحدين يندمجان، ومع الفراغ يبقيان رقمين. والمقطع الواحد فيه 5,849 عينة و44 عمودًا مقابل 5 أزرار فقط، دون أن نخبر النموذج أين يقع كل زر. قبل التدريب، الخطأ يقارب الكل، وبعد 800 خطوة صار أقل من 2% رغم الضجيج والأطوال العشوائية. هذا ما تفعله CTC في أنظمة الكلام الحقيقية، لكن على مخططات بثمانين مرشحًا وملايين الأمثلة.

## أخطاء شائعة

- **نسيان رمز الفراغ.** لا يمكن تمثيل الحروف المكررة المتتالية.
- **مخرجات أقصر من النص.** CTC يحتاج عمودًا واحدًا على الأقل لكل حرف، وأكثر مع التكرار.
- **قياس الدقة بالتطابق الكامل للجملة.** استعمل WER أو CER.
- **التدريب على كلام نظيف فقط.** النموذج يفشل في الضجيج واللهجات.
- **الثقة بنص التفريغ في مجالات حساسة.** المحاضر الطبية والقانونية تحتاج مراجعة بشرية.

## تمارين

**1.** طبق قاعدة الدمج على `_ 7 7 _ 7 _ 0 0`.

<details>
<summary>الحل</summary>

`770`.

</details>

**2.** المخرج `1234` والصحيح `1334`. ما CER؟

<details>
<summary>الحل</summary>

إبدال واحد في 4 حروف: 25%.

</details>

**3.** لماذا لا نحتاج إلى معرفة توقيت كل حرف لتدريب نموذج CTC؟

<details>
<summary>الحل</summary>

لأن الخسارة تجمع احتمالات كل المحاذاات الممكنة التي تعطي النص، فتتعلم الشبكة المحاذاة وحدها.

</details>

## الخلاصة

- التعرف على الكلام: صوت طويل ونص قصير بلا محاذاة معروفة.
- CTC يضيف رمز فراغ ويجمع كل المحاذاات الممكنة في الخسارة.
- نقيس بـWER وCER.
- قسنا: الخطأ نزل من نحو 100% إلى أقل من 2% في 800 خطوة على المعالج.

## المراجع

1. Graves et al. (2006)، [Connectionist Temporal Classification](https://doi.org/10.1145/1143844.1143891)
2. Hannun (2017)، [Sequence Modeling with CTC](https://distill.pub/2017/ctc/)
3. Radford et al. (2022)، [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/13-audio/03-speech-recognition.md) · [السابق: المخطط الطيفي](../13-audio/02-spectrograms.md) · [التالي: تحويل النص إلى كلام](../13-audio/04-text-to-speech.md)
<!-- /nav -->
