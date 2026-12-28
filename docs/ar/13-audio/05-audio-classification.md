<!-- nav -->
[الفهرس](README.md) · [English](../../en/13-audio/05-audio-classification.md) · [السابق: تحويل النص إلى كلام](../13-audio/04-text-to-speech.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# تصنيف الأصوات

## ماذا ستتعلم

- تصنيف الأصوات: من صافرة إذاعة الإنذار إلى نوع الطائر.
- طريقتان: خصائص يدوية مع نموذج بسيط، أو شبكة التفافية على المخطط الطيفي.
- لماذا يفشل المصنف في الضجيج، وكيف تصلحه زيادة البيانات بالضجيج.

## المشكلة

كثير من تطبيقات الصوت ليست كلامًا: كشف زجاج يتكسر في نظام أمني، وتمييز صوت سعال في تطبيق صحي، وتصنيف أنواع الطيور، والتعرف على عطل محرك من صوته. المطلوب تحويل مقطع صوتي إلى فئة. والصعوبة الحقيقية ليست المختبر الهادئ، بل العالم الحقيقي: ضجيج الشارع والريح وميكروفونات رخيصة.

## مثال من الحياة

طبيب يتدرب على سماع القلب في غرفة هادئة فقط، ثم يعمل في قسم طوارئ صاخب: يفوته ما كان يسمعه بسهولة. لو تدرب على الاستماع في ظروف متنوعة، لتعلم تمييز صوت القلب مهما كان حوله. هذا بالضبط ما سنقيسه.

## الفكرة بالرسم

```mermaid
flowchart LR
    A["مقطع ثانية واحدة"] --> M["مخطط ميل لوغاريتمي: 30 × 32"]
    M --> S["متوسط وانحراف كل مرشح → انحدار لوجستي"]
    M --> C["شبكة التفافية على المخطط كصورة"]
    S --> Y["الفئة"]
    C --> Y
```

## الشرح

**الخصائص.** الطريقة الكلاسيكية: نحسب المخطط الطيفي بمقياس ميل، ثم نلخصه بأرقام قليلة، مثل متوسط كل مرشح وانحرافه عبر الزمن، ونعطيها لنموذج بسيط. سريع، ويعمل جيدًا حين تختلف الفئات في «لونها» الطيفي العام.

**الشبكات الالتفافية.** المخطط صورة، فنمرره إلى شبكة التفافية كما في الوحدة 08. تتعلم الشبكة أنماطًا محلية في الزمن والتردد: خطًا أفقيًا لنغمة ثابتة، وخطًا مائلًا لنغمة صاعدة، وبقعة عريضة لضجيج. على مجموعات كبيرة مثل AudioSet (أكثر من مليوني مقطع من يوتيوب في 527 فئة)، الشبكات والمحولات تتفوق بوضوح على الخصائص اليدوية.

**اختلاف التوزيع.** النموذج يتعلم من البيانات التي رآها فقط. إذا كانت كل أمثلة التدريب نظيفة، فهو لم يرَ قط كيف يبدو الضجيج على المخطط، وقد يفسر أي ضجيج كفئة «الهسهسة» مثلًا. هذه مشكلة «اختلاف التوزيع» التي رأيناها في الوحدة 18، والصوت أكثر المجالات تعرضًا لها.

**زيادة البيانات.** الحل الأبسط والأقوى: نضيف ضجيجًا بمستويات عشوائية إلى أمثلة التدريب، فيتعلم النموذج الفئات «تحت» الضجيج. وطرق أخرى: تغيير السرعة وطبقة الصوت قليلًا، وخلط مقطعين، و«SpecAugment» الذي يخفي شرائط عشوائية من الزمن والتردد في المخطط. ونقيس شدة الضجيج بنسبة الإشارة إلى الضجيج (SNR) بالديسيبل: 0 ديسيبل تعني أن الضجيج بقوة الصوت نفسه.

## احسبها بيدك

SNR بالديسيبل $= 20 \log_{10}(\sigma_s / \sigma_n)$. إشارة بانحراف 1 وضجيج بانحراف 0.316: $20 \log_{10}(3.16) = 10$ ديسيبل. ضجيج بانحراف 1: صفر ديسيبل. ضجيج بانحراف 3.16: $-10$ ديسيبل، والضجيج أقوى من الإشارة بعشر مرات في القدرة. لصنع ضجيج بـSNR معين: $\sigma_n = \sigma_s / 10^{\text{SNR}/20}$.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

RATE, CLASSES = 8000, ("whistle", "buzz", "hiss", "siren")

def sound(kind, rng):
    t, f = np.arange(RATE) / RATE, rng.uniform(300, 1500)
    if kind == 0:
        x = np.sin(2 * np.pi * f * t)                                       # صافرة: نغمة ثابتة
    elif kind == 1:
        x = np.sign(np.sin(2 * np.pi * rng.uniform(80, 250) * t))           # طنين: موجة مربعة منخفضة
    elif kind == 2:
        x = rng.normal(0, 1, RATE)                                          # هسهسة: ضجيج
    else:
        rate = rng.uniform(0.5, 3)
        x = np.sin(2 * np.pi * (f * t + 300 / (2 * np.pi * rate) * np.sin(2 * np.pi * rate * t)))   # صفارة إنذار تتأرجح
    return x / x.std() * rng.uniform(0.2, 1)

def mel_filters(n_fft=512, n_mels=32):
    mel, inverse = lambda f: 2595 * np.log10(1 + f / 700), lambda m: 700 * (10 ** (m / 2595) - 1)
    bins = np.floor((n_fft + 1) * inverse(np.linspace(0, mel(RATE / 2), n_mels + 2)) / RATE).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i:i + 3]
        bank[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        bank[i, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return bank

BANK = mel_filters()
def log_mel(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::256] * np.hanning(512)
    return np.log(np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ BANK.T + 1e-6).astype(np.float32)

def dataset(n, seed, snr=None):
    rng = np.random.default_rng(seed)
    labels, clips = rng.integers(0, 4, n), []
    for kind in labels:
        x = sound(kind, rng)
        level = snr if snr is not None else rng.uniform(-5, 15)              # بلا قيمة محددة: ضجيج عشوائي (زيادة بيانات)
        clips.append(log_mel(x + rng.normal(0, x.std() / 10 ** (level / 20), RATE)))
    return np.stack(clips), labels

summary = lambda X: np.concatenate([X.mean(1), X.std(1)], 1)
def train_both(X, y):
    logistic = LogisticRegression(max_iter=3000).fit(summary(X), y)
    torch.manual_seed(0)
    cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))
    optimizer = torch.optim.Adam(cnn.parameters(), 3e-3)
    images, targets = torch.tensor((X - X.mean()) / X.std())[:, None], torch.tensor(y)
    for epoch in range(15):
        for batch in torch.randperm(len(y)).split(64):
            loss = nn.functional.cross_entropy(cnn(images[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    def accuracy(Xs, ys):
        with torch.no_grad():
            cnn_pred = cnn(torch.tensor((Xs - X.mean()) / X.std())[:, None]).argmax(1).numpy()
        return (logistic.predict(summary(Xs)) == ys).mean(), (cnn_pred == ys).mean()
    return accuracy

clean_X, clean_y = dataset(800, 0, snr=10)
print("spectrogram per clip (moments x mel filters):", clean_X.shape[1:])
tests = {snr: dataset(400, 51 + snr, snr) for snr in (10, 0, -10)}
for name, accuracy in (("trained at 10 dB only", train_both(clean_X, clean_y)), ("trained with random noise", train_both(*dataset(800, 7)))):
    for snr, (Xs, ys) in tests.items():
        logistic, cnn = accuracy(Xs, ys)
        print(f"{name:26} test at {snr:3} dB: logistic over 90%: {logistic > 0.9!s:5}  CNN over 90%: {cnn > 0.9!s:5}  both under 60%: {max(logistic, cnn) < 0.6}")
```

```text
spectrogram per clip (moments x mel filters): (30, 32)
trained at 10 dB only      test at  10 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained at 10 dB only      test at   0 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
trained at 10 dB only      test at -10 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
trained with random noise  test at  10 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained with random noise  test at   0 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained with random noise  test at -10 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
```

الفئات الأربع سهلة في ضجيج خفيف: النموذجان يتجاوزان 90%. لكن النموذجين المدربين على 10 ديسيبل فقط ينهاران عند صفر ديسيبل إلى أقل من 60%، والتخمين العشوائي يعطي 25%، رغم أن الأصوات نفسها لم تتغير. وبعد التدريب بضجيج عشوائي بين $-5$ و15 ديسيبل، يتجاوز الاثنان 90% عند صفر ديسيبل. وعند $-10$ ديسيبل، أي خارج مدى الضجيج الذي تدربا عليه، يفشلان مرة أخرى: الزيادة تغطي ما رآه النموذج فقط، فاختر مداها حسب الظروف الحقيقية المتوقعة.

## أخطاء شائعة

- **التدريب على تسجيلات نظيفة فقط.** انهيار في الظروف الحقيقية، كما قسنا.
- **تقسيم مقاطع من التسجيل نفسه بين التدريب والاختبار.** النموذج يتعرف على التسجيل لا على الفئة.
- **تطبيع الاختبار بإحصاءات الاختبار نفسه.** استعمل إحصاءات التدريب.
- **مقاطع بأطوال مختلفة دون معالجة.** قص أو ضع حشوًا أو استعمل تجميعًا على الزمن.
- **الاعتماد على الدقة الكلية مع فئات غير متوازنة.** صوت الإنذار نادر؛ قس الاستدعاء لكل فئة.

## تمارين

**1.** إشارة بانحراف 2. ما انحراف الضجيج لـSNR يساوي 20 ديسيبل؟

<details>
<summary>الحل</summary>

$2 / 10^{20/20} = 2 / 10 = 0.2$.

</details>

**2.** لماذا انهار المصنف المدرب على 10 ديسيبل عند صفر ديسيبل؟

<details>
<summary>الحل</summary>

لأن الضجيج الأقوى غير شكل المخطط إلى شيء لم يره في التدريب، فاختلف التوزيع.

</details>

**3.** اذكر طريقتين لزيادة بيانات الصوت غير إضافة الضجيج.

<details>
<summary>الحل</summary>

تغيير السرعة أو طبقة الصوت قليلًا، وSpecAugment الذي يخفي شرائط من الزمن والتردد.

</details>

## الخلاصة

- تصنيف الصوت: مخطط ميل، ثم خصائص ونموذج بسيط أو شبكة التفافية.
- النماذج تنهار حين يختلف الضجيج عما تدربت عليه.
- زيادة البيانات بالضجيج أصلحت الانهيار عند صفر ديسيبل في قياسنا.
- لا تغطي الزيادة إلا المدى الذي شمله التدريب.

## المراجع

1. Hershey et al. (2016)، [CNN Architectures for Large-Scale Audio Classification](https://arxiv.org/abs/1609.09430)
2. Gemmeke et al. (2017)، [Audio Set: An ontology and human-labeled dataset for audio events](https://research.google/pubs/audio-set-an-ontology-and-human-labeled-dataset-for-audio-events/)
3. Piczak (2015)، [ESC: Dataset for Environmental Sound Classification](https://doi.org/10.1145/2733373.2806390)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/13-audio/05-audio-classification.md) · [السابق: تحويل النص إلى كلام](../13-audio/04-text-to-speech.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
