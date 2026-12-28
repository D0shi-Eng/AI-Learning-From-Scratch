<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/05-jepa.md) · [السابق: نماذج العالم](../25-robotics-and-world-models/04-world-models.md) · [التالي: كيف تقرأ ورقة علمية؟](../26-research/01-reading-papers.md)
<!-- /nav -->

# JEPA

## ماذا ستتعلم

- الفرق بين نموذج يتنبأ بكل التفاصيل (توليدي) ونموذج يتنبأ بالتمثيل فقط (JEPA).
- لماذا التنبؤ في فضاء التمثيل يتجاهل التفاصيل التي لا يمكن التنبؤ بها.
- مشكلة الانهيار، وكيف يمنعها مشفر الهدف ذو المتوسط المتحرك (EMA)، بقياس.

## المشكلة

تريد نموذجًا يفهم العالم من الفيديو: أن الكرة المرمية تسقط، وأن السيارة لا تخترق الجدار. فكرة مباشرة: درّبه على التنبؤ بالإطار التالي، بكسلًا بكسلًا. لكن الإطار التالي فيه تفاصيل لا يمكن التنبؤ بها: حركة أوراق الشجر، وتموج الماء، والضجيج. النموذج سيبذل معظم جهده في محاولة التنبؤ بهذه التفاصيل المستحيلة، بدل تعلم ما يهم. هل يمكن أن نتنبأ «بالمعنى» فقط، دون البكسلات؟

## مثال من الحياة

تشاهد مباراة كرة قدم، ثم تُغمض عينيك ثانية. تتوقع: «الكرة ستصل إلى المهاجم، وسيسدد». لا تتوقع لون كل شعرة في العشب، ولا شكل كل قطرة عرق. عقلك يتنبأ بالأحداث المهمة بلغة مختصرة، ويتجاهل التفاصيل. هذا ما يحاول JEPA فعله: التنبؤ في «لغة» مختصرة يتعلمها بنفسه، لا في البكسلات.

## الفكرة بالرسم

```mermaid
flowchart LR
    X["المنظر أ: إشارة + نسيج"] --> E["المشفر"]
    E --> P["المتنبئ"]
    Y["المنظر ب: الإشارة نفسها + نسيج آخر"] --> T["مشفر الهدف (EMA، بلا تدرج)"]
    P --> L(("الخسارة في فضاء التمثيل"))
    T --> L
```

## الشرح

**التوليدي مقابل التضمين المشترك.** النموذج التوليدي (كالمشفر الذاتي، أو متنبئ البكسلات) يُعاقب على كل خطأ في كل بكسل. إذا كانت التفاصيل كثيرة التباين، تهيمن على الخسارة، فيصرف النموذج سعته عليها. وJEPA («معمارية التنبؤ بالتضمين المشترك») تشفر المنظرين إلى تمثيلين، ثم تتنبأ بتمثيل المنظر الثاني من تمثيل الأول. والتفاصيل التي تختلف بين المنظرين بلا نمط لا يمكن التنبؤ بها، فأفضل ما يفعله المشفر أن يتجاهلها، ويحتفظ بما هو مشترك ويمكن التنبؤ به.

**الانهيار.** لكن هناك حل غشاش: المشفر يعطي الرقم نفسه لكل مدخل. حينها التنبؤ مثالي والخسارة صفر، والتمثيل لا يحمل أي معلومة. هذا «الانهيار»، وهو المشكلة المركزية في التعلم بالتضمين المشترك. يحدث تلقائيًا إذا دربنا المشفرين معًا بلا قيود.

**منع الانهيار.** طريقة I-JEPA وBYOL: مشفر الهدف لا يتدرب بالتدرج، بل يتبع المشفر الأساسي ببطء، بمتوسط متحرك أسي لأوزانه (EMA): $\theta_t \leftarrow m\,\theta_t + (1 - m)\,\theta$. ونوقف التدرج عبره. هذا اللاتماثل، مع المتنبئ، يمنع الحل الغشاش عمليًا، وإن كان فهمه النظري ما زال يُدرس. وطريقة أخرى (VICReg) تضيف حدًا صريحًا يجبر التمثيلات على التباين. ويان لوكون يقترح JEPA أساسًا لنماذج عالم تتعلم من الفيديو كما يتعلم الأطفال.

## احسبها بيدك

مدخل من بُعدين: إشارة تباينها 1، ونسيج تباينه 9 (انحراف 3). مشفر ذاتي مضغوط إلى رقم واحد يجب أن يختار ماذا يحفظ. لو حفظ الإشارة، بقي خطأ إعادة البناء 9 (النسيج كله). ولو حفظ النسيج، بقي الخطأ 1. فيختار النسيج: خطؤه أصغر، رغم أنه بلا معنى للمهمة. أما JEPA، والنسيج يختلف بين المنظرين، فلا تستطيع التنبؤ به أصلًا، فتحفظ الإشارة.

## جرّبها بالكود

```python
import copy
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
rng = np.random.default_rng(0)
N = 3000
labels = rng.integers(0, 4, N)                                       # 4 فئات خفية: ما يهم فعلًا
signal = rng.normal(0, 1, (4, 4))[labels] + rng.normal(0, 0.3, (N, 4))
mix = np.linalg.qr(rng.normal(size=(32, 32)))[0]                     # دوران يخلط الإشارة بالنسيج في كل الأبعاد

def view():
    texture = rng.normal(0, 3, (N, 28))                              # نسيج كبير التباين، مختلف في كل منظر
    return torch.tensor(np.column_stack([signal, texture]) @ mix, dtype=torch.float32)

view_a, view_b = view(), view()
encoder = lambda: nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4))   # تمثيل من 4 أرقام فقط

def probe(z):
    """هل يحمل التمثيل الفئة؟ مصنف خطي على 2000 وتقييم على 1000"""
    z = z.detach().numpy()
    return LogisticRegression(max_iter=2000).fit(z[:2000], labels[:2000]).score(z[2000:], labels[2000:])

def autoencoder(steps=300):
    torch.manual_seed(0)
    enc, dec = encoder(), nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 32))
    optimiser = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-2)
    for _ in range(steps):
        optimiser.zero_grad()
        ((dec(enc(view_a)) - view_a) ** 2).mean().backward()         # أعد بناء كل التفاصيل
        optimiser.step()
    return enc(view_a)

def jepa(use_ema, steps=600, momentum=0.9):
    torch.manual_seed(0)
    enc = encoder()
    predictor = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 4))
    target = copy.deepcopy(enc)
    optimiser = torch.optim.Adam([*enc.parameters(), *predictor.parameters()], 3e-3)
    for _ in range(steps):
        optimiser.zero_grad()
        goal = target(view_b).detach() if use_ema else enc(view_b)    # EMA: الهدف بلا تدرج
        ((predictor(enc(view_a)) - goal) ** 2).mean().backward()      # الخسارة في فضاء التمثيل، لا البكسلات
        optimiser.step()
        if use_ema:
            with torch.no_grad():
                for t, e in zip(target.parameters(), enc.parameters()):
                    t.mul_(momentum).add_((1 - momentum) * e)          # الهدف يتبع المشفر ببطء
    return enc(view_a)

results = {"autoencoder": autoencoder(), "JEPA, no EMA": jepa(False), "JEPA with EMA target": jepa(True)}
scores = {name: probe(z) for name, z in results.items()}
spread = {name: z.std(0).mean().item() for name, z in results.items()}
# أحكام لا أرقام دقيقة: التدريب يختلف قليلًا بين الأجهزة
print("chance with 4 classes: 0.25")
print("autoencoder keeps the texture, class near chance (below 0.35):", scores["autoencoder"] < 0.35)
print("JEPA without EMA collapsed (representation spread below 0.05):", spread["JEPA, no EMA"] < 0.05)
print("JEPA with EMA did not collapse (spread above 0.5):", spread["JEPA with EMA target"] > 0.5)
print("JEPA with EMA keeps the class (above 0.6):", scores["JEPA with EMA target"] > 0.6)
```

```text
chance with 4 classes: 0.25
autoencoder keeps the texture, class near chance (below 0.35): True
JEPA without EMA collapsed (representation spread below 0.05): True
JEPA with EMA did not collapse (spread above 0.5): True
JEPA with EMA keeps the class (above 0.6): True
```

النتائج تطابق الحساب اليدوي. المشفر الذاتي، المضغوط إلى 4 أرقام، حفظ النسيج الكبير التباين، فلم يعرف المصنف منه الفئة إلا بقدر قريب من الصدفة. وJEPA بلا EMA انهار: تمثيله شبه ثابت لكل المدخلات، والخسارة صغيرة بلا معنى. أما JEPA مع مشفر هدف بمتوسط متحرك فلم ينهر، وتمثيله حمل الفئة جيدًا (نحو 0.76 في تشغيلنا، مقابل نحو 0.28 للمشفر الذاتي)، لأن النسيج يختلف بين المنظرين فلا يمكن التنبؤ به، فتجاهله المشفر. الفكرة نفسها، على صور وفيديو حقيقية، هي ما يفعله I-JEPA وV-JEPA.

## أخطاء شائعة

- **تدريب المشفرين معًا بلا قيد.** انهيار مضمون تقريبًا.
- **الحكم على التمثيل بالخسارة.** خسارة صفر قد تعني انهيارًا؛ قس التباين واختبارًا خطيًا.
- **منظران متطابقان.** لا شيء يجبر المشفر على تجاهل التفاصيل.
- **إعادة بناء البكسلات لفهم المعنى.** التفاصيل الكبيرة التباين تهيمن.
- **زخم EMA غير مناسب.** قريب جدًا من 1 يبطئ التعلم، وبعيد عنه يقترب من الانهيار.

## تمارين

**1.** زخم EMA = 0.9، ووزن الهدف 1.0، ووزن المشفر 0. ما وزن الهدف بعد خطوة؟

<details>
<summary>الحل</summary>

$0.9 \times 1.0 + 0.1 \times 0 = 0.9$.

</details>

**2.** لماذا الخسارة الصفرية في JEPA ليست علامة نجاح بالضرورة؟

<details>
<summary>الحل</summary>

لأن المشفر المنهار (يخرج قيمة ثابتة) يعطي تنبؤًا مثاليًا بلا أي معلومة.

</details>

**3.** في مثال الفيديو، ما الذي يقابل «النسيج» وما الذي يقابل «الإشارة»؟

<details>
<summary>الحل</summary>

النسيج: تفاصيل لا يمكن التنبؤ بها كحركة الأوراق والضجيج؛ والإشارة: ما يمكن التنبؤ به ويهم، كمسار الكرة وموقع الأجسام.

</details>

## الخلاصة

- التوليدي يتنبأ بكل التفاصيل، وJEPA يتنبأ بالتمثيل.
- JEPA يتجاهل ما لا يمكن التنبؤ به، فيحفظ المعنى.
- الانهيار خطر مركزي؛ مشفر الهدف بـEMA يمنعه.
- قسنا: المشفر الذاتي حفظ النسيج، وJEPA بلا EMA انهار، ومع EMA حفظ الفئة.

## المراجع

1. LeCun (2022)، [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)
2. Assran et al. (2023)، [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
3. Grill et al. (2020)، [Bootstrap your own latent: A new approach to self-supervised Learning](https://arxiv.org/abs/2006.07733)
4. Bardes, Ponce & LeCun (2021)، [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/05-jepa.md) · [السابق: نماذج العالم](../25-robotics-and-world-models/04-world-models.md) · [التالي: كيف تقرأ ورقة علمية؟](../26-research/01-reading-papers.md)
<!-- /nav -->
