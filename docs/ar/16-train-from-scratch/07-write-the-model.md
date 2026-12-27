<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/07-write-the-model.md) · [السابق: احسب الذاكرة والوقت](../16-train-from-scratch/06-estimate-memory-and-time.md) · [التالي: اكتب المدرّب](../16-train-from-scratch/08-write-the-trainer.md)
<!-- /nav -->

# اكتب المحول سطرًا سطرًا

## ماذا ستتعلم

- قراءة كل سطر في `labs/llm/model.py` وفهم سببه.
- كتابة الانتباه السببي بيدك ثم مقارنته بدالة PyTorch الجاهزة.
- اختبار النموذج قبل تدريبه: الشكل والسببية والخسارة الأولى.

## المشكلة

النموذج كله نحو مئة سطر، لكن خطأً صغيرًا في سطر واحد قد لا يظهر كخطأ برمجي. إذا رأى النموذج الرمز التالي بالخطأ صارت خسارته قريبة من الصفر وبدا ممتازًا، ثم لا يولد إلا كلامًا فارغًا. وإذا كانت التهيئة خاطئة بدأ التدريب من خسارة أعلى كثيرًا من المتوقع. لهذا نكتب النموذج ثم نختبره بثلاثة اختبارات قبل أن نصرف عليه دقيقة تدريب واحدة.

## مثال من الحياة

مُعلّق رياضي يصف مباراة مباشرة. يستطيع أن يتكلم عما حدث حتى اللحظة، لا عما سيحدث بعدها. لو سمح له أحد بمشاهدة الإعادة قبل أن يعلق لبدت توقعاته مدهشة، لكنها ليست توقعات. القناع السببي هو القاعدة التي تمنع كل موضع من رؤية ما بعده.

## الفكرة بالرسم

```mermaid
flowchart LR
    X["x (دفعة، طول، عرض)"] --> QKV["طبقة واحدة ← Q و K و V"]
    QKV --> H["تقسيم إلى رؤوس"]
    H --> S["softmax(QKᵀ/√d + قناع)"]
    S --> V["ضرب في V"]
    V --> O["ضم الرؤوس ← طبقة الخروج"]
```

## الشرح

**`Config`.** كل أرقام التصميم في مكان واحد: القاموس والسياق والعرض والطبقات والرؤوس والإسقاط. و`SIZES` يحفظ الحجمين اللذين نستخدمهما. الاستخدام `dataclass` يعطينا تحويلًا سهلًا إلى قاموس نحفظه مع نقطة الحفظ، فنعرف لاحقًا كيف نبني النموذج من جديد.

**`Attention`.** طبقة واحدة `qkv` تحسب الاستعلام والمفتاح والقيمة معًا، وهذا أسرع من ثلاث طبقات منفصلة. ثم `split` يقسم الناتج إلى ثلاثة، و`view` مع `transpose` يحول كل واحد من الشكل (دفعة، طول، عرض) إلى (دفعة، رؤوس، طول، عرض الرأس). بعدها `scaled_dot_product_attention` مع `is_causal=True` تحسب $\mathrm{softmax}(QK^\top/\sqrt{d_h})V$ مع القناع، وتختار تلقائيًا أسرع تطبيق متاح. وفي النهاية نعيد ضم الرؤوس ونمرر الناتج بطبقة الخروج.

**`Block`.** سطران فقط في `forward`: الدخل زائد الانتباه على نسخته المطبعة، ثم الناتج زائد الشبكة الأمامية على نسخته المطبعة. هذا هو تصميم Pre-LN الذي شرحناه.

**`GPT`.** جدول الرموز وجدول المواضع يُجمعان، ثم تمر النتيجة بالكتل، ثم بالتطبيع الأخير، ثم بطبقة الخروج التي تشارك جدول الرموز أوزانه. إذا أعطيناه الأهداف حسب الـCross-Entropy. نحول القيم إلى `float32` قبل الخسارة، لأن الـSoftmax على 8192 رمزًا بدقة `bfloat16` يفقد دقة ملحوظة.

**`generate`.** تأخذ آخر `context` رمز، وتحسب درجات الرمز التالي، ثم تختار. مع درجة حرارة صفر تختار الأعلى دائمًا. ومع درجة أكبر تقسم الدرجات عليها ثم تسحب عشوائيًا. و`top_k` يحذف كل الرموز عدا أفضل $k$ قبل السحب، فيمنع الكلمات الغريبة النادرة.

**الاختبارات الثلاثة.** أولًا الشكل: الخروج (دفعة، طول، قاموس). ثانيًا السببية: غيّر الرموز بعد الموضع 10، فيجب ألا تتغير مخرجات المواضع قبله أبدًا. ثالثًا الخسارة الأولى: بعد التهيئة يجب أن تكون قريبة من $\ln V$، لأن النموذج لم يتعلم شيئًا فهو يوزع الاحتمال بالتساوي تقريبًا. هذه الاختبارات في `tests/test_llm.py` وتعمل مع كل تغيير.

## احسبها بيدك

رأس واحد، ثلاثة مواضع، والدرجات $QK^\top/\sqrt{d}$ قبل القناع:

$$\begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 1 & 1 & 1 \end{bmatrix} \;\xrightarrow{\text{mask}}\; \begin{bmatrix} 1 & -\infty & -\infty \\ 0 & 1 & -\infty \\ 1 & 1 & 1 \end{bmatrix}$$

بعد الـSoftmax لكل صف: الصف الأول $[1, 0, 0]$. والثاني $[e^0, e^1]/(1+e) = [0.27, 0.73, 0]$. والثالث $[1/3, 1/3, 1/3]$. الموضع الأول يرى نفسه فقط، والأخير يرى الجميع. لاحظ أن الدرجة 3 في الصف الثاني اختفت تمامًا: كانت ستعطي الموضع الثاني معلومة من المستقبل.

## جرّبها بالكود

```python
import math
import torch
from torch.nn import functional as F
from labs.llm.model import GPT, Config

scores = torch.tensor([[1.0, 2, 0], [0, 1, 3], [1, 1, 1]])
mask = torch.ones(3, 3).tril().bool()
print(scores.masked_fill(~mask, float("-inf")).softmax(-1).round(decimals=2))

def attention_by_hand(q, k, v):
    length, width = q.shape[-2], q.shape[-1]
    s = q @ k.transpose(-2, -1) / math.sqrt(width)
    s = s.masked_fill(~torch.ones(length, length).tril().bool(), float("-inf"))
    return s.softmax(-1) @ v

torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 2, 8, 16).unbind(0)        # دفعة 2، رأسان، 8 مواضع، عرض 16
print("same as PyTorch:", torch.allclose(attention_by_hand(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6))

model = GPT(Config(vocab=1000, context=32, width=64, layers=2, heads=4)).eval()
x = torch.randint(0, 1000, (4, 32))
y = x.clone(); y[:, 10:] = torch.randint(0, 1000, (4, 22))
with torch.no_grad():
    print("shape:", tuple(model(x).shape))
    print("earlier positions unchanged:", torch.equal(model(x)[:, :10], model(y)[:, :10]))
    _, loss = model(x[:, :-1], x[:, 1:])
print(f"first loss={loss.item():.2f} ln V={math.log(1000):.2f}")
```

```text
tensor([[1.0000, 0.0000, 0.0000],
        [0.2700, 0.7300, 0.0000],
        [0.3300, 0.3300, 0.3300]])
same as PyTorch: True
shape: (4, 32, 1000)
earlier positions unchanged: True
first loss=6.92 ln V=6.91
```

كل الاختبارات نجحت: الانتباه اليدوي يطابق دالة PyTorch، والمواضع الأولى لم تتغير، والخسارة الأولى قريبة من $\ln 1000$. جرّب أن تحذف `is_causal=True` من `model.py` ثم شغّل الكود: سيفشل اختبار السببية فورًا.

## أخطاء شائعة

- **نسيان القناع السببي.** خسارة تدريب قريبة من الصفر وتوليد بلا معنى.
- **`view` قبل `transpose` بالترتيب الخطأ.** يخلط الرؤوس بالمواضع دون أي رسالة خطأ.
- **القسمة على $\sqrt{d}$ بدل $\sqrt{d_h}$.** الدرجات تصغر أكثر من اللازم والانتباه يصبح متساويًا.
- **حساب الخسارة على كل المواضع والأهداف غير مزاحة.** يتعلم النموذج نسخ الرمز الحالي.
- **التوليد بسياق أطول من `context`.** جدول المواضع لا يحتوي الموضع، فيظهر خطأ فهرسة.

## تمارين

**1.** احسب الصف الثاني من الحساب اليدوي لو لم يكن هناك قناع.

<details>
<summary>الحل</summary>

$[e^0, e^1, e^3]/(1 + e + e^3) = [0.04, 0.11, 0.84]$. أغلب الانتباه يذهب إلى المستقبل.

</details>

**2.** كانت خسارتك الأولى 25 مع قاموس 8192. ما أول شيء تفحصه؟

<details>
<summary>الحل</summary>

التهيئة. الخسارة المتوقعة نحو 9. خسارة 25 تعني أن الدرجات الأولى كبيرة جدًا، غالبًا لأن الأوزان لم تُهيأ بانحراف 0.02 أو لأن التطبيع الأخير مفقود.

</details>

**3.** لماذا نتأكد أن المواضع الأولى لم تتغير بـ`torch.equal` لا بـ`allclose`؟

<details>
<summary>الحل</summary>

لأن السببية الصحيحة تعني أن الرموز اللاحقة لا تدخل الحساب أبدًا، فالنتيجة متطابقة بايتًا ببايت. أي اختلاف ولو صغير جدًا يعني تسربًا.

</details>

## الخلاصة

- طبقة `qkv` واحدة، ورؤوس بـ`view` و`transpose`، وانتباه سببي جاهز.
- Pre-LN في الكتلة، وجدول خروج مربوط بجدول الرموز.
- اختبر الشكل والسببية والخسارة الأولى قبل أي تدريب.
- احسب الخسارة بـ`float32` حتى مع التدريب بـ`bfloat16`.

## المراجع

1. Karpathy، [nanoGPT](https://github.com/karpathy/nanoGPT)
2. PyTorch، [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
3. Radford et al. (2019)، [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
4. Dao et al. (2022)، [FlashAttention](https://arxiv.org/abs/2205.14135)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/07-write-the-model.md) · [السابق: احسب الذاكرة والوقت](../16-train-from-scratch/06-estimate-memory-and-time.md) · [التالي: اكتب المدرّب](../16-train-from-scratch/08-write-the-trainer.md)
<!-- /nav -->
