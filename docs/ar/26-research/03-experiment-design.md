<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/03-experiment-design.md) · [السابق: من الفكرة إلى سؤال بحثي](../26-research/02-research-question.md) · [التالي: إعادة النتائج](../26-research/04-reproducibility.md)
<!-- /nav -->

# تصميم التجربة وAblation

## ماذا ستتعلم

- تصميم تجربة عادلة: تغيير متغير واحد، وتثبيت الباقي، وتكرار على عدة تقسيمات أو بذور.
- دراسة الحذف (Ablation): أزل كل جزء من طريقتك وحده، لتعرف ماذا يساهم فعلًا.
- لماذا تكذب نتيجة تقسيم واحد، وكيف يكشف الحذف جزءًا يضر، بقياس.

## المشكلة

صممت «طريقة جديدة» لتصنيف الأرقام المكتوبة بخط اليد، فيها ثلاثة أجزاء: توحيد مقياس الميزات، وتكثير البيانات بإزاحة الصور بكسلًا في كل اتجاه، وتنظيم أقوى. كل جزء يبدو فكرة جيدة، والأوراق تمدح كلًا منها. شغلتها مرة، فأعطت 89%. هل هي جيدة؟ أي جزء يساعد؟ وهل كان الأساس البسيط، بلا أي من هذا، أسوأ فعلًا؟

## مثال من الحياة

طاهٍ يطور وصفة كعكة: أضاف بيضة إضافية، وغيّر نوع الطحين، وخفّض الحرارة. الكعكة أفضل. لكن لماذا؟ ربما البيضة وحدها السبب، والطحين الجديد يضر قليلًا ويكلف أكثر. ليعرف، يخبز كعكات تحذف كل تغيير وحده. ولا يحكم من كعكة واحدة: الفرن يختلف من يوم لآخر، فيخبز كل نسخة عدة مرات.

## الفكرة بالرسم

```mermaid
flowchart TB
    F["الطريقة الكاملة: توحيد + إزاحة + تنظيم"] --> A1["بلا توحيد"]
    F --> A2["بلا إزاحة"]
    F --> A3["بلا تنظيم قوي"]
    B["الأساس: لا شيء من هذا"]
    A1 --> T["كل نسخة على 10 تقسيمات: متوسط وانحراف"]
    A2 --> T
    A3 --> T
    B --> T
    F --> T
```

## الشرح

**تغيير واحد في كل مرة.** لكي تعرف أثر شيء، قارن نسختين لا تختلفان إلا فيه. إذا غيرت شيئين معًا، لا تعرف أيهما السبب. ودراسة الحذف تطبق هذا على طريقتك: النسخة الكاملة، ثم نسخة لكل جزء محذوف، ومعها الأساس. الجزء الذي لا يضر حذفه لا يستحق مكانه، والجزء الذي يحسن حذفه يضر. والأوراق الجيدة تنشر جدول الحذف دائمًا.

**التكرار.** نتيجة تقسيم واحد للبيانات (أو بذرة واحدة) فيها حظ. تقسيم آخر قد يعطي ترتيبًا مختلفًا للنسخ. لذلك نكرر على عدة تقسيمات أو بذور، ونعرض المتوسط والانحراف. والمقارنة المزدوجة (النسختان على التقسيمات نفسها) أقوى، لأن صعوبة التقسيم تُلغى من الفرق. وخطأ شائع خطير: تجربة بذور كثيرة ونشر أفضلها فقط («يانصيب البذور»).

**الأجزاء لا تعمل وحدها.** الأثر يعتمد على السياق. تكثير البيانات بالإزاحة ممتاز للشبكات الالتفافية (الوحدة 06)، لأنها ترى الأنماط أينما كانت في الصورة. لكن النموذج الخطي يعطي كل بكسل وزنًا ثابتًا في مكانه، فالصورة المزاحة تبدو له رقمًا مختلفًا، وتكثيرها يشوش عليه. «فكرة جيدة في الأوراق» ليست دليلًا؛ القياس على نموذجك وبياناتك هو الدليل.

## احسبها بيدك

نسختان على 4 تقسيمات: أ = [0.90, 0.92, 0.88, 0.94]، وب = [0.91, 0.93, 0.89, 0.93]. المتوسطان 0.910 و0.915. الفروق ب − أ = [+0.01, +0.01, +0.01, −0.01]: ب أفضل في 3 من 4. لكن انحراف أ نحو 0.022 وب نحو 0.017، أكبر بكثير من فرق المتوسطين 0.005. لو نظرت إلى التقسيم الرابع وحده، لقلت أ أفضل. والفروق المزدوجة أقل تشتتًا بكثير من النتائج نفسها، لأن صعوبة كل تقسيم تلغى.

## جرّبها بالكود

```python
import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
digits = load_digits()

def shift(images, dr, dc):
    padded = np.pad(images.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
    return padded[:, 1 - dr:9 - dr, 1 - dc:9 - dc].reshape(-1, 64)   # إزاحة بكسل بلا التفاف

def run(scale, augment, strong, split):
    x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, train_size=300,
                                                        random_state=split, stratify=digits.target)
    if augment:
        x_train = np.vstack([x_train] + [shift(x_train, dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))])
        y_train = np.tile(y_train, 5)
    if scale:
        scaler = StandardScaler().fit(x_train)
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    model = LogisticRegression(alpha=20.0 if strong else 1.0, max_iter=3000).fit(x_train, y_train)
    return model.score(x_test, y_test)

versions = {"full method": (1, 1, 1), "  without scaling": (0, 1, 1), "  without shifting": (1, 0, 1),
            "  without strong regularisation": (1, 1, 0), "baseline (none)": (0, 0, 0)}
splits = range(10)                                                    # كل نسخة على التقسيمات العشرة نفسها
results = {name: np.array([run(*parts, split) for split in splits]) for name, parts in versions.items()}
for name, scores in results.items():
    print(f"{name:32} mean {scores.mean():.2f} ± {scores.std():.2f}")

gap = results["  without shifting"] - results["full method"]
print(f"\nremoving the shift helps on {np.sum(gap > 0)} of 10 splits, by {gap.mean():.2f} on average")
print("full method beats the baseline:", results["full method"].mean() > results["baseline (none)"].mean())
best_single = max(splits, key=lambda s: results["full method"][s] - results["baseline (none)"][s])
print(f"seed lottery: on its luckiest split the full method still trails the baseline by "
      f"{results['baseline (none)'][best_single] - results['full method'][best_single]:.2f}")
```

```text
full method                      mean 0.90 ± 0.01
  without scaling                mean 0.86 ± 0.01
  without shifting               mean 0.93 ± 0.01
  without strong regularisation  mean 0.87 ± 0.01
baseline (none)                  mean 0.94 ± 0.01

removing the shift helps on 10 of 10 splits, by 0.03 on average
full method beats the baseline: False
seed lottery: on its luckiest split the full method still trails the baseline by 0.02
```

الطريقة الكاملة، بأجزائها الثلاثة «الجيدة»، أسوأ من الأساس البسيط. ودراسة الحذف كشفت السبب: حذف الإزاحة يرفع الدقة كثيرًا، وفي كل التقسيمات العشرة. الإزاحة، الممتازة للشبكات الالتفافية، تشوش على النموذج الخطي. ولاحظ أن الانحراف بين التقسيمات نحو نقطة كاملة، فمقارنة نسختين متقاربتين من تقسيم واحد لا تعني شيئًا. وحتى لو جربنا «يانصيب البذور» واخترنا أفضل تقسيم للطريقة، لما تفوقت على الأساس: الأثر هنا أكبر من الحظ، وفي الاتجاه الخاطئ. هذه نتيجة سلبية صادقة، وتستحق أن تُنشر بقدر النتائج الإيجابية.

## أخطاء شائعة

- **تغيير أشياء كثيرة معًا.** لا تعرف أيها السبب.
- **تشغيل واحد.** الحظ يقرر الترتيب.
- **نشر أفضل بذرة.** «يانصيب البذور» يضخم النتيجة.
- **غياب الأساس البسيط.** قد يكون أفضل من طريقتك.
- **الثقة بأن جزءًا يعمل لأنه نجح في سياق آخر.** قِسه في سياقك.

## تمارين

**1.** طريقة من 4 أجزاء. كم نسخة في دراسة حذف كاملة (كل جزء وحده، مع الكاملة والأساس)؟

<details>
<summary>الحل</summary>

4 نسخ محذوفة + الكاملة + الأساس = 6.

</details>

**2.** لماذا نشغل كل النسخ على التقسيمات نفسها؟

<details>
<summary>الحل</summary>

كي تكون المقارنة مزدوجة: صعوبة كل تقسيم تؤثر في كل النسخ بالقدر نفسه، فتُلغى من الفرق.

</details>

**3.** حذف جزء لم يغير الدقة. ماذا تفعل به؟

<details>
<summary>الحل</summary>

احذفه من الطريقة، إلا إن كانت له فائدة أخرى مقيسة (سرعة، متانة)؛ كل جزء بلا أثر تعقيد بلا مقابل.

</details>

## الخلاصة

- غيّر متغيرًا واحدًا، وكرر على تقسيمات أو بذور، واعرض الانحراف.
- دراسة الحذف: أزل كل جزء وحده، وقارن بالأساس.
- قسنا: الطريقة الكاملة خسرت أمام الأساس، والحذف كشف أن الإزاحة هي السبب في كل التقسيمات.

## المراجع

1. Melis, Dyer & Blunsom (2017)، [On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589)
2. Bouthillier et al. (2021)، [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098)
3. Picard (2021)، [Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision](https://arxiv.org/abs/2109.08203)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/03-experiment-design.md) · [السابق: من الفكرة إلى سؤال بحثي](../26-research/02-research-question.md) · [التالي: إعادة النتائج](../26-research/04-reproducibility.md)
<!-- /nav -->
