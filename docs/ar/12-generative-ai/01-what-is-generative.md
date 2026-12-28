<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/01-what-is-generative.md) · [السابق: كيف تختار نموذجًا؟](../11-llms/10-choosing-a-model.md) · [التالي: Autoencoders وVAE](../12-generative-ai/02-autoencoders.md)
<!-- /nav -->

# ما معنى التوليد؟

## ماذا ستتعلم

- الفرق بين النموذج التمييزي (يصنف) والنموذج التوليدي (يصنع).
- التوليد يعني تعلم توزيع البيانات ثم أخذ عينات منه.
- مثال كامل: نموذج توليدي بسيط يصنف الأرقام ويرسمها.

## المشكلة

كل ما بنيناه حتى الوحدة 08 تقريبًا كان يجيب عن سؤال «ما هذا؟»: هل الصورة قطة؟ ما الرقم المكتوب؟ لكن ChatGPT وMidjourney يجيبان عن سؤال مختلف: «اصنع شيئًا جديدًا يشبه ما رأيت». لتصنع صورة رقم 3 جديدة، لا يكفي أن تعرف الفرق بين 3 و8؛ يجب أن تعرف كيف يبدو الرقم 3 بكل تفاصيله وتنوعه.

## مثال من الحياة

ناقد فني يميز لوحات فان غوخ من غيرها بنظرة: يكفيه أن يلاحظ ضربات الفرشاة. لكن رسام يقلد فان غوخ يجب أن يعرف كل شيء: الألوان، والتكوين، والمواضيع، والضربات. التمييز يحتاج معرفة الحدود بين الفئات، والتوليد يحتاج معرفة كل فئة من الداخل.

## الفكرة بالرسم

```mermaid
flowchart LR
    subgraph D["تمييزي: P(y ∣ x)"]
        X1["صورة"] --> Y1["«هذا 3»"]
    end
    subgraph G["توليدي: P(x) أو P(x ∣ y)"]
        Y2["«ارسم 3»"] --> X2["صورة جديدة"]
    end
```

## الشرح

**التوزيع.** تخيل كل الصور الممكنة بحجم 8×8: عددها هائل، وأغلبها ضجيج. الصور التي تشبه أرقامًا مكتوبة جزء صغير جدًا منها. النموذج التوليدي يتعلم «أين» يقع هذا الجزء: يعطي احتمالًا عاليًا للصور التي تشبه الأرقام ومنخفضًا لغيرها، ثم يأخذ عينات من المناطق عالية الاحتمال.

**تمييزي مقابل توليدي.** الانحدار اللوجستي في الوحدة 05 نموذج تمييزي: يتعلم $P(y \mid x)$ مباشرة. أما «بايز الساذج» فتوليدي: يتعلم لكل فئة $P(x \mid y)$، أي كيف تبدو صور تلك الفئة، ثم يصنف بقاعدة بايز. وبما أنه يعرف $P(x \mid y)$، يستطيع أن يرسم صورًا جديدة من كل فئة. التمييزي غالبًا أدق في التصنيف، لأنه يركز على الحدود فقط.

**الصعوبة.** بايز الساذج يفترض أن كل بكسل مستقل عن الآخرين. هذا خاطئ: البكسلات المتجاورة في خط القلم مرتبطة. لذلك عيناته ضبابية ومبعثرة. كل تاريخ النماذج التوليدية محاولة لتمثيل هذه الارتباطات المعقدة: المشفرات التلقائية، وGAN، ونماذج الانتشار، والمحولات التي تولد رمزًا بعد رمز. سنمر عليها في دروس هذه الوحدة.

**كيف نقيس التوليد؟** أصعب من قياس التصنيف، لأنه لا يوجد «جواب صحيح» واحد. نسأل: هل تشبه العينات البيانات الحقيقية؟ وهل هي متنوعة أم تكرر الشيء نفسه؟ وهل هي جديدة أم نسخ من التدريب؟ في هذه الوحدة نستعمل مقاييس بسيطة: مصنف يحكم على العينات، والمسافة إلى أقرب صورة حقيقية.

## احسبها بيدك

صورة من 4 بكسلات، كل بكسل أبيض أو أسود: $2^4 = 16$ صورة ممكنة. بحجم 8×8: $2^{64} \approx 1.8 \times 10^{19}$ صورة. ولو كان لكل بكسل 17 درجة رمادية كما في بياناتنا: $17^{64} \approx 5.6 \times 10^{78}$، قريب من عدد الذرات في الكون المرئي. لا يمكن عد الاحتمالات؛ يجب تعلم بنيتها.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.3, random_state=0)
generative = GaussianNB().fit(X_train, y_train)
discriminative = LogisticRegression(max_iter=3000).fit(X_train, y_train)
print(f"accuracy: generative (naive Bayes) {generative.score(X_test, y_test):.2f}, discriminative (logistic) {discriminative.score(X_test, y_test):.2f}")

def show(image):
    for row in image.reshape(8, 8):
        print("   " + "".join(" .:-=+*#@"[int(np.clip(v, 0, 1) * 8.99)] for v in row))

mean, variance = generative.theta_[3], generative.var_[3]           # ما تعلمه النموذج عن الرقم 3
print("the average 3 it learned:")
show(mean)
rng = np.random.default_rng(0)
sample = rng.normal(mean, np.sqrt(variance))                         # كل بكسل يُسحب وحده
print("a new 3 sampled pixel by pixel:")
show(sample)
print("a real 3 from the data:")
show(X_train[y_train == 3][0])
print("the logistic model judges the sample a 3:", discriminative.predict([np.clip(sample, 0, 1)])[0] == 3)
print(f"possible 8x8 images with 17 grey levels: {17.0 ** 64:.1e}")
```

```text
accuracy: generative (naive Bayes) 0.82, discriminative (logistic) 0.96
the average 3 it learned:
     =@@=
    :#=**
    ...*+
      +@-
      -**.
       :*-
     =-=#-
     +@#=
a new 3 sampled pixel by pixel:
     *@#+.
     ++.*
     :=*@
      :#-
      =++:
    .-.-*#
    :+ =@
     :##.-
a real 3 from the data:
     -@*
     @*@=
     .+@-
      #@@
      .:#=
    :#  +@
    :@--##
     -@@@:
the logistic model judges the sample a 3: True
possible 8x8 images with 17 grey levels: 5.6e+78
```

النموذج التوليدي أضعف في التصنيف من التمييزي بوضوح، لكنه يستطيع ما لا يستطيعه الآخر: يرسم. المتوسط الذي تعلمه للرقم 3 واضح، لكن العينة الجديدة مبعثرة، لأن كل بكسل سُحب مستقلًا عن جيرانه، فلا شيء يربط النقاط في خط واحد. ومع ذلك يتعرف عليها المصنف التمييزي كرقم 3. الدروس التالية تبني نماذج تتعلم الارتباط بين البكسلات.

## أخطاء شائعة

- **ظن أن النموذج التوليدي يحفظ الصور وينسخها.** المطلوب عينات جديدة؛ النسخ علامة فشل.
- **قياس التوليد بخسارة التدريب وحدها.** انظر إلى العينات وقس تنوعها وجودتها.
- **افتراض استقلال المتغيرات المرتبطة.** يعطي عينات مبعثرة.
- **استعمال نموذج توليدي حيث يكفي التصنيف.** التمييزي أبسط وأدق.
- **نسيان أن التوليد يكرر تحيزات البيانات.** ما يقل في البيانات يقل في العينات.

## تمارين

**1.** كم صورة ممكنة بحجم 3×3 إذا كان كل بكسل أبيض أو أسود؟

<details>
<summary>الحل</summary>

$2^9 = 512$.

</details>

**2.** ما الذي يتعلمه بايز الساذج عن كل فئة؟

<details>
<summary>الحل</summary>

متوسط وتباين كل بكسل في صور تلك الفئة، مع افتراض استقلال البكسلات.

</details>

**3.** لماذا يكون التمييزي أدق في التصنيف غالبًا؟

<details>
<summary>الحل</summary>

لأنه يستعمل كل قدرته لتعلم الحدود بين الفئات، بدل تعلم كل تفاصيل كل فئة.

</details>

## الخلاصة

- التمييزي يتعلم $P(y \mid x)$، والتوليدي يتعلم $P(x)$ أو $P(x \mid y)$.
- التوليد = تعلم التوزيع ثم أخذ عينات منه.
- الصعوبة في تمثيل الارتباطات بين أجزاء البيانات.
- قسنا: بايز الساذج يرسم أرقامًا مبعثرة ويصنف أضعف.

## المراجع

1. Ng & Jordan (2001)، [On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes](https://papers.nips.cc/paper/2020-on-discriminative-vs-generative-classifiers-a-comparison-of-logistic-regression-and-naive-bayes)
2. Goodfellow, Bengio & Courville (2016)، [Deep Learning, chapter 20: Deep Generative Models](https://www.deeplearningbook.org/contents/generative_models.html)
3. Bond-Taylor et al. (2021)، [Deep Generative Modelling: A Comparative Review](https://arxiv.org/abs/2103.04922)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/01-what-is-generative.md) · [السابق: كيف تختار نموذجًا؟](../11-llms/10-choosing-a-model.md) · [التالي: Autoencoders وVAE](../12-generative-ai/02-autoencoders.md)
<!-- /nav -->
