<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/05-interpretability.md) · [السابق: الأمثلة العدائية](../24-safety/04-adversarial-examples.md) · [التالي: بطاقة النموذج والمسؤولية](../24-safety/06-model-cards.md)
<!-- /nav -->

# تفسير النماذج

## ماذا ستتعلم

- لماذا نحتاج أن نفهم على ماذا يعتمد النموذج، لا أن نعرف دقته فقط.
- أهمية التبديل: أي ميزة إذا خُلطت عشوائيًا تفسد التنبؤ أكثر.
- خرائط البروز بالتدرج، واكتشاف «طريق مختصر» تعلمه النموذج قبل أن يفشل في الواقع.

## المشكلة

نموذج يكشف الالتهاب الرئوي من صور الأشعة، دقته ممتازة في المستشفى الذي دُرب فيه. في مستشفى آخر، انخفضت دقته كثيرًا. بعد التحقيق: النموذج لم يتعلم شكل الرئة المريضة، بل تعلم علامة جهاز الأشعة المحمول المطبوعة في زاوية الصورة، لأن المرضى الأشد كانوا يُصورون بالجهاز المحمول. الدقة على بيانات الاختبار لم تكشف شيئًا، لأن العلامة كانت هناك أيضًا. كيف نعرف على ماذا يعتمد النموذج فعلًا؟

## مثال من الحياة

الحصان «هانز الذكي» في أوائل القرن العشرين: كان يجيب عن مسائل الحساب بالضرب بحافره، وأدهش الناس. ثم اكتشف عالم نفس أنه لا يحسب شيئًا: كان يقرأ تعابير وجه السائل، الذي يرتخي لا إراديًا حين يصل الحصان إلى العدد الصحيح. الأجوبة صحيحة، والسبب خاطئ تمامًا. وحين غاب السائل عن نظره، فشل.

## الفكرة بالرسم

```mermaid
flowchart TB
    I["صورة الرقم + علامة في الزاوية"] --> M["النموذج"]
    M --> S["خريطة البروز: أين ينظر؟"]
    M --> PI["أهمية التبديل: ماذا يفسد التنبؤ؟"]
    S --> F["العلامة، لا الرقم: طريق مختصر"]
    PI --> F
```

## الشرح

**أهمية التبديل.** فكرة بسيطة تعمل مع أي نموذج: نأخذ عمودًا (ميزة أو بكسلًا) ونخلط قيمه عشوائيًا بين الأمثلة، فتنقطع علاقته بالتسمية، ثم نقيس كم انخفضت الدقة. انخفاض كبير يعني أن النموذج يعتمد عليه. لا نحتاج معرفة داخل النموذج، فقط مدخلات ومخرجات. لكن احذر: إذا كانت ميزتان مترابطتين، خلط واحدة قد لا يضر لأن الأخرى تعوضها، فتبدوان معًا أقل أهمية مما هما.

**خرائط البروز.** للنماذج القابلة للاشتقاق: نحسب تدرج درجة الفئة المتنبأ بها بالنسبة لكل بكسل في المدخل. القيمة الكبيرة تعني أن تغيير هذا البكسل يغير القرار كثيرًا. نرسم هذه القيم كصورة، فنرى أين «ينظر» النموذج. هي نفس فكرة الهجوم العدائي (الدرس 04)، لكن للفهم لا للخداع. وهي مشوشة في النماذج الكبيرة، فطرق مثل Integrated Gradients تحسنها.

**حدود التفسير.** التفسير يجيب «على ماذا يعتمد النموذج؟»، لا «لماذا هذا صحيح؟». وخريطة بروز جميلة قد تكون مضللة: بعض الطرق تعطي خرائط متشابهة حتى لنموذج بأوزان عشوائية. لذلك نتحقق من التفسير بتجربة: إذا قال إن النموذج يعتمد على العلامة، نزيل العلامة ونرى هل تنهار الدقة. وفي النماذج اللغوية الكبيرة، يحاول «التفسير الآلي» فهم الدوائر الداخلية نفسها، وهو مجال بحث نشط.

## احسبها بيدك

نموذج دقته 95%. خلطنا الميزة أ، فصارت الدقة 94%: أهميتها 0.01. خلطنا الميزة ب، فصارت 60%: أهميتها 0.35. خلطنا الميزة ج، فصارت 95%: أهميتها 0. النموذج يعتمد على ب أساسًا. إذا كانت ب «رقم المريض» أو «اسم الملف»، فقد وجدنا طريقًا مختصرًا خطيرًا قبل النشر.

## جرّبها بالكود

```python
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
rng = np.random.default_rng(0)
digits = load_digits()
images = digits.data / 16
labels = digits.target
is_odd = labels % 2                                                  # المهمة: هل الرقم فردي؟
order = rng.permutation(len(images))
train, test = order[:1400], order[1400:]

def add_mark(x, y, correlation):
    x = x.copy()
    mark = np.where(rng.random(len(y)) < correlation, y, 1 - y)       # العلامة تطابق التسمية بهذه النسبة
    x[:, 0] = mark                                                    # بكسل الزاوية العليا اليسرى
    return x

x_train = add_mark(images[train], is_odd[train], correlation=0.98)    # في التدريب: علامة شبه مثالية
x_same = add_mark(images[test], is_odd[test], correlation=0.98)       # اختبار من المستشفى نفسه
x_new = add_mark(images[test], is_odd[test], correlation=0.5)         # مستشفى آخر: العلامة بلا معنى

def fit(x):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01)
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(is_odd[train])
    for epoch in range(100):
        optimiser.zero_grad()
        nn.functional.cross_entropy(net(xt), yt).backward()
        optimiser.step()
    return net

model = fit(x_train)

def accuracy(x):
    with torch.no_grad():
        return (model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy() == is_odd[test]).mean()

print(f"accuracy, same hospital: {accuracy(x_same):.2f}; another hospital: {accuracy(x_new):.2f}")

base = accuracy(x_same)
importance = []
for pixel in range(64):
    shuffled = x_same.copy()
    shuffled[:, pixel] = rng.permutation(shuffled[:, pixel])          # اقطع علاقة البكسل بالتسمية
    importance.append(base - accuracy(shuffled))
top = np.argsort(importance)[::-1][:3]
print("permutation importance, top 3 pixels:", [(int(p), round(float(importance[p]), 2)) for p in top])

inputs = torch.tensor(x_same, dtype=torch.float32, requires_grad=True)
scores = model(inputs)
scores.gather(1, scores.argmax(1, keepdim=True)).sum().backward()    # تدرج درجة الفئة المتنبأ بها
saliency = inputs.grad.abs().mean(0).numpy()
print(f"saliency: corner pixel more than twice the average of the other pixels: {saliency[0] > 2 * saliency[1:].mean()}")

x_clean = x_train.copy()
x_clean[:, 0] = 0                                                     # العلاج: أزل العلامة من التدريب
model = fit(x_clean)
x_new_clean = x_new.copy()
x_new_clean[:, 0] = 0
print(f"retrained without the mark: another hospital {accuracy(x_new_clean):.2f}")
```

```text
accuracy, same hospital: 0.98; another hospital: 0.82
permutation importance, top 3 pixels: [(0, 0.15), (53, 0.01), (5, 0.01)]
saliency: corner pixel more than twice the average of the other pixels: True
retrained without the mark: another hospital 0.96
```

النموذج ممتاز في «المستشفى نفسه»، وتسقط دقته في المستشفى الآخر، حيث العلامة بلا معنى، من 0.98 إلى 0.82. أهمية التبديل وضعت بكسل الزاوية (رقم 0) في المقدمة بفارق كبير، وخريطة البروز أكدت ذلك: تدرج بكسل الزاوية أكثر من ضعف متوسط البقية. التفسيران، بطريقتين مختلفتين، أشارا إلى الطريق المختصر نفسه. ثم تحققنا بالتجربة: أعدنا التدريب بلا علامة، فصار النموذج يتعلم شكل الرقم، وصمد في المستشفى الآخر. هذا ما يجب أن يحدث قبل النشر، لا بعده.

## أخطاء شائعة

- **الاكتفاء بالدقة على اختبار من المصدر نفسه.** الطريق المختصر موجود فيه أيضًا.
- **الثقة بخريطة بروز دون تحقق.** أكدها بتجربة إزالة.
- **تفسير أهمية ميزتين مترابطتين منفصلتين.** كل واحدة تخفي الأخرى.
- **الخلط بين «يعتمد على» و«سبب».** التفسير يصف النموذج، لا العالم.
- **ترك معرفات الملفات والأجهزة في المدخلات.** طرق مختصرة جاهزة.

## تمارين

**1.** دقة النموذج 0.90، وبعد خلط ميزة صارت 0.88. ما أهميتها؟

<details>
<summary>الحل</summary>

$0.90 - 0.88 = 0.02$.

</details>

**2.** ميزتان متطابقتان تقريبًا، وأهمية كل منهما بالتبديل قرب الصفر. هل النموذج لا يعتمد عليهما؟

<details>
<summary>الحل</summary>

ليس بالضرورة: خلط واحدة لا يضر لأن الأخرى تحمل المعلومة نفسها. اخلطهما معًا لتعرف.

</details>

**3.** كيف تتحقق أن طريقًا مختصرًا وجدته خريطة البروز حقيقي؟

<details>
<summary>الحل</summary>

أزل الميزة المشتبه بها أو اجعلها بلا معنى، وقس الدقة: إذا انهارت، فالنموذج كان يعتمد عليها.

</details>

## الخلاصة

- الدقة لا تكفي؛ اعرف على ماذا يعتمد النموذج.
- أهمية التبديل تعمل مع أي نموذج، وخرائط البروز تستعمل التدرج.
- قسنا: الطريقتان كشفتا علامة الزاوية، ودقة النموذج سقطت حين فقدت معناها.
- تحقق من كل تفسير بتجربة إزالة.

## المراجع

1. Breiman (2001)، [Random Forests](https://doi.org/10.1023/A:1010933404324)
2. Simonyan, Vedaldi & Zisserman (2013)، [Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps](https://arxiv.org/abs/1312.6034)
3. Adebayo et al. (2018)، [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292)
4. Zech et al. (2018)، [Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs](https://doi.org/10.1371/journal.pmed.1002683)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/05-interpretability.md) · [السابق: الأمثلة العدائية](../24-safety/04-adversarial-examples.md) · [التالي: بطاقة النموذج والمسؤولية](../24-safety/06-model-cards.md)
<!-- /nav -->
