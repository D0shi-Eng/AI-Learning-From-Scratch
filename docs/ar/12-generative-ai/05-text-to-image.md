<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/05-text-to-image.md) · [السابق: نماذج الانتشار](../12-generative-ai/04-diffusion.md) · [التالي: توليد الفيديو](../12-generative-ai/06-video-generation.md)
<!-- /nav -->

# من النص إلى الصورة

## ماذا ستتعلم

- كيف يوجه النص نموذج الانتشار: التوليد المشروط.
- التوجيه بلا مصنف (classifier-free guidance) ومقياس التوجيه.
- نموذج انتشار مشروط يرسم الرقم الذي نطلبه، ومقياس دقته.

## المشكلة

نموذج الانتشار في الدرس السابق يولد عينة عشوائية من التوزيع كله. لكن في Stable Diffusion نكتب «قطة ترتدي قبعة على الشاطئ» ونريد ذلك بالضبط. يجب أن يرى النموذج الطلب في كل خطوة إزالة ضجيج، وأن يلتزم به بقوة كافية. سنبني هذا على أبسط «نص» ممكن: رقم من 0 إلى 9 نطلب رسمه.

## مثال من الحياة

رسام مستعار يعمل لصالح عميل: لو قلت له «ارسم شيئًا»، يرسم ما يخطر له. لو قلت «ارسم حصانًا»، يرسم حصانًا لكن قد يكون غامضًا. ولو كررت عليه «حصانًا! أريد حصانًا واضحًا جدًا»، يبالغ في ملامح الحصان: أوضح، لكن أقل تنوعًا وطبيعية. هذا بالضبط ما يفعله مقياس التوجيه.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["النص: «ارسم 3»"] --> E["مشفر النص (CLIP أو T5)"]
    E --> N["شبكة إزالة الضجيج"]
    X["x_t"] --> N
    N --> C["ε(x_t, نص)"]
    N --> U["ε(x_t, بلا نص)"]
    C --> G["التوجيه: ε_u + w·(ε_c − ε_u)"]
    U --> G
```

## الشرح

**الشرط.** نعطي شبكة إزالة الضجيج مدخلًا ثالثًا مع $x_t$ و$t$: تمثيل الطلب. في Stable Diffusion يأتي من مشفر نصوص مثل CLIP (الوحدة 14) ويدخل عبر الانتباه المتقاطع. في تجربتنا هو تضمين لرقم من 0 إلى 9. أثناء التدريب، نعرض الشبكة على الصورة مع رقمها، فتتعلم التنبؤ بالضجيج «بمعرفة ما يجب أن تكون عليه الصورة».

**التوجيه بلا مصنف.** أثناء التدريب، نحذف الشرط عشوائيًا في نحو 15% من الأمثلة، فتتعلم الشبكة نفسها التوليد بشرط وبدونه. عند التوليد نحسب التنبؤين: $\epsilon_c$ مع الشرط و$\epsilon_u$ بدونه، ثم نستعمل $\epsilon_u + (1 + w)(\epsilon_c - \epsilon_u)$. الفرق $\epsilon_c - \epsilon_u$ هو «اتجاه الطلب»، ونكبّره بالمقياس $w$.

**المقايضة.** $w = 0$ يعطي التوليد المشروط العادي. زيادة $w$ تجعل العينات أوفى للطلب وأوضح، لكن أقل تنوعًا، ومع $w$ كبير جدًا تصير الألوان مشبعة والصور مصطنعة. في Stable Diffusion القيمة الشائعة نحو 7. والتوليد يكلف مرورين لكل خطوة بدل واحد.

**في النماذج الحقيقية.** Stable Diffusion يجمع ثلاثة أجزاء رأيناها: مشفر تلقائي يضغط الصورة إلى فضاء كامن أصغر بـ48 مرة (الدرس 2)، وشبكة انتشار تعمل في ذلك الفضاء (الدرس 4)، ومشفر نصوص يحول الطلب إلى تمثيلات تدخل بالانتباه المتقاطع (الوحدة 10). ونسخ أحدث تستبدل الشبكة الالتفافية بمحول.

## احسبها بيدك

في بكسل واحد: $\epsilon_u = 0.2$ و$\epsilon_c = 0.5$. مع $w = 0$: $0.2 + 1 \times 0.3 = 0.5$، أي $\epsilon_c$ نفسه. مع $w = 2$: $0.2 + 3 \times 0.3 = 1.1$: يدفع أبعد في اتجاه الطلب. ومع $w = -1$: $0.2 + 0 = 0.2$، أي التوليد بلا شرط.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)
X = (X / 16 * 2 - 1).astype(np.float32)                       # البكسلات بين -1 و1
images, labels = torch.tensor(X), torch.tensor(y)
judge = MLPClassifier((64,), max_iter=500, random_state=0).fit(X, y)   # حَكم يقرأ الرقم المرسوم

T = 100
beta = torch.linspace(1e-4, 0.05, T)
alpha, alpha_bar = 1 - beta, (1 - beta).cumprod(0)
NO_LABEL = 10

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.label, self.time = nn.Embedding(11, 32), nn.Embedding(T, 32)
        self.net = nn.Sequential(nn.Linear(64 + 64, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 64))
    def forward(self, x, t, c):
        return self.net(torch.cat([x, self.time(t), self.label(c)], 1))

torch.manual_seed(0)
model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), 2e-3)
for step in range(6000):
    i = torch.randint(0, len(images), (256,))
    x0, c = images[i], labels[i].clone()
    c[torch.rand(256) < 0.15] = NO_LABEL                        # نحذف الشرط أحيانًا ليتعلم الحالتين
    t = torch.randint(0, T, (256,))
    noise = torch.randn_like(x0)
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * noise
    loss = ((model(xt, t, c) - noise) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

@torch.no_grad()
def draw(asked, w, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(len(asked), 64, generator=generator)
    for t in reversed(range(T)):
        step = torch.full((len(asked),), t)
        uncond = model(x, step, torch.full_like(asked, NO_LABEL))
        noise = uncond + (1 + w) * (model(x, step, asked) - uncond)      # التوجيه بلا مصنف
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * noise) / alpha[t].sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn(x.shape, generator=generator)
    return x.clamp(-1, 1).numpy()

asked = torch.arange(10).repeat(50)
print("the judge on real digits:", judge.score(X, y) > 0.99)
for w in (0.0, 3.0):
    accuracy = (judge.predict(draw(asked, w)) == asked.numpy()).mean()
    print(f"guidance w={w}: drawn digit matches the request over 90%: {accuracy > 0.9}, over 98%: {accuracy > 0.98}")
```

```text
the judge on real digits: True
guidance w=0.0: drawn digit matches the request over 90%: True, over 98%: False
guidance w=3.0: drawn digit matches the request over 90%: True, over 98%: True
```

حَكمنا مصنف يقرأ الأرقام الحقيقية بدقة تقارب الكمال. عندما طلبنا 500 رقم، خمسين من كل رقم، رسم النموذج بلا توجيه الرقم المطلوب في أكثر من 90% من المرات (94% على جهازنا)، ومع مقياس توجيه 3 صار يطابق في أكثر من 98% (99.6%). وهذه الدقتان على جهازنا، ورقم 3 رسمه النموذج بالتوجيه:

<!-- skip: the drawing depends on floating-point details of the machine -->
```python
for w in (0.0, 3.0):
    print(f"w={w}: accuracy {(judge.predict(draw(asked, w)) == asked.numpy()).mean():.3f}")
for row in draw(torch.tensor([3]), 3.0)[0].reshape(8, 8):
    print("   " + "".join(" .:-=+*#@"[int((v + 1) / 2 * 8.99)] for v in row))
```

```text
w=0.0: accuracy 0.944
w=3.0: accuracy 0.996
     :#@*. 
    :+=*@: 
    .  #+  
      *@   
      .#@  
    .   @- 
     *=#@- 
     -@@.  
```

الرقم الذي رُسم لم يكن في البيانات: هو عينة جديدة بدأت من ضجيج عشوائي، وتوجهت نحو «3» في كل خطوة من المئة. نموذج Stable Diffusion يفعل الشيء نفسه، لكن الشرط جملة كاملة يفهمها مشفر نصوص، والصورة ملايين البكسلات في فضاء كامن.

## أخطاء شائعة

- **عدم حذف الشرط أثناء التدريب.** لا يتعلم النموذج التوليد بلا شرط، فلا يعمل التوجيه.
- **مقياس توجيه كبير جدًا.** صور مشبعة ومصطنعة وقليلة التنوع.
- **ظن أن النموذج «يفهم» الطلب كما يفهمه الإنسان.** يتبع ارتباطات تعلمها من أزواج الصور والنصوص.
- **نسيان أن التوجيه يضاعف كلفة التوليد.** مروران لكل خطوة.
- **الحكم على الوفاء للطلب بالعين فقط.** استعمل حَكمًا آليًا على عينات كثيرة.

## تمارين

**1.** احسب التنبؤ الموجه مع $\epsilon_u = 1$ و$\epsilon_c = 0.4$ و$w = 1$.

<details>
<summary>الحل</summary>

$1 + 2 \times (0.4 - 1) = 1 - 1.2 = -0.2$.

</details>

**2.** كم مرورًا عبر الشبكة لتوليد صورة واحدة بـ50 خطوة مع التوجيه؟

<details>
<summary>الحل</summary>

$50 \times 2 = 100$.

</details>

**3.** لماذا نحتاج إلى «رمز بلا شرط» في المفردات؟

<details>
<summary>الحل</summary>

لأن الشبكة نفسها يجب أن تعطي تنبؤًا بلا شرط $\epsilon_u$، وهذا الرمز طريقة إخبارها بذلك.

</details>

## الخلاصة

- التوليد المشروط يعطي الشبكة الطلب مع الصورة المشوشة.
- التوجيه بلا مصنف يكبّر الفرق بين التنبؤ بشرط وبدونه.
- قسنا: الوفاء للطلب من 94% إلى 99.6% مع التوجيه.
- Stable Diffusion = مشفر تلقائي + انتشار كامن + مشفر نصوص.

## المراجع

1. Ho & Salimans (2022)، [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
2. Rombach et al. (2021)، [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
3. Peebles & Xie (2022)، [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/05-text-to-image.md) · [السابق: نماذج الانتشار](../12-generative-ai/04-diffusion.md) · [التالي: توليد الفيديو](../12-generative-ai/06-video-generation.md)
<!-- /nav -->
