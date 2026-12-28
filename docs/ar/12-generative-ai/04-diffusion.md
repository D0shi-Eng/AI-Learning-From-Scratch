<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/04-diffusion.md) · [السابق: GAN](../12-generative-ai/03-gans.md) · [التالي: من النص إلى الصورة](../12-generative-ai/05-text-to-image.md)
<!-- /nav -->

# نماذج الانتشار

## ماذا ستتعلم

- فكرة نماذج الانتشار: نفسد البيانات بالضجيج تدريجيًا، ونعلم شبكة أن تعكس ذلك.
- لماذا تتنبأ الشبكة بالضجيج، وكيف نولد خطوة بخطوة.
- نموذج انتشار كامل على نقاط ثنائية الأبعاد، ومراقبة العينات تتشكل.

## المشكلة

GAN سريعة لكن تدريبها هش، وVAE مستقر لكن صوره ضبابية. نماذج الانتشار وجدت طريقًا ثالثًا: بدل أن نطلب من شبكة أن تصنع صورة من لا شيء دفعة واحدة، وهي مهمة صعبة جدًا، نقسمها إلى مئة خطوة سهلة، كل خطوة تزيل قليلًا من الضجيج. هذا ما تقوم عليه Stable Diffusion وDALL-E 3 ونماذج الفيديو الحديثة.

## مثال من الحياة

نحات أمام كتلة رخام خشنة: لا يصنع التمثال بضربة واحدة. يزيل طبقة، ثم أخرى، وكل مرة يقترب الشكل. في البداية يزيل قطعًا كبيرة ليحدد الشكل العام، وفي النهاية يصقل التفاصيل الدقيقة. ونموذج الانتشار نحات تعلم أن يرى، في أي مرحلة، ما الذي يجب إزالته.

## الفكرة بالرسم

```mermaid
flowchart LR
    X0["بيانات x₀"] -->|"أضف ضجيجًا"| X1["x₁"] -->|"..."| XT["ضجيج خالص x_T"]
    XT -->|"الشبكة تزيل الضجيج"| Y1["x_{T-1}"] -->|"..."| Y0["عينة جديدة"]
```

## الشرح

**العملية الأمامية.** نأخذ نقطة بيانات $x_0$ ونضيف إليها ضجيجًا طبيعيًا صغيرًا في كل خطوة، حسب جدول $\beta_t$ يزداد تدريجيًا. بعد $T$ خطوة (مئة مثلًا) لا يبقى من البيانات شيء: ضجيج خالص. والحيلة الرياضية: يمكن القفز إلى أي خطوة مباشرة: $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$، حيث $\bar\alpha_t$ حاصل ضرب $1 - \beta$ حتى الخطوة $t$.

**التدريب.** نختار نقطة حقيقية وخطوة عشوائية $t$ وضجيجًا $\epsilon$، ونحسب $x_t$ بالمعادلة السابقة. ثم نطلب من الشبكة أن تتنبأ بـ$\epsilon$ من $x_t$ و$t$. الخسارة متوسط مربع الخطأ، بسيطة ومستقرة جدًا: لا لاعبان يتنافسان كما في GAN، ولا توازن هش.

**التوليد.** نبدأ من ضجيج خالص $x_T$. في كل خطوة، تتنبأ الشبكة بالضجيج الموجود، فنطرح جزءًا منه ونضيف قليلًا من ضجيج جديد، ونصل إلى $x_{t-1}$. بعد $T$ خطوة نحصل على عينة جديدة. لأن كل خطوة إزالة صغيرة، فهي مهمة سهلة، والنتيجة متنوعة لأن كل نقطة بداية عشوائية مختلفة تؤدي إلى عينة مختلفة.

**الثمن.** التوليد يحتاج عشرات أو مئات المرورات عبر الشبكة، أبطأ بكثير من GAN. طرق مثل DDIM تقلل الخطوات إلى عشرين أو أقل، ونماذج «التقطير» تصل إلى خطوة أو أربع. وفي النماذج الحقيقية، يعمل الانتشار في الفضاء الكامن لمشفر تلقائي (الدرس 2)، لا على البكسلات، لتوفير الحساب.

## احسبها بيدك

جدول بسيط: $\beta = 0.1$ في كل خطوة، فـ$1 - \beta = 0.9$. بعد خطوة: $\bar\alpha_1 = 0.9$، فـ$x_1 = \sqrt{0.9}\, x_0 + \sqrt{0.1}\, \epsilon = 0.95 x_0 + 0.32 \epsilon$. بعد 10 خطوات: $\bar\alpha_{10} = 0.9^{10} = 0.35$، فـ$x_{10} = 0.59 x_0 + 0.81 \epsilon$. بعد 50: $0.9^{50} = 0.005$، فـ$x_{50} = 0.07 x_0 + 1.0 \epsilon$: البيانات اختفت تقريبًا.

## جرّبها بالكود

```python
import math
import torch
from torch import nn

def ring(n, generator):
    angle = torch.rand(n, generator=generator) * 2 * math.pi
    return torch.stack([angle.cos(), angle.sin()], 1) * 2 + 0.05 * torch.randn(n, 2, generator=generator)

on_ring = lambda x: ((x.norm(dim=1) - 2).abs() < 0.25).float().mean().item()     # نسبة النقاط على الحلقة

T = 100
beta = torch.linspace(1e-4, 0.05, T)
alpha = 1 - beta
alpha_bar = alpha.cumprod(0)
print(f"signal left after 100 steps: sqrt(alpha_bar) = {alpha_bar[-1].sqrt():.3f}")

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Embedding(T, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, self.time(t)], 1))

torch.manual_seed(0)
model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), 2e-3)
generator = torch.Generator().manual_seed(0)
for step in range(4000):
    x0 = ring(256, generator)
    t = torch.randint(0, T, (256,), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * noise   # القفز مباشرة إلى الخطوة t
    loss = ((model(xt, t) - noise) ** 2).mean()                                          # تنبأ بالضجيج
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(1)
x = torch.randn(2000, 2)
print(f"pure noise: share on the ring {on_ring(x):.2f}")
with torch.no_grad():
    for t in reversed(range(T)):
        predicted = model(x, torch.full((len(x),), t))
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * predicted) / alpha[t].sqrt()      # أزل جزءًا من الضجيج
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)
        if t in (75, 50, 25, 0):
            print(f"step {t:2}: share on the ring {on_ring(x):.2f}")
angle = torch.atan2(x[:, 1], x[:, 0])
print("samples spread all round the ring (every eighth of the circle has 5%+):",
      bool((torch.histc(angle, bins=8, min=-math.pi, max=math.pi) > 100).all()))
```

```text
signal left after 100 steps: sqrt(alpha_bar) = 0.280
pure noise: share on the ring 0.14
step 75: share on the ring 0.16
step 50: share on the ring 0.25
step 25: share on the ring 0.43
step  0: share on the ring 0.99
samples spread all round the ring (every eighth of the circle has 5%+): True
```

في البداية نحو 14% فقط من النقاط العشوائية تقع على الحلقة بالصدفة. أثناء الخطوات الأولى لإزالة الضجيج تتغير الصورة قليلًا، ثم تتسارع: في آخر الخطوات تتجمع أغلب النقاط على الحلقة، وموزعة حولها كلها، لا في جزء واحد. الشبكة لم تتعلم أن «تصنع حلقة»؛ تعلمت فقط أن تتنبأ بالضجيج في نقطة مشوشة، وتكرار هذا مئة مرة صنع الحلقة.

## أخطاء شائعة

- **نسيان إدخال الخطوة $t$ إلى الشبكة.** مقدار الضجيج يختلف بين الخطوات.
- **جدول ضجيج لا يصل إلى ضجيج خالص.** التوليد يبدأ من توزيع لم يتدرب عليه النموذج.
- **عدم إضافة ضجيج جديد في خطوات التوليد.** تقل العينات تنوعًا.
- **إضافة ضجيج في الخطوة الأخيرة.** يضيف تشويشًا للعينة النهائية.
- **ظن أن الانتشار بطيء دائمًا.** طرق الخطوات القليلة تقلل الزمن كثيرًا.

## تمارين

**1.** مع $\beta = 0.02$ ثابتًا، كم يبقى من الإشارة $\sqrt{\bar\alpha}$ بعد 100 خطوة؟

<details>
<summary>الحل</summary>

$\bar\alpha = 0.98^{100} = 0.133$، و$\sqrt{0.133} = 0.36$.

</details>

**2.** كم مرورًا عبر الشبكة يحتاج توليد 1000 عينة بـ100 خطوة إذا عالجناها دفعة واحدة؟

<details>
<summary>الحل</summary>

100 مرور، كل واحد على دفعة من 1000 نقطة.

</details>

**3.** لماذا تدريب الانتشار أكثر استقرارًا من GAN؟

<details>
<summary>الحل</summary>

لأنه تقليل لخسارة واحدة عادية (مربع خطأ الضجيج)، لا توازن بين لاعبين متنافسين.

</details>

## الخلاصة

- الانتشار يفسد البيانات بالضجيج ويتعلم عكس ذلك خطوة بخطوة.
- الشبكة تتنبأ بالضجيج، والخسارة مربع خطأ بسيط.
- التوليد من ضجيج خالص عبر $T$ خطوة إزالة.
- قسنا: النقاط على الحلقة من 14% إلى 99%، موزعة حولها كلها.

## المراجع

1. Sohl-Dickstein et al. (2015)، [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585)
2. Ho, Jain & Abbeel (2020)، [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
3. Song, Meng & Ermon (2020)، [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/04-diffusion.md) · [السابق: GAN](../12-generative-ai/03-gans.md) · [التالي: من النص إلى الصورة](../12-generative-ai/05-text-to-image.md)
<!-- /nav -->
