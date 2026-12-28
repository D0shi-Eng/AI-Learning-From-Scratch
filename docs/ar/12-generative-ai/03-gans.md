<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/03-gans.md) · [السابق: Autoencoders وVAE](../12-generative-ai/02-autoencoders.md) · [التالي: نماذج الانتشار](../12-generative-ai/04-diffusion.md)
<!-- /nav -->

# GAN

## ماذا ستتعلم

- الشبكات التوليدية التنافسية (GAN): مولد ومميز يتنافسان.
- لماذا يصعب تدريبها، وما انهيار الأنماط.
- تدريب GAN على توزيع بثماني مجموعات، ومراقبة تغطيته لها.

## المشكلة

VAE يعطي صورًا ضبابية لأن خسارته تقيس الفرق بكسلًا ببكسل، والمتوسط يقلل هذا الفرق. نريد خسارة تقول «هل تبدو هذه الصورة حقيقية؟» لا «هل تطابق صورة معينة؟». لكن من يحكم على «الحقيقية»؟ فكرة Goodfellow عام 2014: ندرب شبكة ثانية لتحكم، ونجعل الشبكتين تتنافسان.

## مثال من الحياة

مزور عملات وخبير في البنك. المزور يطبع ورقة، والخبير يفحصها: مزيفة. يتعلم المزور من الخطأ ويحسن، والخبير يتعلم علامات أدق. بعد آلاف الجولات، يصير المزور ماهرًا لدرجة أن الخبير لا يميز، وهذا ما نريده: المزور هو المولد.

## الفكرة بالرسم

```mermaid
flowchart TB
    N["ضجيج z"] --> G["المولد G"]
    G --> F["عينة مزيفة"]
    R["بيانات حقيقية"] --> D["المميز D: حقيقي أم مزيف؟"]
    F --> D
    D -->|"تدرج: كيف تخدعني أكثر"| G
```

## الشرح

**اللعبة.** المولد $G$ يأخذ ضجيجًا عشوائيًا ويخرج عينة. المميز $D$ يأخذ عينة ويخرج احتمال أنها حقيقية. نتدرب بالتناوب: خطوة للمميز ليصنف الحقيقي حقيقيًا والمزيف مزيفًا، ثم خطوة للمولد ليجعل المميز يصنف مزيفاته حقيقية. التدرج يمر من المميز إلى المولد، فالمولد يتعلم بالضبط ما يكشفه.

**التوازن.** نظريًا، أفضل ما يفعله المولد أن يطابق توزيع البيانات تمامًا، وحينها لا يستطيع المميز أفضل من 50%. عمليًا، نحن لا نبحث عن أدنى نقطة لخسارة واحدة، بل عن توازن بين لاعبين، وهذا أصعب بكثير: الخسارتان تتأرجحان، ولا تعني قيمتهما الكثير عن جودة العينات.

**انهيار الأنماط.** المولد قد يكتشف نوعًا واحدًا من العينات يخدع المميز جيدًا، فيولده دائمًا: كل الوجوه متشابهة، أو كل الأرقام 1. يحصل على خسارة جيدة ويفقد التنوع. لهذا نقيس «التغطية»: كم مجموعة من البيانات تظهر في العينات. وقد طُورت حلول كثيرة: خسارة Wasserstein، وتطبيع الأوزان، ومعدلات تعلم مختلفة.

**المكانة اليوم.** بين 2014 و2021 كانت GAN أفضل طريقة لتوليد الصور، مثل StyleGAN الذي يولد وجوهًا لأشخاص لا وجود لهم. نماذج الانتشار تفوقت عليها في التنوع وسهولة التدريب، لكن GAN ما زالت أسرع بكثير في التوليد: خطوة واحدة بدل عشرات.

## احسبها بيدك

إذا كان المولد مثاليًا، فالمميز يعطي 0.5 لكل عينة، وخسارته $-\log 0.5 - \log 0.5 = 2 \times 0.693 = 1.386$. إذا كان المميز يكشف المزيف بسهولة: $D(\text{حقيقي}) = 0.9$ و$D(\text{مزيف}) = 0.1$، فخسارته $-\log 0.9 - \log 0.9 = 0.21$، وخسارة المولد $-\log 0.1 = 2.30$، كبيرة، فتدرجه قوي.

## جرّبها بالكود

```python
import math
import torch
from torch import nn

def ring(n, generator):
    cluster = torch.randint(0, 8, (n,), generator=generator)
    angle = cluster * (2 * math.pi / 8)
    return torch.stack([angle.cos(), angle.sin()], 1) * 2 + 0.05 * torch.randn(n, 2, generator=generator)

def coverage(samples):
    angle = torch.atan2(samples[:, 1], samples[:, 0])
    cluster = torch.round(angle / (2 * math.pi / 8)) % 8
    centre = torch.stack([(cluster * 2 * math.pi / 8).cos(), (cluster * 2 * math.pi / 8).sin()], 1) * 2
    near = (samples - centre).norm(dim=1) < 0.3                    # قريبة من مركز مجموعة حقيقية
    counts = torch.bincount(cluster[near].long(), minlength=8)
    return near.float().mean().item(), int((counts > len(samples) * 0.02).sum())

torch.manual_seed(0)
G = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
D = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt_g = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
real_label, fake_label = torch.ones(128, 1), torch.zeros(128, 1)
generator = torch.Generator().manual_seed(0)
print(f"before training: share near a real cluster {coverage(G(torch.randn(2000, 4)).detach())[0]:.2f}")
for step in range(1, 3001):
    real, fake = ring(128, generator), G(torch.randn(128, 4))
    loss_d = bce(D(real), real_label) + bce(D(fake.detach()), fake_label)   # المميز: الحقيقي 1 والمزيف 0
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()
    loss_g = bce(D(fake), real_label)                                       # المولد: اجعل المميز يقول 1
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    if step in (500, 1000, 3000):
        with torch.no_grad():
            near, clusters = coverage(G(torch.randn(2000, 4)))
        print(f"step {step:4}: most samples near a real cluster: {near > 0.5}, clusters covered: {clusters} of 8")
print(f"final losses near the 1.386 / 0.693 balance point: {abs(loss_d.item() - 1.386) < 0.3 and abs(loss_g.item() - 0.693) < 0.3}")
```

```text
before training: share near a real cluster 0.00
step  500: most samples near a real cluster: False, clusters covered: 1 of 8
step 1000: most samples near a real cluster: True, clusters covered: 8 of 8
step 3000: most samples near a real cluster: True, clusters covered: 8 of 8
final losses near the 1.386 / 0.693 balance point: True
```

قبل التدريب، المولد يخرج نقاطًا قرب المركز، لا قرب المجموعات. بعد 500 خطوة ما زالت أغلب عيناته بعيدة، وبعد 1000 خطوة صارت أغلبها قرب مجموعات حقيقية، وفي النهاية يغطي المجموعات الثماني كلها. وخسارتا اللاعبين قرب نقطة التوازن النظرية. في هذا الإعداد لم يحدث انهيار؛ لكن تغيير معدل التعلم أو حجم الشبكتين قد يحدثه، فجرب ذلك في التمارين.

## أخطاء شائعة

- **الحكم على GAN بقيمة الخسارة.** الخسارتان تتأرجحان؛ انظر إلى العينات والتغطية.
- **مميز قوي جدًا من البداية.** تدرج المولد يتشبع ولا يتعلم.
- **نسيان `detach` في خطوة المميز.** يُحدّث المولد في الاتجاه الخاطئ.
- **قياس الجودة دون التنوع.** عينات ممتازة من نمط واحد فشل.
- **استعمال GAN لكل شيء.** الانتشار أسهل تدريبًا وأكثر تنوعًا.

## تمارين

**1.** ما خسارة المولد إذا أعطى المميز مزيفاته احتمال 0.5؟

<details>
<summary>الحل</summary>

$-\log 0.5 = 0.693$.

</details>

**2.** مولد يخرج كل عيناته في مجموعة واحدة من ثمانٍ. ما تغطيته؟ وهل خسارته بالضرورة سيئة؟

<details>
<summary>الحل</summary>

التغطية 1 من 8. والخسارة قد تبدو جيدة إذا كان المميز لا يكشف هذا النمط، وهذا سبب خطورة الانهيار.

</details>

**3.** لماذا GAN أسرع في التوليد من الانتشار؟

<details>
<summary>الحل</summary>

لأن العينة مرور واحد عبر المولد، بينما الانتشار يحتاج عشرات المرورات لإزالة الضجيج تدريجيًا.

</details>

## الخلاصة

- GAN: مولد يخدع ومميز يكشف، يتدربان بالتناوب.
- المطلوب توازن، لا أدنى خسارة، فالتدريب غير مستقر.
- انهيار الأنماط يفقد التنوع؛ قس التغطية.
- قسنا: GAN صغيرة غطت المجموعات الثماني بعد 3000 خطوة.

## المراجع

1. Goodfellow et al. (2014)، [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
2. Arjovsky, Chintala & Bottou (2017)، [Wasserstein GAN](https://arxiv.org/abs/1701.07875)
3. Karras, Laine & Aila (2018)، [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/03-gans.md) · [السابق: Autoencoders وVAE](../12-generative-ai/02-autoencoders.md) · [التالي: نماذج الانتشار](../12-generative-ai/04-diffusion.md)
<!-- /nav -->
