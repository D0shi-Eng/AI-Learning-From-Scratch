<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/02-autoencoders.md) · [السابق: ما معنى التوليد؟](../12-generative-ai/01-what-is-generative.md) · [التالي: GAN](../12-generative-ai/03-gans.md)
<!-- /nav -->

# Autoencoders وVAE

## ماذا ستتعلم

- المشفر التلقائي: يضغط البيانات إلى بضعة أرقام ثم يعيد بناءها.
- المشفر التلقائي التبايني (VAE): فضاء كامن منتظم يمكن أخذ عينات منه.
- تدريب الاثنين على الأرقام المكتوبة، ورسم أرقام جديدة.

## المشكلة

صورة الرقم فيها 64 بكسلًا، لكن ما يميزها أقل بكثير: أي رقم هو، وميل الخط، وسمكه. لو وجدنا هذه «الأسباب» القليلة، لاستطعنا وصف الصورة ببضعة أرقام، ثم توليد صور جديدة باختيار أرقام جديدة. المشفر التلقائي يتعلم هذا الضغط وحده، دون أي تصنيف.

## مثال من الحياة

رسام كاريكاتير يرسم وجهًا بخمسة خطوط، ونعرف صاحبه فورًا. استخلص الملامح الأساسية وتجاهل الباقي. ولو طلبنا منه وجهًا جديدًا، يغير خطًا أو اثنين: أنف أطول، عينان أوسع، ويبقى وجهًا مقنعًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["صورة: 64 رقمًا"] --> E["المشفر"]
    E --> Z["الكامن: 2 رقمان"]
    Z --> D["المفكك"]
    D --> R["إعادة البناء: 64 رقمًا"]
    N["VAE: عينة من N(0,1)"] -.-> D
```

## الشرح

**المشفر التلقائي.** شبكتان: المشفر يحول الصورة إلى متجه صغير $z$ (الفضاء الكامن)، والمفكك يعيد بناء الصورة من $z$. التدريب: نقلل الفرق بين الصورة الأصلية والمعاد بناؤها. لأن $z$ صغير، يجب أن يحتفظ بأهم المعلومات فقط. هذا تعميم غير خطي لتحليل المكونات الرئيسية (PCA) الذي رأيناه في الوحدة 05.

**لماذا لا يولد جيدًا؟** المشفر العادي يضع كل صورة في نقطة، والنقاط قد تتبعثر في الفضاء الكامن بفجوات بينها. إذا اخترنا نقطة عشوائية في فجوة، فالمفكك لم يرَ مثلها في التدريب، ويخرج شيئًا بلا معنى.

**VAE.** المشفر التباينى لا يعطي نقطة بل توزيعًا: متوسطًا وانحرافًا، ونأخذ $z$ عينة منه. وفي الخسارة حد ثانٍ هو انحراف كولباك-لايبلر (KL)، يدفع كل هذه التوزيعات نحو توزيع طبيعي قياسي $N(0, 1)$. النتيجة فضاء كامن ممتلئ بلا فجوات: أي نقطة من $N(0, 1)$ تقابل صورة معقولة. لتوليد صورة جديدة، نسحب $z$ من $N(0, 1)$ ونمرره إلى المفكك.

**حيلة إعادة المعاملة.** أخذ عينة عشوائية لا يمرر التدرج. الحل: $z = \mu + \sigma \cdot \epsilon$ حيث $\epsilon$ عينة من $N(0, 1)$ لا تعتمد على أي وزن. التدرج يمر عبر $\mu$ و$\sigma$ عاديًا. وVAE هو أساس نماذج الصور الحديثة أيضًا: Stable Diffusion يعمل في الفضاء الكامن لمشفر تلقائي، لا على البكسلات مباشرة.

## احسبها بيدك

حد KL لبعد واحد بمتوسط $\mu$ ولوغاريتم تباين $\ell$: $-\frac{1}{2}(1 + \ell - \mu^2 - e^{\ell})$. إذا كان $\mu = 0$ و$\ell = 0$ (أي $N(0, 1)$ تمامًا): $-\frac{1}{2}(1 + 0 - 0 - 1) = 0$. إذا كان $\mu = 2$ و$\ell = 0$: $-\frac{1}{2}(1 - 4 - 1) = 2$. الابتعاد عن الصفر يكلف، فتتجمع الصور قرب المركز.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = torch.tensor(load_digits().data / 16, dtype=torch.float32)

class AutoEncoder(nn.Module):
    def __init__(self, latent=2, variational=False):
        super().__init__()
        self.variational = variational
        self.encode = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * latent if variational else latent))
        self.decode = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
    def forward(self, x):
        if not self.variational:
            return self.decode(self.encode(x)), torch.zeros(())
        mean, log_var = self.encode(x).chunk(2, -1)
        z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()         # حيلة إعادة المعاملة
        kl = -0.5 * (1 + log_var - mean ** 2 - log_var.exp()).sum(-1).mean()
        return self.decode(z), kl

def train(model, steps=3000):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for step in range(steps):
        x = X[torch.randint(0, len(X), (128,))]
        rebuilt, kl = model(x)
        loss = nn.functional.binary_cross_entropy(rebuilt, x, reduction="sum") / len(x) + kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

torch.manual_seed(0)
ae = train(AutoEncoder())
torch.manual_seed(0)
vae = train(AutoEncoder(variational=True))
pca = PCA(2).fit(X.numpy())
with torch.no_grad():
    ae_error = ((ae(X)[0] - X) ** 2).mean().item()
pca_error = ((pca.inverse_transform(pca.transform(X.numpy())) - X.numpy()) ** 2).mean()
print("rebuild error with 2 numbers: autoencoder below PCA:", ae_error < pca_error)

def nearest_distance(images):
    return torch.cdist(torch.as_tensor(images), X).min(1).values.mean().item()

torch.manual_seed(1)
with torch.no_grad():
    from_vae = vae.decode(torch.randn(300, 2))
    codes = ae.encode(X)
    from_ae = ae.decode(torch.randn(300, 2) * codes.std(0) * 3)        # نقاط عشوائية بالمدى نفسه تقريبًا
noise = torch.rand(300, 64)
distances = {name: nearest_distance(images) for name, images in (("vae", from_vae), ("plain", from_ae), ("noise", noise))}
print("distance to the nearest real digit: VAE samples closer than plain-autoencoder random points:", distances["vae"] < distances["plain"])
print("VAE samples less than half the distance of random noise:", distances["vae"] < distances["noise"] / 2)
```

```text
rebuild error with 2 numbers: autoencoder below PCA: True
distance to the nearest real digit: VAE samples closer than plain-autoencoder random points: True
VAE samples less than half the distance of random noise: True
```

والآن نرسم ثلاث عينات من VAE. الرسم يتأثر بفروق الحساب العشري الصغيرة بين الأجهزة، فهذا مخرج جهازنا مع المسافات نفسها:

<!-- skip: the drawings depend on floating-point details of the machine -->
```python
print({name: round(value, 2) for name, value in distances.items()})
for image in from_vae[:3]:
    print("\n".join("   " + "".join(" .:-=+*#@"[int(v * 8.99)] for v in row) for row in image.reshape(8, 8)))
    print()
```

```text
{'vae': 1.14, 'plain': 1.48, 'noise': 3.55}
     :#*.  
     ##+*  
    :@:.*. 
    -#. =- 
    -*  += 
    .#  *- 
     #+=#. 
     :##-  

     =##-  
    .#=+#  
    :*:=*. 
     =+#*: 
      ..#- 
        *- 
     =:-#: 
     =@@=  

     -##-  
    .#+++  
    :*:-=  
    .+*#+  
     :=+*. 
     :..*- 
     =--*- 
     -##+. 
```

```text
-
```

بضغط الصورة إلى رقمين فقط، يعيد المشفر التلقائي بناءها أفضل من PCA بالعدد نفسه، لأنه غير خطي. وفي التوليد، عينات VAE من $N(0, 1)$ أقرب إلى أرقام حقيقية من نقاط عشوائية في فضاء المشفر العادي، وأقرب بكثير من الضجيج. والرسوم الثلاثة أرقام جديدة لم تكن في البيانات. ضبابيتها عيب معروف في VAE: الخسارة تكافئ المتوسط، والمتوسط ضبابي.

## أخطاء شائعة

- **فضاء كامن كبير جدًا.** المشفر ينسخ الصورة بلا ضغط مفيد.
- **التوليد من مشفر تلقائي عادي بنقاط عشوائية.** الفجوات تعطي صورًا بلا معنى.
- **نسيان حد KL في VAE.** يصير مشفرًا عاديًا.
- **وزن KL كبير جدًا.** يتجاهل المشفر المدخل، وكل العينات متشابهة.
- **تقييم المشفر بالخسارة دون رؤية العينات.** انظر إلى ما يرسمه.

## تمارين

**1.** احسب حد KL لبعد واحد بـ$\mu = 1$ و$\ell = 0$.

<details>
<summary>الحل</summary>

$-\frac{1}{2}(1 + 0 - 1 - 1) = 0.5$.

</details>

**2.** بكم مرة يضغط مشفرنا الصورة؟

<details>
<summary>الحل</summary>

من 64 رقمًا إلى 2: 32 مرة.

</details>

**3.** لماذا نحتاج إلى حيلة إعادة المعاملة؟

<details>
<summary>الحل</summary>

لأن أخذ عينة لا يمرر تدرجًا إلى المتوسط والانحراف؛ كتابتها $\mu + \sigma \epsilon$ تجعلها عملية حسابية عادية.

</details>

## الخلاصة

- المشفر التلقائي يضغط إلى فضاء كامن صغير ثم يعيد البناء.
- VAE يجعل الفضاء الكامن منتظمًا بحد KL، فيمكن التوليد منه.
- قسنا: المشفر أفضل من PCA برقمين، وعينات VAE أقرب إلى الأرقام الحقيقية.
- عيب VAE الضبابية، وهو أساس الفضاء الكامن في نماذج الصور الحديثة.

## المراجع

1. Hinton & Salakhutdinov (2006)، [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647)
2. Kingma & Welling (2013)، [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
3. Rombach et al. (2021)، [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/02-autoencoders.md) · [السابق: ما معنى التوليد؟](../12-generative-ai/01-what-is-generative.md) · [التالي: GAN](../12-generative-ai/03-gans.md)
<!-- /nav -->
