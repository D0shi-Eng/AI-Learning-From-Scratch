<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/07-segmentation.md) · [السابق: كشف الأجسام](../08-computer-vision/06-object-detection.md) · [التالي: Vision Transformer](../08-computer-vision/08-vision-transformers.md)
<!-- /nav -->

# تجزئة الصور

## ماذا ستتعلم

- التجزئة: تصنيف كل بكسل.
- معمارية U-Net: تصغير ثم تكبير مع وصلات تخطٍ.
- لماذا دقة البكسلات مضللة، وIoU وDice أصدق.

## المشكلة

الصندوق لا يكفي دائمًا. الطبيب يحتاج إلى حدود الورم بالضبط ليحسب حجمه، وتطبيق إزالة الخلفية يحتاج إلى معرفة أي بكسل ينتمي إلى الشخص. هنا نحتاج إلى خريطة بحجم الصورة نفسها، تقول لكل بكسل إلى أي شيء ينتمي.

## مثال من الحياة

كتاب تلوين: الرسام لا يضع صندوقًا حول التفاحة، بل يلون كل نقطة داخل حدودها بالأحمر، ويترك ما خارجها. الشبكة تلوّن كل بكسل بلون فئته.

## الفكرة بالرسم

```mermaid
flowchart TB
    I["1 × 32 × 32"] --> D1["التفاف: 16 × 32 × 32"]
    D1 -->|"تجميع"| D2["32 × 16 × 16: سياق أوسع"]
    D2 -->|"تكبير"| U["16 × 32 × 32"]
    D1 -->|"وصلة تخطٍ: التفاصيل الدقيقة"| C["دمج: 32 × 32 × 32"]
    U --> C
    C --> O["قناع 1 × 32 × 32"]
```

## الشرح

**الطريق النازل والصاعد.** التجميع يعطي سياقًا أوسع لكنه يفقد الدقة المكانية: بعد تجميعين، كل خانة تمثل 4 × 4 بكسلات. والتجزئة تحتاج إلى جواب لكل بكسل. U-Net تحل ذلك: نصف ينزل بالتجميع ليفهم السياق، ونصف يصعد بالتكبير (التفاف منقول) ليعيد الحجم الأصلي.

**وصلات التخطي.** التكبير وحده يعطي حدودًا ضبابية، لأن التفاصيل ضاعت في النزول. الحل أن ننسخ خرائط الطبقات النازلة وندمجها مع الصاعدة بالحجم نفسه. الطبقة الصاعدة تأخذ «ماذا» من الطريق العميق، و«أين بالضبط» من وصلة التخطي. ونخرج لكل بكسل رقمًا، ندربه بالانتروبيا الثنائية مقابل القناع الصحيح.

**التقييم.** دقة البكسلات، أي نسبة البكسلات الصحيحة، مضللة: إذا كان الشكل يغطي 10% من الصورة، فنموذج يقول «خلفية» لكل بكسل يحصل على 90%. IoU للقناع يحسب التقاطع على الاتحاد بين البكسلات المتوقعة والصحيحة. وDice قريب منه: $2|A \cap B| / (|A| + |B|)$.

**المقارنة.** هل نحتاج إلى شبكة أصلًا؟ الشكل أفتح من الخلفية، فلماذا لا نأخذ كل بكسل أفتح من 0.5؟ مع ضجيج قوي، كثير من بكسلات الخلفية تتجاوز العتبة. الشبكة تنظر إلى الجيران، فتعرف أن البكسل الفاتح وحيدًا في الخلفية ضجيج.

## احسبها بيدك

قناع صحيح فيه 100 بكسل، ومتوقع فيه 90 بكسلًا، منها 80 صحيحة. التقاطع 80، والاتحاد $100 + 90 - 80 = 110$، فـIoU يساوي 0.73، وDice يساوي $2 \times 80 / 190 = 0.84$. والصورة 32 × 32 = 1024 بكسلًا، والأخطاء $20 + 10 = 30$ بكسلًا، فدقة البكسلات $994 / 1024 = 97\%$: رقم يبدو ممتازًا لقناع متوسط.

## جرّبها بالكود

```python
import torch
from torch import nn
from labs.shapes import dataset

images, _, _, masks = dataset(3000, 32, seed=0, noise=0.6)
test_images, _, _, test_masks = dataset(500, 32, seed=1, noise=0.6)
X, M = torch.tensor(images), torch.tensor(masks).unsqueeze(1)
truth = torch.tensor(test_masks) > 0

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.down2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.out = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))
    def forward(self, x):
        fine = self.down1(x)
        coarse = self.down2(fine)
        return self.out(torch.cat([fine, self.up(coarse)], dim=1))   # وصلة التخطي

def scores(predicted):
    inter = (predicted & truth).sum((1, 2)).float()
    union = (predicted | truth).sum((1, 2)).float()
    return (inter / union).mean().item(), (predicted == truth).float().mean().item()

torch.manual_seed(0)
unet = UNet()
optimizer = torch.optim.Adam(unet.parameters(), 2e-3)
for epoch in range(3):
    shuffle = torch.randperm(len(X))
    for i in range(0, len(X), 64):
        j = shuffle[i:i + 64]
        loss = nn.functional.binary_cross_entropy_with_logits(unet(X[j]), M[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    network_iou, network_pixels = scores(unet(torch.tensor(test_images))[:, 0] > 0)
threshold_iou, threshold_pixels = scores(torch.tensor(test_images[:, 0]) > 0.5)
empty_iou, empty_pixels = scores(torch.zeros_like(truth))
print(f"U-Net: {sum(p.numel() for p in unet.parameters())} weights; IoU above 0.8: {network_iou > 0.8}; pixel accuracy above 95%: {network_pixels > 0.95}")
print(f"threshold at 0.5: IoU below 0.5: {threshold_iou < 0.5}")
print(f"all background: IoU {empty_iou:.1f}, pixel accuracy {empty_pixels:.0%}")
```

```text
U-Net: 11505 weights; IoU above 0.8: True; pixel accuracy above 95%: True
threshold at 0.5: IoU below 0.5: True
all background: IoU 0.0, pixel accuracy 88%
```

قناع «كل شيء خلفية» حصل على دقة بكسلات عالية وIoU صفر: هذا سبب عدم الوثوق بدقة البكسلات. والعتبة البسيطة فشلت مع الضجيج، فكان IoU على جهازنا 0.30. أما U-Net الصغيرة، بـ11,505 وزنًا وثلاث دورات فقط، فوصلت إلى IoU قدره 0.90.

## أخطاء شائعة

- **الحكم بدقة البكسلات.** الخلفية تهيمن على العدد.
- **حذف وصلات التخطي.** الحدود تصير ضبابية.
- **عدم تطابق الأحجام عند الدمج.** صورة بعرض فردي تفقد بكسلًا عند التجميع ولا تعود بالتكبير.
- **تغيير حجم القناع بالاستيفاء الخطي.** يخلق قيمًا بين الفئات؛ استخدم أقرب جار.
- **فئات غير متوازنة دون وزن في الخسارة.** الأشياء الصغيرة تُتجاهل.

## تمارين

**1.** احسب Dice لقناعين: الصحيح 50 بكسلًا، والمتوقع 50، والتقاطع 40.

<details>
<summary>الحل</summary>

$2 \times 40 / 100 = 0.8$، وIoU يساوي $40 / 60 = 0.67$.

</details>

**2.** ما حجم مخرج `ConvTranspose2d(32, 16, 2, stride=2)` لمدخل 32 × 16 × 16؟

<details>
<summary>الحل</summary>

16 × 32 × 32: يضاعف الطول والعرض.

</details>

**3.** لماذا تفشل العتبة البسيطة مع الضجيج وتنجح الشبكة؟

<details>
<summary>الحل</summary>

العتبة تحكم على كل بكسل وحده، والشبكة ترى الجيران، فتعرف أن البكسل الفاتح المعزول ضجيج وأن الشكل منطقة متصلة.

</details>

## الخلاصة

- التجزئة تصنّف كل بكسل.
- U-Net: نزول للسياق، وصعود للحجم، ووصلات تخطٍ للتفاصيل.
- قِس بـIoU أو Dice لا بدقة البكسلات.
- على أشكال مشوشة: العتبة 0.30، وU-Net صغيرة 0.90.

## المراجع

1. Ronneberger, Fischer & Brox (2015)، [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
2. Long, Shelhamer & Darrell (2014)، [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038)
3. Kirillov et al. (2023)، [Segment Anything](https://arxiv.org/abs/2304.02643)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/07-segmentation.md) · [السابق: كشف الأجسام](../08-computer-vision/06-object-detection.md) · [التالي: Vision Transformer](../08-computer-vision/08-vision-transformers.md)
<!-- /nav -->
