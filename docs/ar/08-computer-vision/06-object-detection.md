<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/06-object-detection.md) · [السابق: نقل التعلم](../08-computer-vision/05-transfer-learning.md) · [التالي: تجزئة الصور](../08-computer-vision/07-segmentation.md)
<!-- /nav -->

# كشف الأجسام

## ماذا ستتعلم

- الفرق بين التصنيف والكشف: ماذا وأين.
- الصندوق المحيط ومقياس IoU.
- كبت القيم غير العظمى (NMS)، وفكرة YOLO وأمثاله.

## المشكلة

التصنيف يقول «في الصورة قطة». لكن السيارة ذاتية القيادة تحتاج إلى أكثر: أين المشاة بالضبط؟ كم عددهم؟ والمتجر الآلي يحتاج إلى معرفة أي منتج في أي رف. الكشف يجيب عن السؤالين معًا: ما الشيء، وأين هو، لكل شيء في الصورة.

## مثال من الحياة

لعبة «أين الكلب؟» في كتب الأطفال. الطفل لا يكتفي بقول «هناك كلب»، بل يضع إصبعه عليه. وإذا أشار ثلاثة أطفال إلى الكلب نفسه، نحسبه كلبًا واحدًا لا ثلاثة. هذا تمامًا ما يفعله الكشف ثم NMS.

## الفكرة بالرسم

```mermaid
flowchart LR
    I["الصورة"] --> B["شبكة التفافية"]
    B --> C["رأس الفئة: ما الشيء؟"]
    B --> R["رأس الصندوق: x0, y0, x1, y1"]
    C & R --> N["NMS: احذف الصناديق المكررة"]
```

## الشرح

**الصندوق والتقييم.** نصف موضع الشيء بصندوق محيط: الزاوية العليا اليسرى $(x_0, y_0)$ والسفلى اليمنى $(x_1, y_1)$. لنقيس جودة صندوق متوقع نستخدم IoU: مساحة تقاطعه مع الصندوق الصحيح مقسومة على مساحة اتحادهما. يساوي 1 للتطابق التام و0 لعدم التداخل. العرف أن الكشف صحيح إذا كان IoU أكبر من 0.5 والفئة صحيحة.

**شيء واحد.** إذا كان في كل صورة شيء واحد، يكفي رأسان فوق الشبكة الالتفافية: رأس يصنّف، ورأس يتنبأ بأربعة أرقام للصندوق، ندربهما معًا بمجموع خسارتين: الانتروبيا المتقاطعة للفئة، والخطأ المطلق للصندوق. هذا ما نبنيه على صور الأشكال المصنوعة: مربع أو دائرة أو مثلث في موضع وحجم عشوائيين، مع ضجيج قوي.

**أشياء كثيرة.** الكاشفات الحقيقية مثل YOLO تقسم الصورة إلى شبكة خلايا، وكل خلية تتنبأ بعدة صناديق مع ثقة وفئة. النتيجة مئات الصناديق، كثير منها حول الشيء نفسه. هنا يأتي **NMS**: رتب الصناديق بالثقة، وخذ الأعلى، واحذف كل صندوق يتداخل معه بـIoU فوق عتبة، وكرر مع الباقي.

## احسبها بيدك

صندوق صحيح $(0, 0, 2, 2)$ ومتوقع $(1, 1, 3, 3)$. التقاطع مربع من $(1,1)$ إلى $(2,2)$ مساحته 1. كل صندوق مساحته 4، فالاتحاد $4 + 4 - 1 = 7$. إذن IoU يساوي $1/7 = 0.14$: إزاحة نصف الصندوق تُسقط IoU كثيرًا. والمقياس لا يتغير بتكبير الصورة، لأن البسط والمقام يتضاعفان معًا.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from labs.shapes import KINDS, dataset, iou, nms

print("IoU of (0,0,2,2) and (1,1,3,3):", round(float(iou([0, 0, 2, 2], [1, 1, 3, 3])), 3))
candidates = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [60, 60, 90, 90], [11, 9, 49, 51]])
confidence = np.array([0.9, 0.75, 0.8, 0.6])
print("NMS keeps boxes:", nms(candidates, confidence, threshold=0.5))

images, labels, boxes, _ = dataset(3000, 32, seed=0, noise=0.6)
test_images, test_labels, test_boxes, _ = dataset(500, 32, seed=1, noise=0.6)
X, Y, B = torch.tensor(images), torch.tensor(labels), torch.tensor(boxes)

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        self.kind = nn.Linear(64 * 4 * 4, len(KINDS))
        self.box = nn.Linear(64 * 4 * 4, 4)
    def forward(self, x):
        h = self.body(x)
        return self.kind(h), torch.sigmoid(self.box(h))   # الصندوق بين 0 و1 نسبة إلى حجم الصورة

torch.manual_seed(0)
detector = Detector()
optimizer = torch.optim.Adam(detector.parameters(), 2e-3)
for epoch in range(8):
    shuffle = torch.randperm(len(X))
    for i in range(0, len(X), 64):
        j = shuffle[i:i + 64]
        kind, box = detector(X[j])
        loss = nn.functional.cross_entropy(kind, Y[j]) + 5 * nn.functional.l1_loss(box, B[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    kind, box = detector(torch.tensor(test_images))
overlap = iou(box.numpy(), test_boxes)
right_kind = kind.argmax(1).numpy() == test_labels
print("class accuracy above 85%:", right_kind.mean() > 0.85)
print("mean IoU above 0.7:", overlap.mean() > 0.7)
print("correct detections (right class and IoU > 0.5) above 85%:", (right_kind & (overlap > 0.5)).mean() > 0.85)
```

```text
IoU of (0,0,2,2) and (1,1,3,3): 0.143
NMS keeps boxes: [0, 2]
class accuracy above 85%: True
mean IoU above 0.7: True
correct detections (right class and IoU > 0.5) above 85%: True
```

NMS أبقى الصندوق الأعلى ثقة، وحذف الصندوقين المتداخلين معه، وأبقى الصندوق البعيد. والكاشف الصغير، بعد ثماني دورات على 3000 صورة مشوشة، صنّف 93% من صور الاختبار صحيحًا على جهازنا، بمتوسط IoU قدره 0.78، و90% من الكشوف صحيحة بالفئة والموضع معًا.

## أخطاء شائعة

- **الخلط بين صيغ الصناديق.** بعض المكتبات تستخدم (المركز، العرض، الارتفاع) وبعضها الزاويتين.
- **صناديق بالبكسل مع خسارة مصممة لقيم بين 0 و1.**
- **نسيان NMS.** الكاشف يرسم عدة صناديق حول الشيء الواحد.
- **عتبة NMS صغيرة جدًا.** تحذف أشياء متجاورة حقيقية، مثل أشخاص في زحام.
- **التقييم بالدقة وحدها.** الكشف يحتاج إلى IoU ومتوسط الدقة (mAP).

## تمارين

**1.** احسب IoU للصندوقين $(0, 0, 4, 4)$ و$(2, 0, 6, 4)$.

<details>
<summary>الحل</summary>

التقاطع $2 \times 4 = 8$، والاتحاد $16 + 16 - 8 = 24$، فـIoU يساوي $1/3$.

</details>

**2.** حوّل الصندوق بالمركز $(5, 5)$ والعرض 4 والارتفاع 2 إلى صيغة الزاويتين.

<details>
<summary>الحل</summary>

$(5 - 2, 5 - 1, 5 + 2, 5 + 1) = (3, 4, 7, 6)$.

</details>

**3.** لماذا ضربنا خسارة الصندوق في 5؟

<details>
<summary>الحل</summary>

لأن الخطأ المطلق للصندوق بين 0 و1 صغير مقارنة بالانتروبيا المتقاطعة، فالوزن يوازن بين المهمتين كي لا تتجاهل الشبكة الصندوق.

</details>

## الخلاصة

- الكشف: فئة وصندوق لكل شيء.
- IoU يقيس تطابق الصناديق، والكشف الصحيح عادة IoU > 0.5.
- NMS يحذف الصناديق المكررة حول الشيء نفسه.
- كاشفنا الصغير: 93% فئة و0.78 IoU على صور مشوشة.

## المراجع

1. Redmon et al. (2015)، [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640)
2. Ren et al. (2015)، [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497)
3. Lin et al. (2014)، [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/06-object-detection.md) · [السابق: نقل التعلم](../08-computer-vision/05-transfer-learning.md) · [التالي: تجزئة الصور](../08-computer-vision/07-segmentation.md)
<!-- /nav -->
