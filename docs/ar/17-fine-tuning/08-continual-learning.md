<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/08-continual-learning.md) · [السابق: التقطير](../17-fine-tuning/07-distillation.md) · [التالي: دمج النموذج ونشره](../17-fine-tuning/09-merge-and-publish.md)
<!-- /nav -->

# النسيان والتعلم المستمر

## ماذا ستتعلم

- النسيان الكارثي: لماذا ينسى النموذج ما تعلمه عندما يتعلم شيئًا جديدًا.
- قياس النسيان بخسارة التدريب المسبق.
- الإعادة: خلط بيانات قديمة مع الجديدة، وثمنها.

## المشكلة

كل طرق الضبط التي رأيناها تحسن المهمة الجديدة. لكن الشبكة لا تملك مكانًا منفصلًا لكل مهارة: الأوزان نفسها تحمل كل شيء. حين نغيرها من أجل مهمة، نغير أيضًا ما كانت تعرفه. في تجاربنا السابقة ارتفعت خسارة النموذج على ويكيبيديا بعد كل ضبط. هذا الدرس يقيس ذلك ويعالجه.

## مثال من الحياة

شخص يتعلم لغة ثانية بكثافة لسنة ولا يستخدم لغته الأولى. يعود فيجد بعض الكلمات صارت بعيدة. لو خصص كل يوم ساعة للغته الأولى أثناء التعلم، لبقيت حاضرة، لكن تعلمه الجديد سيكون أبطأ قليلًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    B["نموذج يعرف اللغة"] -->|"ضبط على المهمة وحدها"| F["المهمة ✓ واللغة ✗"]
    B -->|"ضبط مع إعادة نص قديم"| R["المهمة ✓ واللغة ✓"]
```

## الشرح

**لماذا يحدث؟** التدرج يدفع الأوزان في الاتجاه الذي يخفض خسارة الدفعة الحالية فقط. لا شيء في الخسارة يقول «لا تفسد ما كان صحيحًا». إذا كانت المهمة الجديدة لا تحتاج إلى مهارة قديمة، فالتدريب لا يحرسها، وتنحرف الأوزان التي تحملها.

**القياس.** نقيس الخسارة على ملفات التحقق العربية والإنجليزية من التدريب المسبق، قبل الضبط وبعده. في الدرس الرابع رأينا أن الضبط الكامل رفعها من 3.94 إلى 4.11 في العربية. ورأينا شيئًا غير متوقع: LoRA بمعدل 0.001 رفعتها أكثر، إلى نحو 4.4، أي أن تدريب معاملات أقل لا يعني بالضرورة نسيانًا أقل. ما يحدد النسيان هو حجم التغيير في سلوك النموذج، لا عدد المعاملات التي تغيرت. وLoRA بمعدل 0.0003 نسيت أقل بكثير، لكن دقتها على المهمة نقصت.

**الإعادة.** أبسط علاج وأقواه: نضيف إلى كل خطوة دفعة من نص التدريب المسبق، ونجمع خسارتها مع خسارة المهمة بوزن. فيتعلم النموذج المهمة وهو مستمر في التدرب على اللغة. هذا ما تفعله المختبرات الكبيرة حين تخلط بيانات التدريب المسبق في الضبط.

**علاجات أخرى.** EWC يحسب أهمية كل وزن للمهمة القديمة ويعاقب تغييره. ومعدل تعلم أصغر وخطوات أقل يقللان التغيير كله، لكنهما يقللان التعلم أيضًا. وLoRA بمعدل معتدل مع دمج قابل للفصل تسمح بالرجوع إلى النموذج الأصلي في أي وقت.

## احسبها بيدك

الخسارة العربية 3.94 قبل الضبط و4.11 بعده. الفرق 0.17. معناه أن احتمال الرمز الصحيح في النص العربي صار أصغر بمعامل $e^{0.17} = 1.19$، أي أن النموذج صار أسوأ بنحو 19% في التنبؤ بالعربية. وبعد الضبط مع الإعادة بوزن 1 صارت 3.94، فالمعامل $e^{0.0} = 1$: لا نسيان مقيس.

## جرّبها بالكود

نرى النسيان أولًا في شبكة صغيرة جدًا. المهمة أ في نصف المستوى الأيسر، والمهمة ب في الأيمن، وقاعدتاهما متعاكستان. شبكة واحدة تستطيع حل الاثنتين، لكن هل تحتفظ بالأولى إذا تعلمت الثانية بعدها؟

```python
import torch
from torch import nn

torch.manual_seed(0)
def task(side, flip, n=400):
    x = torch.randn(n, 2) + torch.tensor([1.5 * side, 0.0])
    return x, ((x[:, 1] > 0) ^ flip).long()

a, b = task(-1, False), task(1, True)
def accuracy(net, data):
    return f"{(net(data[0]).argmax(1) == data[1]).float().mean().item():.0%}"

def train(net, batches, steps=300):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(steps):
        loss = sum(nn.functional.cross_entropy(net(x), y) for x, y in batches)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

for name, second in (("B alone", [b]), ("B with A replayed", [b, a])):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
    train(net, [a])
    before = accuracy(net, a)
    train(net, second)
    print(f"{name:18} A before={before} A after={accuracy(net, a)} B={accuracy(net, b)}")
```

```text
B alone            A before=100% A after=13% B=100%
B with A replayed  A before=100% A after=91% B=92%
```

بدون إعادة نسيت الشبكة أغلب المهمة أ، فصارت تجيب عكسها. ومع الإعادة احتفظت بالاثنتين فوق 90%، لكن المهمة ب نفسها نقصت قليلًا: المنطقتان متقاربتان، والشبكة تقسم قدرتها بينهما. والآن نموذجنا الحقيقي: نضبطه على مهمتي التعليمات مع إعادة نص ويكيبيديا بثلاثة أوزان.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from torch.nn import functional as F
from labs.llm.finetune import accuracy, batch, masked_loss, task_data
from labs.llm.report import load, language_losses, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
base, _ = load("runs/10m/best.pt", "cuda")
print("before tuning:", language_losses(base, data, "cuda"))
for replay in (0.0, 0.5, 1.0):
    torch.manual_seed(0)
    model = copy.deepcopy(base).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(0)
    for step in range(600):
        x, y, m = batch([train[i] for i in rng.integers(0, len(train), 32)], tok, 256, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = masked_loss(model, x, y, m)
            if replay:
                chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, 16)]).astype(np.int64)).cuda()
                loss = loss + replay * F.cross_entropy(model(chunk[:, :-1]).float().transpose(1, 2), chunk[:, 1:])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"replay={replay}: accuracy={accuracy(model, tok, test, 'cuda'):.3f} pre-training loss={language_losses(model, data, 'cuda')}")
```

```text
before tuning: {'ar': 3.941, 'en': 3.064}
replay=0.0: accuracy=0.837 pre-training loss={'ar': 4.114, 'en': 3.235}
replay=0.5: accuracy=0.790 pre-training loss={'ar': 3.95, 'en': 3.064}
replay=1.0: accuracy=0.773 pre-training loss={'ar': 3.945, 'en': 3.061}
```

الإعادة أعادت خسارة ويكيبيديا إلى ما كانت عليه قبل الضبط تقريبًا. والثمن نقص في دقة المهمة بعدة نقاط، في تشغيل واحد لكل وزن. هذه المفاضلة حقيقية: تقرر أنت كم يهمك ما كان النموذج يعرفه مقابل المهمة الجديدة.

## أخطاء شائعة

- **قياس المهمة الجديدة وحدها.** النسيان لا يظهر إلا إذا قسته.
- **افتراض أن LoRA لا تنسى.** قسنا العكس بمعدل تعلم كبير.
- **الإعادة من بيانات تختلف عن التدريب المسبق.** يتعلم النموذج توزيعًا ثالثًا بدل أن يحافظ على الأول.
- **وزن إعادة كبير جدًا.** يبطئ تعلم المهمة الجديدة بلا داع.
- **ضبط متتابع على مهام كثيرة دون قياس كل المهام القديمة بعد كل مرحلة.**

## تمارين

**1.** خسارة إنجليزية من 3.06 إلى 3.24. بأي معامل صار احتمال الرمز الصحيح أصغر؟

<details>
<summary>الحل</summary>

$e^{0.18} \approx 1.20$، أي أصغر بنحو 20%.

</details>

**2.** لماذا نسيت LoRA بمعدل 0.001 أكثر من الضبط الكامل بمعدل 0.0001؟

<details>
<summary>الحل</summary>

لأن حجم التغيير في سلوك النموذج هو المهم. المعدل الكبير جعل التعديل المنخفض الرتبة يغير مخرجات الانتباه كثيرًا، حتى بمعاملات قليلة.

</details>

**3.** كيف تضيف الإعادة إلى ضبط LoRA؟

<details>
<summary>الحل</summary>

بالطريقة نفسها: دفعة نص من التدريب المسبق في كل خطوة، تُجمع خسارتها بوزن. والتدرجات تذهب إلى معاملات LoRA وحدها.

</details>

## الخلاصة

- الضبط يغير الأوزان المشتركة فينسى النموذج ما لا تحرسه الخسارة.
- قِس خسارة التدريب المسبق قبل الضبط وبعده.
- عدد المعاملات المدربة لا يحدد النسيان، حجم التغيير يحدده.
- الإعادة أعادت خسارة ويكيبيديا إلى قيمتها الأصلية مقابل نقاط قليلة من دقة المهمة.

## المراجع

1. McCloskey & Cohen (1989)، [Catastrophic Interference in Connectionist Networks](https://doi.org/10.1016/S0079-7421%2808%2960536-8)
2. Kirkpatrick et al. (2017)، [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796)
3. Biderman et al. (2024)، [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/08-continual-learning.md) · [السابق: التقطير](../17-fine-tuning/07-distillation.md) · [التالي: دمج النموذج ونشره](../17-fine-tuning/09-merge-and-publish.md)
<!-- /nav -->
