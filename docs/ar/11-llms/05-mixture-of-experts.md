<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/05-mixture-of-experts.md) · [السابق: KV Cache](../11-llms/04-kv-cache.md) · [التالي: قوانين التوسع](../11-llms/06-scaling-laws.md)
<!-- /nav -->

# خليط الخبراء MoE

## ماذا ستتعلم

- فكرة خليط الخبراء: نموذج كبير لا يُستعمل منه إلا جزء لكل رمز.
- الموجه (router) واختيار أفضل خبير أو خبيرين.
- تجربة: انهيار الموجه إلى خبير واحد، وإصلاحه بخسارة التوازن.

## المشكلة

النموذج الأكبر يعرف أكثر، لكن كل معامل إضافي يُحسب لكل رمز، فالكلفة تكبر مع الحجم. فكرة خليط الخبراء (MoE): نستبدل الشبكة الأمامية في كل كتلة بعدة شبكات «خبراء»، وموجه صغير يختار لكل رمز خبيرًا أو اثنين فقط. فيكون للنموذج معاملات كثيرة جدًا، لكن الحساب لكل رمز صغير. Mixtral وDeepSeek-V3 وكثير من النماذج الكبيرة اليوم مبنية هكذا.

## مثال من الحياة

مستشفى فيه عشرات الأطباء المتخصصين. لا يفحص كل مريض عند كل الأطباء، بل يوجهه موظف الاستقبال إلى طبيب أو اثنين حسب حالته. المستشفى يملك خبرة هائلة، لكن كل زيارة تكلف وقت طبيبين فقط. والمشكلة المعروفة: لو صار الموظف يرسل الجميع إلى طبيب واحد مشهور، سيزدحم ويبقى الآخرون بلا عمل.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["تمثيل الرمز"] --> R["الموجه: احتمال لكل خبير"]
    R -->|"أعلى 2"| E2["خبير 2"]
    R -->|"أعلى 2"| E5["خبير 5"]
    R -.->|"لا يُحسب"| E1["خبراء آخرون"]
    E2 --> S["مجموع موزون"]
    E5 --> S
```

## الشرح

**الموجه.** طبقة خطية صغيرة تعطي لكل رمز درجة لكل خبير، ثم softmax. نأخذ أعلى $k$ خبراء (غالبًا 1 أو 2)، ونمرر الرمز إليهم فقط، ونجمع مخرجاتهم بأوزان الموجه. الموجه يُدرب مع النموذج؛ لا أحد يحدد أي خبير لأي موضوع.

**المعاملات الكلية والنشطة.** Mixtral 8×7B فيه نحو 47 مليار معامل كلي، لكن مع خبيرين من ثمانية، يُستعمل لكل رمز نحو 13 مليارًا فقط. الحساب يشبه نموذجًا بـ13 مليارًا، والمعرفة أقرب إلى نموذج أكبر. لكن الذاكرة تحتاج إلى كل الـ47 مليارًا، لأن أي رمز قد يحتاج أي خبير.

**انهيار الموجه.** في بداية التدريب، خبير ما يصير أفضل قليلًا بالصدفة، فيرسل له الموجه رموزًا أكثر، فيتدرب أكثر، فيصير أفضل: حلقة تغذية راجعة. النتيجة أن خبيرًا أو اثنين يأخذان كل شيء، والباقي معاملات ميتة. الحل خسارة توازن إضافية: تضرب نسبة الرموز التي ذهبت لكل خبير في متوسط احتمال الموجه له، وتجمع. هذا المجموع أصغر ما يكون حين يتساوى الحمل.

## احسبها بيدك

8 خبراء، كل خبير شبكة أمامية بـ100 مليون معامل، واختيار خبيرين. المعاملات الكلية للخبراء: $8 \times 100 = 800$ مليون، والنشطة لكل رمز: $2 \times 100 = 200$ مليون. خسارة التوازن مع 4 خبراء وحمل متساوٍ: $4 \times \sum 0.25 \times 0.25 = 4 \times 0.25 = 1$. ولو ذهب كل شيء لخبير واحد باحتمال 1: $4 \times 1 \times 1 = 4$.

## جرّبها بالكود

```python
import torch
from torch import nn

def data(n, generator):
    group = torch.randint(0, 4, (n,), generator=generator)
    x = torch.randn(n, 8, generator=generator)
    x[:, 0] = group.float() * 3                                  # الميزة الأولى تكشف المجموعة
    w = torch.randn(4, 8, generator=torch.Generator().manual_seed(42))
    return x, ((x * w[group]).sum(1) > 0).long()

class MoE(nn.Module):
    def __init__(self, experts=4, hidden=16):
        super().__init__()
        self.router = nn.Linear(8, experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Linear(hidden, 2)) for _ in range(experts))
    def forward(self, x):
        gate = self.router(x).softmax(-1)
        weight, chosen = gate.max(-1)                            # أفضل خبير واحد لكل مثال
        out = torch.zeros(x.shape[0], 2)
        for e, expert in enumerate(self.experts):
            rows = chosen == e
            if rows.any():
                out[rows] = weight[rows, None] * expert(x[rows])
        return out, gate, chosen

def train(balance):
    torch.manual_seed(0)
    model = MoE()
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    generator = torch.Generator().manual_seed(0)
    for step in range(1500):
        x, y = data(128, generator)
        out, gate, chosen = model(x)
        share = torch.bincount(chosen, minlength=4).float() / len(chosen)
        balance_loss = 4 * (share * gate.mean(0)).sum()             # أصغر ما يكون عند تساوي الحمل
        loss = nn.functional.cross_entropy(out, y) + balance * balance_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = data(4000, torch.Generator().manual_seed(1))
    with torch.no_grad():
        out, _, chosen = model(x)
    return (out.argmax(1) == y).float().mean().item(), torch.bincount(chosen, minlength=4).float() / len(chosen)

model = MoE()
total = sum(p.numel() for p in model.parameters())
active = sum(p.numel() for p in model.router.parameters()) + sum(p.numel() for p in model.experts[0].parameters())
print(f"parameters: total {total}, active per example {active}")
for balance in (0.0, 0.1):
    accuracy, share = train(balance)
    print(f"balance weight {balance}: accuracy above 95%: {accuracy > 0.95} | "
          f"one expert takes over half: {share.max().item() > 0.5} | some expert unused: {share.min().item() < 0.02} | "
          f"every expert gets 15-35%: {bool(((share > 0.15) & (share < 0.35)).all())}")
```

```text
parameters: total 748, active per example 214
balance weight 0.0: accuracy above 95%: True | one expert takes over half: True | some expert unused: True | every expert gets 15-35%: False
balance weight 0.1: accuracy above 95%: True | one expert takes over half: False | some expert unused: False | every expert gets 15-35%: True
```

كل مثال يستعمل 214 معاملًا من 748: الموجه وخبير واحد. بلا خسارة توازن، انهار الموجه: على جهازنا أخذ خبير واحد 75% من الأمثلة، وبقي خبير آخر بلا أي مثال، أي ربع معاملات الخبراء ميت. بخسارة توازن صغيرة، توزع الحمل بين 20% و29% لكل خبير، والدقة بقيت فوق 95% في الحالتين. التوازن لا يحسن الدقة هنا، لكنه يجعل كل المعاملات تعمل، وفي نموذج حقيقي على بطاقات متعددة يمنع بطاقة واحدة من أن تصير عنق الزجاجة.

## أخطاء شائعة

- **حساب ذاكرة MoE بالمعاملات النشطة.** كل الخبراء يجب أن يكونوا في الذاكرة.
- **تدريب MoE بلا خسارة توازن.** ينهار الموجه إلى بضعة خبراء.
- **ظن أن كل خبير يتخصص في موضوع بشري.** التخصص غالبًا في أنماط رموز لا مواضيع.
- **خسارة توازن بوزن كبير جدًا.** يجبر توزيعًا متساويًا يضر الجودة.
- **مقارنة MoE بنموذج كثيف بالمعاملات الكلية.** قارن بالحساب لكل رمز وبالذاكرة معًا.

## تمارين

**1.** 64 خبيرًا كل منها 50 مليون معامل، واختيار 4. ما المعاملات الكلية والنشطة للخبراء؟

<details>
<summary>الحل</summary>

الكلية $64 \times 50 = 3.2$ مليار، والنشطة $4 \times 50 = 200$ مليون.

</details>

**2.** احسب خسارة التوازن لخبيرين بحمل $[0.9, 0.1]$ واحتمالات متوسطة $[0.8, 0.2]$.

<details>
<summary>الحل</summary>

$2 \times (0.9 \times 0.8 + 0.1 \times 0.2) = 2 \times 0.74 = 1.48$، أعلى من 1 للتوازن التام.

</details>

**3.** لماذا يحدث الانهيار أصلًا؟

<details>
<summary>الحل</summary>

لأن الخبير الذي يُختار أكثر يتدرب أكثر فيتحسن فيُختار أكثر: تغذية راجعة موجبة.

</details>

## الخلاصة

- MoE يستبدل الشبكة الأمامية بخبراء وموجه يختار القليل منهم.
- معاملات كلية كثيرة، وحساب قليل لكل رمز، وذاكرة للكل.
- بلا توازن ينهار الموجه، وقسنا خبيرًا يأخذ 75% وآخر لا يأخذ شيئًا.
- خسارة التوازن توزع الحمل.

## المراجع

1. Shazeer et al. (2017)، [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
2. Fedus, Zoph & Shazeer (2021)، [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
3. Jiang et al. (2024)، [Mixtral of Experts](https://arxiv.org/abs/2401.04088)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/05-mixture-of-experts.md) · [السابق: KV Cache](../11-llms/04-kv-cache.md) · [التالي: قوانين التوسع](../11-llms/06-scaling-laws.md)
<!-- /nav -->
