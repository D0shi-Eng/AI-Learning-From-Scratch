<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/05-pruning.md) · [السابق: GGUF وllama.cpp](../19-optimization/04-gguf-and-llama-cpp.md) · [التالي: سرعة الخدمة والدفعات](../19-optimization/06-serving-throughput.md)
<!-- /nav -->

# التقليم

## ماذا ستتعلم

- التقليم: حذف الأوزان الأقل أهمية.
- التقليم غير المنظم والمنظم ونمط 2:4.
- لماذا لا يسرع التقليم النموذج دائمًا، وكيف يعيد التدريب القصير ما فقده.

## المشكلة

التكميم يصغر كل وزن. والتقليم يحذف أوزانًا بالكامل. تقول التجارب إن نسبة كبيرة من أوزان الشبكات المدربة يمكن تصفيرها دون أثر كبير. لكن هل هذا صحيح في نموذج لغة صغير؟ وإذا صفرنا نصف الأوزان، هل يصبح النموذج أسرع بالضعف؟ الجوابان يحتاجان إلى قياس، والثاني جوابه مفاجئ لأغلب الناس.

## مثال من الحياة

بستاني يقلم شجرة: يقص الفروع الضعيفة لتتجه الطاقة إلى الباقي. إذا قص كثيرًا دفعة واحدة تضعف الشجرة، لكنها تتعافى مع الوقت إذا سقاها. وإذا قص أوراقًا متفرقة هنا وهناك، فالشجرة تبقى بالحجم نفسه في المخزن. أما إذا قص فروعًا كاملة، فتصغر فعلًا.

## الفكرة بالرسم

```mermaid
flowchart LR
    U["غير منظم: أصفار متفرقة"] -->|"لا يسرع بلا دعم خاص"| S1["الحجم نفسه في الحساب"]
    P["نمط 2:4: صفران في كل أربعة"] -->|"بطاقات حديثة"| S2["حتى ضعف السرعة"]
    T["منظم: حذف صفوف أو رؤوس"] -->|"مصفوفات أصغر فعلًا"| S3["أسرع في كل مكان"]
```

## الشرح

**التقليم بالمقدار.** أبسط معيار للأهمية: القيمة المطلقة. نرتب أوزان كل طبقة ونصفر أصغرها بالنسبة المطلوبة. المعيار بسيط لكنه قوي، ومنه تبدأ أغلب الطرق. طرق أذكى مثل SparseGPT تستخدم $H$ من الدرس السابق، فتعوض أثر الأوزان المحذوفة كما يعوض GPTQ خطأ التكميم.

**غير المنظم والمنظم.** التقليم غير المنظم يصفر أوزانًا متفرقة، فتبقى المصفوفة بالحجم نفسه وتُضرب كما هي، فلا توفير في الحساب إلا بنوى خاصة للمصفوفات المتفرقة، وهذه لا تفيد إلا عند نسب أصفار عالية جدًا. التقليم المنظم يحذف صفوفًا أو أعمدة أو رؤوس انتباه كاملة، فتصغر المصفوفات فعلًا ويسرع النموذج على أي جهاز، لكن ضرره أكبر عند النسبة نفسها.

**نمط 2:4.** حل وسط تدعمه بطاقات NVIDIA منذ جيل Ampere: في كل أربعة أوزان متجاورة صفران بالضبط. البطاقة تحفظ الوزنين الباقيين وموضعيهما، وتضرب بنصف الحساب. النسبة ثابتة 50%، والضرر قريب من التقليم غير المنظم بالنسبة نفسها.

**التعافي.** بعد التقليم نكمل التدريب قليلًا مع إبقاء الأوزان المحذوفة صفرًا: بعد كل خطوة نضرب الأوزان في القناع. الأوزان الباقية تتكيف لتعوض ما حُذف. هذا يكلف جزءًا صغيرًا من التدريب الأصلي ويستعيد أغلب الخسارة.

## احسبها بيدك

أربعة أوزان $[0.3, -0.05, 0.1, -0.4]$ بنمط 2:4: نحذف أصغر اثنين بالقيمة المطلقة، $-0.05$ و$0.1$، فيبقى $[0.3, 0, 0, -0.4]$. البطاقة تحفظ $[0.3, -0.4]$ والموضعين 0 و3 ببتين لكل منهما. الحجم: وزنان بـ16 بت وأربعة بتات للمواضع، أي 36 بتًا بدل 64.

## جرّبها بالكود

```python
import time
import torch
from labs.llm.compress import prune

w = torch.tensor([[0.3, -0.5, 0.4, -0.6, 0.02, 0.05, -0.01, 0.03]])
print("magnitude 50%:", prune(w, 0.5).tolist())
groups = w.reshape(-1, 4)
keep = groups.abs().topk(2, dim=1).indices
two_four = torch.zeros_like(groups).scatter(1, keep, groups.gather(1, keep)).reshape(w.shape)
print("2:4 pattern:  ", two_four.tolist())

torch.manual_seed(0)
big = torch.randn(1024, 1024)
x = torch.randn(1024, 64)
def seconds(m):
    m @ x                                  # تسخين قبل القياس
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(20):
            m @ x
        runs.append(time.perf_counter() - start)
    return min(runs)
dense, sparse = seconds(big), seconds(prune(big, 0.5))
print("half zeros is not twice as fast:", sparse > 0.5 * dense)
```

```text
magnitude 50%: [[0.30000001192092896, -0.5, 0.4000000059604645, -0.6000000238418579, 0.0, 0.0, 0.0, 0.0]]
2:4 pattern:   [[0.0, -0.5, 0.0, -0.6000000238418579, 0.0, 0.05000000074505806, 0.0, 0.029999999329447746]]
half zeros is not twice as fast: True
```

التقليم بالمقدار على الصف كله حذف أصغر أربعة أوزان أينما كانت، أما 2:4 فحذف اثنين من كل أربعة. وضرب مصفوفة نصفها أصفار يأخذ الوقت نفسه تقريبًا: المعالج لا يعرف أنها أصفار. والآن نموذجنا الحقيقي:

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import linears, prune
from labs.llm.report import load
from labs.llm.train import evaluate

data = Path("D:/AI-LEARNING/datasets/tokens")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, _ = load("D:/AI-LEARNING/runs/10m/best.pt", "cuda")
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
for share in (0.3, 0.5, 0.7):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for _, layer in linears(m):
            layer.weight.data = prune(layer.weight.data, share)
    print(f"pruned {share:.0%}: {evaluate(m, valid, 256, 'cuda'):.4f}")

m = copy.deepcopy(model)
masks = {}
with torch.no_grad():
    for name, layer in linears(m):
        layer.weight.data = prune(layer.weight.data, 0.5)
        masks[name] = layer.weight.data != 0
optimizer = torch.optim.AdamW(m.parameters(), lr=3e-4)
rng = np.random.default_rng(0)
m.train()
for step in range(500):
    chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, 32)]).astype(np.int64)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(chunk[:, :-1], chunk[:, 1:])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        for name, layer in linears(m):
            layer.weight.data *= masks[name]          # الأوزان المحذوفة تبقى صفرًا
print(f"50% after 500 recovery steps: {evaluate(m, valid, 256, 'cuda'):.4f}")
```

```text
original: 3.3129
pruned 30%: 3.3705
pruned 50%: 3.7259
pruned 70%: 5.4294
50% after 500 recovery steps: 3.3812
```

حذف 30% من الأوزان رفع الخسارة قليلًا، ونصفها رفعها كثيرًا، و70% دمر النموذج. لكن 500 خطوة تعافٍ، أي 3.5% من خطوات التدريب الأصلي، أعادت نموذج النصف إلى قرب الأصل. ونموذجنا صغير وكل وزن فيه مهم نسبيًا. النماذج الكبيرة تتحمل التقليم أكثر بكثير.

## أخطاء شائعة

- **ادعاء تسريع من تقليم غير منظم.** المصفوفة بالحجم نفسه.
- **التعافي دون قناع.** تعود الأوزان المحذوفة إلى قيم غير صفرية.
- **نسبة واحدة لكل الطبقات.** بعض الطبقات أحسس من غيرها، وقياس كل طبقة يوجه النسب.
- **التقليم ثم التكميم دون قياس الأثر المجتمع.** الأخطاء تتراكم.
- **مقارنة نموذج مقلم ومتعاف بأصل لم يحصل على الخطوات الإضافية نفسها.**

## تمارين

**1.** طبق نمط 2:4 على $[0.2, 0.25, -0.01, 0.6]$.

<details>
<summary>الحل</summary>

أصغر اثنين بالقيمة المطلقة $-0.01$ و$0.2$، فيبقى $[0, 0.25, 0, 0.6]$.

</details>

**2.** حذفت رأس انتباه كاملًا من خمسة في طبقة عرضها 320. كم صفًا تحذف من `qkv`؟

<details>
<summary>الحل</summary>

عرض الرأس $320 / 5 = 64$، ولكل رأس 64 صفًا في كل من q وk وv، فتحذف 192 صفًا، و64 عمودًا من `out`.

</details>

**3.** تعافي النصف كلف 500 خطوة. هل المقارنة مع الأصل عادلة؟

<details>
<summary>الحل</summary>

ليست تمامًا: النموذج المقلم حصل على 500 خطوة إضافية. المقارنة الأعدل مع الأصل بعد 500 خطوة إضافية أيضًا، لكن الأصل كان قد استقر فلا يتغير كثيرًا.

</details>

## الخلاصة

- التقليم بالمقدار يصفر أصغر الأوزان.
- غير المنظم لا يسرع بلا دعم، و2:4 يسرع على البطاقات الحديثة، والمنظم يسرع في كل مكان.
- نموذجنا: 30% محتمل، و50% يضر كثيرًا، والتعافي القصير يستعيد أغلبه.
- أبق القناع أثناء التعافي.

## المراجع

1. Han et al. (2015)، [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626)
2. Frankle & Carbin (2018)، [The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635)
3. Frantar & Alistarh (2023)، [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
4. Mishra et al. (2021)، [Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/05-pruning.md) · [السابق: GGUF وllama.cpp](../19-optimization/04-gguf-and-llama-cpp.md) · [التالي: سرعة الخدمة والدفعات](../19-optimization/06-serving-throughput.md)
<!-- /nav -->
