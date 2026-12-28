<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/03-gptq-and-awq.md) · [السابق: التكميم من الصفر](../19-optimization/02-quantization.md) · [التالي: GGUF وllama.cpp](../19-optimization/04-gguf-and-llama-cpp.md)
<!-- /nav -->

# GPTQ وAWQ

## ماذا ستتعلم

- لماذا يجب أن يقيس التكميم خطأ المخرج لا خطأ الوزن.
- GPTQ: تعويض خطأ كل عمود في الأعمدة التالية.
- AWQ: حماية الأوزان المتصلة بالقنوات النشطة.

## المشكلة

RTN يقرب كل وزن وحده إلى أقرب قيمة. لكن ما يهمنا ليس الوزن بل مخرج الطبقة: الوزن مضروبًا في الدخل. وزن يتصل بقناة دخل قيمها كبيرة دائمًا يغير المخرج كثيرًا إذا أخطأنا فيه، ووزن يتصل بقناة شبه صامتة لا يهم خطؤه. وأخطاء الأوزان في الصف نفسه قد تلغي بعضها إذا اخترنا التقريب بذكاء. طريقتا GPTQ وAWQ تستخدمان أمثلة دخل حقيقية لتكميم أذكى.

## مثال من الحياة

عليك أن تقرب أسعار سلة مشتريات إلى أقرب ريال، والمهم أن يكون المجموع صحيحًا. إذا قربت سعر الحليب لأعلى بنصف ريال، فقرب السعر التالي لأسفل. هذا ما يفعله GPTQ: يعوض خطأ كل تقريب في القرارات التالية. وإذا كنت تشتري الخبز كل يوم والزعفران مرة في السنة، فدقة سعر الخبز أهم: هذا ما يفعله AWQ.

## الفكرة بالرسم

```mermaid
flowchart TB
    C["دفعات معايرة: 64 تسلسلًا"] --> H["لكل طبقة: H = 2XᵀX/n و|x| لكل قناة"]
    H --> G["GPTQ: كمّم عمودًا وعوّض خطأه في الباقي"]
    H --> A["AWQ: كبّر القنوات النشطة ثم كمّم"]
    G & A --> E["أقل خطأ في المخرج"]
```

## الشرح

**خطأ المخرج.** إذا كان الدخل $X$ والوزن الأصلي $W$ والمكمم $Q$، فالخطأ الذي يهمنا $\|(W - Q)X\|^2$. نجمع من بيانات معايرة قليلة المصفوفة $H = 2X^\top X / n$، فيصبح الخطأ $\mathrm{tr}((W-Q) H (W-Q)^\top)$. القطر في $H$ يقول كم كل قناة دخل نشطة، والعناصر خارج القطر تقول كيف تتحرك القنوات معًا.

**GPTQ.** يكمم الأعمدة واحدًا تلو الآخر. بعد تكميم عمود، يحسب خطأه، ثم يعدل الأعمدة التي لم تُكمم بعد بحيث تعوضه في المخرج قدر الإمكان، مستخدمًا معكوس $H$. الحساب يحتاج إلى معكوس واحد بتحليل Cholesky لكل طبقة، فيكمم نماذج بمئات المليارات في ساعات. هذه فكرة قديمة من تقليم الشبكات تسمى Optimal Brain Surgeon، جعلها GPTQ سريعة.

**AWQ.** يلاحظ أن نسبة صغيرة من قنوات الدخل نشطة أكثر بكثير من غيرها. يضرب أعمدة الوزن المتصلة بها في معامل أكبر من واحد قبل التكميم، ويقسم عليه بعده، فتقع هذه الأوزان على شبكة تكميم أدق نسبيًا. المعامل $s = |x|^\alpha$، ويبحث AWQ عن أفضل $\alpha$ بين 0 و1 لكل طبقة بقياس خطأ المخرج. لا يحتاج إلى معكوس، فهو أبسط وأسرع، ويعمم جيدًا لأنه لا يتكيف كثيرًا مع بيانات المعايرة.

**المعايرة.** استخدمنا 64 تسلسلًا من 256 رمزًا من بيانات التدريب، أي 16 ألف رمز. يكفي هذا لتقدير $H$ لطبقات عرضها 320 و1280. في النماذج الكبيرة تُستخدم عادة 128 عينة من نص عام.

## احسبها بيدك

صف واحد بوزنين $[0.30, 0.30]$، وقناتا الدخل متساويتان ومترابطتان تمامًا: $x_1 = x_2$. الشبكة المتاحة مضاعفات 0.2. RTN يقرب الاثنين إلى $0.2$، والمخرج $0.4x$ بدل $0.6x$، خطأ $0.2x$. GPTQ يقرب الأول إلى $0.2$ بخطأ $0.1$، ثم يضيف الخطأ إلى الثاني: $0.30 + 0.10 = 0.40$، فيُخزن $0.4$. المخرج $0.6x$ تمامًا.

## جرّبها بالكود

```python
import torch
from labs.llm.compress import awq, gptq, output_error, quantize_rtn

g = torch.Generator().manual_seed(0)
channels = torch.ones(128)
channels[:4] = 20.0                                       # أربع قنوات نشطة جدًا كما في الشبكات الحقيقية
x = torch.randn(2048, 128, generator=g) * channels
w = torch.randn(64, 128, generator=g) * 0.02
H = 2 * x.T @ x / len(x)
for bits in (4, 3):
    base = output_error(w, quantize_rtn(w, bits, 64), H)
    print(f"{bits} bits: output error relative to RTN  GPTQ={output_error(w, gptq(w, H, bits, 64), H) / base:.2f}  AWQ={output_error(w, awq(w, H, x.abs().mean(0), bits, 64), H) / base:.2f}")
```

```text
4 bits: output error relative to RTN  GPTQ=0.94  AWQ=0.33
3 bits: output error relative to RTN  GPTQ=0.94  AWQ=0.46
```

في هذا المثال المصنوع قنوات الدخل مستقلة، فـ$H$ قطرية تقريبًا، ولا يجد GPTQ ما يعوضه إلا قليلًا، كما في التمرين الأول. أما AWQ فيستفيد كثيرًا من القنوات الأربع النشطة جدًا. والآن نموذجنا الحقيقي، بمعايرة من 64 تسلسلًا:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import awq, calibrate, gptq, linears, quantize_rtn
from labs.llm.report import load
from labs.llm.train import evaluate

data = Path("datasets/tokens")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, _ = load("runs/10m/best.pt", "cuda")
model.eval()
rng = np.random.default_rng(0)
batches = [torch.from_numpy(np.stack([text[s:s + 256] for s in rng.integers(0, len(text) - 257, 8)]).astype(np.int64)).cuda() for _ in range(8)]
with torch.no_grad():
    stats = calibrate(model, batches)
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
methods = {"RTN": lambda n, w, b: quantize_rtn(w, b, 64),
           "GPTQ": lambda n, w, b: gptq(w, stats[n]["H"], b, 64),
           "AWQ": lambda n, w, b: awq(w, stats[n]["H"], stats[n]["act"], b, 64)}
for bits in (4, 3):
    for name, method in methods.items():
        m = copy.deepcopy(model)
        with torch.no_grad():
            for n, layer in linears(m):
                layer.weight.data = method(n, layer.weight.data, bits)
        print(f"{bits} bits {name:4}: validation loss={evaluate(m, valid, 256, 'cuda'):.4f}")
```

```text
original: 3.3129
4 bits RTN : validation loss=3.3547
4 bits GPTQ: validation loss=3.3371
4 bits AWQ : validation loss=3.3519
3 bits RTN : validation loss=3.5784
3 bits GPTQ: validation loss=3.4683
3 bits AWQ : validation loss=3.5629
```

الصورة معكوسة عن المثال المصنوع. GPTQ خفض ضرر التكميم، أي الزيادة في الخسارة، بنحو 40% بأربعة بتات وبثلاثة. أما AWQ فتحسينه صغير في نموذجنا. السبب المرجح: قنوات نموذجنا مترابطة، فيجد GPTQ ما يعوضه، وAWQ مصمم للقنوات الشاذة الكبيرة التي تظهر في النماذج بمليارات المعاملات، ونموذجنا الصغير لا يملك قنوات بهذا التطرف. هذا مثال على أن الطريقة الأفضل في الأوراق ليست بالضرورة الأفضل لنموذجك: قِس دائمًا.

## أخطاء شائعة

- **معايرة ببيانات لا تشبه الاستخدام.** $H$ تصف قنوات لا تنشط في الاستخدام الحقيقي.
- **معايرة صغيرة جدًا.** $H$ لا تُقدر جيدًا فيصبح المعكوس غير مستقر. نضيف تخميدًا صغيرًا إلى قطرها.
- **الحكم من خطأ الأوزان.** GPTQ يزيد خطأ الأوزان أحيانًا ويخفض خطأ المخرج.
- **قنوات ميتة.** قناة قيمها صفر دائمًا تجعل $H$ غير قابلة للعكس. نعالجها قبل التحليل.
- **افتراض أن طريقة واحدة الأفضل دائمًا.**

## تمارين

**1.** في المثال اليدوي، لو كانت القناتان مستقلتين لا مترابطتين، هل يفيد التعويض؟

<details>
<summary>الحل</summary>

أقل بكثير. التعويض يعمل لأن خطأ الوزن الأول يظهر في المخرج مع القناة الثانية نفسها. مع قنوات مستقلة تكون $H$ قطرية تقريبًا، فيقترب GPTQ من RTN.

</details>

**2.** لماذا يحتاج AWQ إلى البحث عن $\alpha$ بدل استخدام $\alpha = 1$؟

<details>
<summary>الحل</summary>

لأن تكبير القنوات النشطة كثيرًا يكبر قيم المجموعة، فتسوء دقة باقي الأوزان فيها. أفضل $\alpha$ توازن بين الاثنين، وتختلف من طبقة لأخرى.

</details>

**3.** كم رقمًا في $H$ لطبقة `down` في نموذجنا؟

<details>
<summary>الحل</summary>

دخلها 1280، فـ$H$ بحجم $1280 \times 1280 = 1{,}638{,}400$ رقمًا.

</details>

## الخلاصة

- قِس خطأ المخرج $\mathrm{tr}((W-Q)H(W-Q)^\top)$ لا خطأ الأوزان.
- GPTQ يعوض خطأ كل عمود في الأعمدة التالية بمعكوس $H$.
- AWQ يكبر أعمدة القنوات النشطة قبل التكميم.
- في نموذجنا: GPTQ خفض الضرر بنحو 40%، وAWQ أفاد قليلًا.

## المراجع

1. Frantar et al. (2022)، [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
2. Lin et al. (2023)، [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
3. Hassibi & Stork (1992)، [Second order derivatives for network pruning: Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/03-gptq-and-awq.md) · [السابق: التكميم من الصفر](../19-optimization/02-quantization.md) · [التالي: GGUF وllama.cpp](../19-optimization/04-gguf-and-llama-cpp.md)
<!-- /nav -->
