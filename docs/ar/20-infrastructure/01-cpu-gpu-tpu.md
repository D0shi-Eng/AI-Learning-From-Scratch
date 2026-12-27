<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/01-cpu-gpu-tpu.md) · [السابق: سرعة الخدمة والدفعات](../19-optimization/06-serving-throughput.md) · [التالي: حساب ذاكرة البطاقة](../20-infrastructure/02-vram-math.md)
<!-- /nav -->

# CPU وGPU وTPU

## ماذا ستتعلم

- لماذا تتفوق البطاقة الرسومية على المعالج في التعلم العميق.
- شدة الحساب: عدد العمليات لكل بايت يُقرأ من الذاكرة.
- نموذج السقف (roofline): متى يحدك الحساب ومتى تحدك الذاكرة.

## المشكلة

دربنا نموذج العشرة ملايين في تسع دقائق على البطاقة. على المعالج كان سيحتاج إلى ساعات. لماذا؟ المعالج في هذا الجهاز فيه 28 نواة قوية، والبطاقة فيها آلاف الوحدات البسيطة. والجواب ليس «البطاقة أسرع» فقط: بعض العمليات تسرع خمسين مرة على البطاقة، وبعضها لا يسرع إلا قليلًا. فهم السبب يخبرك أين يضيع وقت نموذجك، وما الجهاز المناسب لكل عمل.

## مثال من الحياة

مطبخ فيه طاهٍ ماهر واحد، ومطبخ فيه مئة مساعد لا يعرف كل منهم إلا تقطيع البصل. لتحضير طبق معقد واحد يفوز الطاهي. ولتقطيع ألف بصلة يفوز المساعدون. لكن إذا كان البصل في مخزن بعيد ولا يصل إلا ببطء، فلا يهم عدد المساعدين: الكل ينتظر الشاحنة.

## الفكرة بالرسم

```mermaid
flowchart LR
    CPU["المعالج: نوى قليلة قوية"] -->|"منطق وتحكم وبيانات"| T1["تجهيز البيانات"]
    GPU["البطاقة: آلاف الوحدات وذاكرة سريعة"] -->|"ضرب مصفوفات"| T2["التدريب والتوليد"]
    TPU["TPU: مصفوفة ضرب ثابتة"] -->|"ضرب مصفوفات ضخم"| T2
```

## الشرح

**المعالج.** نوى قليلة، كل منها سريعة جدًا في التعليمات المتنوعة، مع ذاكرة مؤقتة كبيرة ومنطق يتنبأ بالتفرعات. ممتاز في الأعمال المتسلسلة والمتشعبة: قراءة الملفات، وتنظيف النصوص، والـtokenizer. وفي الحساب العددي له تعليمات متجهات تعالج عدة أرقام معًا، لكن عددها محدود.

**البطاقة.** آلاف الوحدات البسيطة تنفذ التعليمة نفسها على أرقام مختلفة في الوقت نفسه، ووحدات خاصة (Tensor Cores) تضرب مصفوفات صغيرة بـ16 بتًا في خطوة واحدة. وذاكرتها أسرع من ذاكرة المعالج بعدة مرات. ضرب المصفوفات، وهو أغلب حساب الشبكات، يناسبها تمامًا.

**TPU.** شرائح صممتها Google للتعلم العميق وحده: مصفوفة ضرب كبيرة ثابتة تمر عبرها الأرقام كموجة. كفاءتها عالية جدًا في ضرب المصفوفات الكبيرة، ومرونتها أقل، وتُستأجر من سحابة Google فقط. ومثلها شرائح أخرى مخصصة لدى شركات كبيرة.

**شدة الحساب.** لكل عملية: كم عملية حسابية تجري لكل بايت يُقرأ أو يُكتب في الذاكرة؟ ضرب مصفوفتين $n \times n$ يجري $2n^3$ عملية على $3n^2$ رقمًا، فالشدة تكبر مع $n$. أما جمع متجهين فعملية واحدة لكل ثلاثة أرقام، والشدة صغيرة جدًا مهما كبر الحجم.

**نموذج السقف.** الجهاز له سقفان: أقصى عمليات في الثانية، وأقصى بايتات في الثانية. العملية ذات الشدة المنخفضة محدودة بالذاكرة: الوحدات تنتظر البيانات. والعملية ذات الشدة العالية محدودة بالحساب. نقطة التحول هي قسمة السقف الأول على الثاني. توليد الرموز لطلب واحد يضرب متجهًا في مصفوفة، فشدته منخفضة، ولهذا تحده سرعة الذاكرة، كما رأينا في الوحدة السابقة.

## احسبها بيدك

قسنا على البطاقة 50.8 تريليون عملية في الثانية بـbfloat16، و383 جيجابايت في الثانية لنسخ الذاكرة. نقطة التحول $50.8 \times 10^{12} / 383 \times 10^9 = 133$ عملية لكل بايت. ضرب مصفوفتين $4096 \times 4096$ بـbfloat16: الشدة $2 \times 4096^3 / (3 \times 4096^2 \times 2) = 1365$، فوق 133: محدود بالحساب. وضرب متجه في مصفوفة $4096 \times 4096$: نحو $2 \times 4096^2$ عملية على $4096^2 \times 2$ بايت، الشدة 1: محدود بالذاكرة، وأقصى سرعته $383 \times 10^9$ عملية في الثانية، أقل من 1% من سقف الحساب.

## جرّبها بالكود

```python
peak_flops, bandwidth = 50.8e12, 383e9          # قيم قسناها على RTX 5060 Ti في هذا الدرس
ridge = peak_flops / bandwidth
print(f"turning point: {ridge:.0f} operations per byte")

def intensity(flops, bytes_moved):
    return flops / bytes_moved

cases = {
    "add two vectors (1M, bf16)": (1e6, 3 * 1e6 * 2),
    "vector x matrix 4096 (one token)": (2 * 4096 ** 2, 4096 ** 2 * 2),
    "matrix x matrix 4096": (2 * 4096 ** 3, 3 * 4096 ** 2 * 2),
}
for name, (flops, moved) in cases.items():
    i = intensity(flops, moved)
    attainable = min(peak_flops, i * bandwidth)
    limit = "memory" if i < ridge else "compute"
    print(f"{name:34} intensity={i:8.2f} attainable={attainable / 1e12:6.2f} TFLOP/s limited by {limit}")
```

```text
turning point: 133 operations per byte
add two vectors (1M, bf16)         intensity=    0.17 attainable=  0.06 TFLOP/s limited by memory
vector x matrix 4096 (one token)   intensity=    1.00 attainable=  0.38 TFLOP/s limited by memory
matrix x matrix 4096               intensity= 1365.33 attainable= 50.80 TFLOP/s limited by compute
```

ثلاث عمليات بثلاث شدات مختلفة، والسرعة الممكنة تختلف نحو ألف مرة بينها على الجهاز نفسه. والآن القياس الحقيقي على المعالج والبطاقة:

<!-- skip: needs a graphics card -->
```python
import os, time, torch

def tflops(device, n, dtype, repeats):
    a, b = torch.randn(n, n, device=device, dtype=dtype), torch.randn(n, n, device=device, dtype=dtype)
    a @ b
    torch.cuda.synchronize() if device == "cuda" else None
    start = time.perf_counter()
    for _ in range(repeats):
        a @ b
    torch.cuda.synchronize() if device == "cuda" else None
    return 2 * n ** 3 * repeats / (time.perf_counter() - start) / 1e12

def bandwidth(device):
    x = torch.empty(256 * 2 ** 20, dtype=torch.uint8, device=device)
    y = torch.empty_like(x)
    y.copy_(x)
    torch.cuda.synchronize() if device == "cuda" else None
    start = time.perf_counter()
    for _ in range(10):
        y.copy_(x)
    torch.cuda.synchronize() if device == "cuda" else None
    return 2 * x.numel() * 10 / (time.perf_counter() - start) / 1e9

print(f"processor: {os.cpu_count()} logical cores, {torch.get_num_threads()} threads used")
print(f"processor float32 matrix 2048: {tflops('cpu', 2048, torch.float32, 5):.2f} TFLOP/s")
print(f"processor bfloat16 matrix 1024: {tflops('cpu', 1024, torch.bfloat16, 2) * 1000:.0f} GFLOP/s")
for dtype in (torch.float32, torch.bfloat16):
    print(f"card {str(dtype):15} matrix 8192: {tflops('cuda', 8192, dtype, 20):.1f} TFLOP/s")
print(f"memory copy: processor {bandwidth('cpu'):.0f} GB/s, card {bandwidth('cuda'):.0f} GB/s")
```

```text
processor: 28 logical cores, 20 threads used
processor float32 matrix 2048: 1.12 TFLOP/s
processor bfloat16 matrix 1024: 2 GFLOP/s
card torch.float32   matrix 8192: 17.5 TFLOP/s
card torch.bfloat16  matrix 8192: 50.8 TFLOP/s
memory copy: processor 60 GB/s, card 382 GB/s
```

البطاقة أسرع بنحو 16 مرة من المعالج بـfloat32، وبنحو 45 مرة بـbfloat16 لأن Tensor Cores تعمل بستة عشر بتًا. والمعالج هنا بطيء جدًا بـbfloat16 لأنه لا يملك تعليمات خاصة به، فيحوله رقمًا رقمًا. وذاكرة البطاقة أسرع بنحو ست مرات. لهذا نجهز البيانات على المعالج وندرب على البطاقة. والأرقام تقريبية: البطاقة كانت تشارك أحيانًا نموذجًا آخر.

## أخطاء شائعة

- **قياس البطاقة دون مزامنة.** البطاقة تعمل بلا انتظار، فيقاس الإرسال لا الحساب.
- **مقارنة أرقام النشرة بالواقع.** النشرة تذكر السقف النظري، والعمليات الحقيقية أبطأ.
- **تشغيل الـtokenizer وتحميل البيانات على البطاقة.** عمل متشعب يناسب المعالج.
- **ضرب مصفوفات صغيرة جدًا على البطاقة.** تكلفة الإرسال أكبر من الحساب.
- **الحكم بالسرعة دون شدة الحساب.** العملية المحدودة بالذاكرة لا تسرع ببطاقة أقوى حسابًا.

## تمارين

**1.** بطاقة سقفها 990 تريليون عملية و3350 جيجابايت في الثانية. ما نقطة التحول؟

<details>
<summary>الحل</summary>

$990 \times 10^{12} / 3350 \times 10^9 \approx 296$ عملية لكل بايت. البطاقات الأحدث تزيد الحساب أسرع من الذاكرة، فترتفع نقطة التحول.

</details>

**2.** ما شدة ضرب مصفوفة $4096 \times 4096$ في دفعة من 64 متجهًا بـbfloat16؟

<details>
<summary>الحل</summary>

العمليات $2 \times 4096^2 \times 64$، والبايتات تقريبًا $4096^2 \times 2$ للمصفوفة. الشدة نحو 64. الدفعة ترفع الشدة، ولهذا تسرع الدفعات التوليد.

</details>

**3.** لماذا لا ندرب على المعالج إذا كان فيه 28 نواة؟

<details>
<summary>الحل</summary>

لأن ضرب المصفوفات عليه أبطأ بنحو 16 إلى 45 مرة في قياسنا، وذاكرته أبطأ بست مرات.

</details>

## الخلاصة

- المعالج للأعمال المتشعبة، والبطاقة لضرب المصفوفات، وTPU لضرب المصفوفات الضخم.
- شدة الحساب: عمليات لكل بايت، وتحدد هل يحدك الحساب أم الذاكرة.
- نقطة التحول على بطاقتنا نحو 133 عملية لكل بايت.
- قسنا: البطاقة أسرع بنحو 16 مرة بـfloat32 و45 مرة بـbfloat16.

## المراجع

1. Williams et al. (2009)، [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)
2. Jouppi et al. (2017)، [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)
3. NVIDIA، [GPU Performance Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/01-cpu-gpu-tpu.md) · [السابق: سرعة الخدمة والدفعات](../19-optimization/06-serving-throughput.md) · [التالي: حساب ذاكرة البطاقة](../20-infrastructure/02-vram-math.md)
<!-- /nav -->
