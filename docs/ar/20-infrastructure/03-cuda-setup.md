<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/03-cuda-setup.md) · [السابق: حساب ذاكرة البطاقة](../20-infrastructure/02-vram-math.md) · [التالي: السحابة والتكلفة](../20-infrastructure/04-cloud-and-cost.md)
<!-- /nav -->

# تجهيز CUDA

## ماذا ستتعلم

- الطبقات الثلاث: تعريف البطاقة، وبيئة CUDA داخل PyTorch، وأدوات التطوير.
- قدرة الحساب (compute capability)، ولماذا احتاجت بطاقتنا إلى إصدار cu128.
- فحص البيئة كاملة بأوامر قليلة.

## المشكلة

«torch.cuda.is_available() تعيد False» من أكثر المشاكل شيوعًا عند المبتدئين، ومعها «no kernel image is available for execution on the device». السبب عادة ليس عطلًا، بل عدم توافق بين ثلاث طبقات من البرامج لكل منها رقم إصدار. هذا الدرس يشرح الطبقات، ويبني دالة تفحص التوافق، ويعرض بيئة هذا الجهاز كما هي.

## مثال من الحياة

جهاز كهربائي مستورد. يحتاج إلى مقبس في الجدار بجهد مناسب (التعريف)، وإلى محول قابس يطابق المقبس (بيئة CUDA)، والجهاز نفسه يجب أن يكون مصممًا لهذا الجهد (قدرة الحساب). وإذا أردت إصلاح الجهاز بنفسك تحتاج إلى عدة أدوات إضافية (أدوات التطوير)، لكن تشغيله لا يحتاجها.

## الفكرة بالرسم

```mermaid
flowchart TB
    D["تعريف البطاقة: يحدد أعلى CUDA مدعومة"] --> R["CUDA داخل عجلة PyTorch: cu128"]
    R --> K["نوى مجمعة لقدرات حساب محددة"]
    K --> G["البطاقة: قدرة الحساب 12.0"]
    T["أدوات التطوير nvcc: لتجميع امتدادات فقط"] -.-> K
```

## الشرح

**التعريف.** برنامج يثبت مع نظام التشغيل، ويحدد أعلى إصدار CUDA تستطيع البرامج استخدامه. التعريف الأحدث يشغل برامج CUDA الأقدم. يظهر رقمه وأعلى CUDA مدعومة في أعلى مخرجات `nvidia-smi`.

**CUDA داخل PyTorch.** عجلات PyTorch تحمل مكتبات CUDA الخاصة بها: الإصدار الذي يظهر في `torch.version.cuda`. لا تحتاج إلى تثبيت CUDA منفصلًا لاستخدام PyTorch. تختار الإصدار من رابط التثبيت، مثل `cu128`، وشرطه الوحيد أن يدعمه التعريف.

**قدرة الحساب.** رقم يصف جيل البطاقة: 8.6 لسلسلة RTX 30، و8.9 لسلسلة 40، و12.0 لسلسلة 50 من جيل Blackwell. نوى PyTorch مجمعة مسبقًا لقائمة قدرات محددة. البطاقة الأحدث من القائمة تظهر متاحة لكن تفشل عند أول حساب برسالة «no kernel image». أول إصدارات PyTorch التي جمعت نوى لـ12.0 جاءت مع CUDA 12.8. لهذا ثبتنا `torch==2.11.0+cu128` في هذه الدورة.

**أدوات التطوير.** `nvcc` ومكتباته لازمة فقط إذا جمعت كود CUDA بنفسك، مثل امتداد C++ أو بعض المكتبات التي لا توزع عجلات جاهزة. للتدريب والتشغيل بـPyTorch لا حاجة إليها. وفي CI، حيث لا توجد بطاقة، نثبت عجلة PyTorch للمعالج فقط، وهي أصغر بكثير.

```bash
# فحص التعريف وأعلى CUDA مدعومة
nvidia-smi
# تثبيت PyTorch مع CUDA 12.8 في بيئة معزولة
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

على Linux اكتب `.venv/bin/python` بدل `.venv/Scripts/python`. واللاحقة `+cu128` مهمة: إذا سبق أن ثبّتّ نسخة المعالج فسيعدّها pip كافية بدونها ولن يبدّلها.

## احسبها بيدك

بطاقة قدرتها 12.0 وعجلة PyTorch مجمعة للقدرات 8.0 و8.6 و9.0 فقط. البطاقة تظهر في `is_available()`، لكن لا توجد نواة مجمعة لـ12.0. أحيانًا يستطيع التعريف تجميع كود PTX وسيطًا عند التشغيل إذا كان في العجلة، لكن الأسلم عجلة تحتوي 12.0 صراحة. الحل: عجلة cu128 أو أحدث، بشرط أن يدعم التعريف CUDA 12.8، أي تعريف من الإصدار 570 أو أحدث.

## جرّبها بالكود

```python
def parse_smi(line):
    """يحلل سطرًا من nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader"""
    name, driver, cap, memory = (part.strip() for part in line.split(","))
    return {"name": name, "driver": float(driver.split(".")[0]), "cap": tuple(int(x) for x in cap.split(".")), "memory_mib": int(memory.split()[0])}

# أقل CUDA تحوي نوى لكل جيل، وأقل تعريف لكل CUDA على Windows وLinux
MIN_CUDA = {(8, 6): 11.1, (8, 9): 11.8, (9, 0): 11.8, (12, 0): 12.8}
MIN_DRIVER = {11.8: 520, 12.1: 530, 12.4: 550, 12.6: 560, 12.8: 570}

def check(card, wheel_cuda):
    problems = []
    if wheel_cuda < MIN_CUDA.get(card["cap"], 0):
        problems.append(f"wheel CUDA {wheel_cuda} has no kernels for capability {card['cap']}: use cu{str(MIN_CUDA[card['cap']]).replace('.', '')} or newer")
    if card["driver"] < MIN_DRIVER.get(wheel_cuda, 0):
        problems.append(f"driver {card['driver']:.0f} is too old for CUDA {wheel_cuda}: needs {MIN_DRIVER[wheel_cuda]}+")
    return problems or ["compatible"]

cards = ["NVIDIA GeForce RTX 5060 Ti, 621.47, 12.0, 16311 MiB", "NVIDIA GeForce RTX 3060, 535.10, 8.6, 12288 MiB"]
for line in cards:
    card = parse_smi(line)
    for wheel in (12.1, 12.8):
        print(f"{card['name']} with cu{str(wheel).replace('.', '')}: {'; '.join(check(card, wheel))}")
```

```text
NVIDIA GeForce RTX 5060 Ti with cu121: wheel CUDA 12.1 has no kernels for capability (12, 0): use cu128 or newer
NVIDIA GeForce RTX 5060 Ti with cu128: compatible
NVIDIA GeForce RTX 3060 with cu121: compatible
NVIDIA GeForce RTX 3060 with cu128: driver 535 is too old for CUDA 12.8: needs 570+
```

بطاقة الجيل الخمسين تحتاج إلى cu128، وبطاقة الجيل الثلاثين ذات التعريف القديم تعمل مع cu121 ولا تعمل مع cu128 حتى يُحدّث تعريفها. والآن بيئة هذا الجهاز كما هي:

<!-- skip: needs a graphics card -->
```python
import subprocess, sys, torch

print("python:", sys.version.split()[0], " torch:", torch.__version__, " CUDA in wheel:", torch.version.cuda, " cuDNN:", torch.backends.cudnn.version())
print("card available:", torch.cuda.is_available())
props = torch.cuda.get_device_properties(0)
print(f"card: {props.name}  capability: {props.major}.{props.minor}  units: {props.multi_processor_count}  memory: {props.total_memory / 2 ** 30:.1f} GiB")
print("capabilities compiled into this wheel:", torch.cuda.get_arch_list())
print("bfloat16 supported:", torch.cuda.is_bf16_supported())
query = "driver_version,compute_cap,temperature.gpu.tlimit,power.limit"
print("nvidia-smi:", subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
x = torch.randn(1024, 1024, device="cuda")
print("first computation works:", torch.isfinite(x @ x).all().item())
```

```text
python: 3.12.10  torch: 2.11.0+cu128  CUDA in wheel: 12.8  cuDNN: 91900
card available: True
card: NVIDIA GeForce RTX 5060 Ti  capability: 12.0  units: 36  memory: 15.9 GiB
capabilities compiled into this wheel: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
bfloat16 supported: True
nvidia-smi: 621.47, 12.0, 54, 180.00 W
first computation works: True
```

كل الطبقات متوافقة: العجلة تحمل CUDA 12.8 وفيها نوى للقدرة 12.0، والتعريف أحدث من 570، وأول حساب نجح. هذه الأسطر القليلة أول ما تشغله عند أي مشكلة في البطاقة.

## أخطاء شائعة

- **تثبيت CUDA Toolkit لاستخدام PyTorch.** العجلة تحمل ما تحتاجه.
- **عجلة قديمة لبطاقة جديدة.** تظهر البطاقة وتفشل النوى.
- **تثبيت عجلة المعالج بالخطأ.** `pip install torch` دون رابط الإصدار قد يثبت نسخة بلا CUDA على Windows.
- **تحديث التعريف وسط مشروع دون حاجة.** قد يكسر أدوات أخرى. حدّث عند الحاجة وبخطة رجوع.
- **خلط بيئات Python.** ثبّت في بيئة معزولة لكل مشروع.

## تمارين

**1.** `torch.version.cuda` يعيد None. ما المشكلة؟

<details>
<summary>الحل</summary>

العجلة المثبتة للمعالج فقط. أعد التثبيت من رابط cu128 أو الإصدار المناسب لبطاقتك.

</details>

**2.** بطاقة قدرتها 8.9 وتعريفها 560. هل يعمل cu128؟

<details>
<summary>الحل</summary>

لا، التعريف أقدم من 570. إما أن تحدث التعريف، أو تستخدم cu126 الذي يكفيه 560 ويحوي نوى 8.9.

</details>

**3.** لماذا يثبت CI عجلة المعالج؟

<details>
<summary>الحل</summary>

لأن خوادم CI بلا بطاقة، وعجلة المعالج أصغر بكثير وأسرع تثبيتًا، والكود الذي يعمل في CI مكتوب للمعالج.

</details>

## الخلاصة

- ثلاث طبقات: التعريف، وCUDA داخل عجلة PyTorch، وأدوات التطوير الاختيارية.
- التعريف يحدد أعلى CUDA، وقدرة الحساب تحدد أقل عجلة تحوي نوى للبطاقة.
- بطاقتنا 12.0 فاحتاجت cu128 وتعريفًا 570 أو أحدث.
- افحص بأسطر قليلة قبل أي بحث في الأخطاء.

## المراجع

1. NVIDIA، [CUDA Toolkit Release Notes: driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
2. NVIDIA، [CUDA GPUs: compute capability](https://developer.nvidia.com/cuda-gpus)
3. PyTorch، [Get Started Locally](https://pytorch.org/get-started/locally/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/03-cuda-setup.md) · [السابق: حساب ذاكرة البطاقة](../20-infrastructure/02-vram-math.md) · [التالي: السحابة والتكلفة](../20-infrastructure/04-cloud-and-cost.md)
<!-- /nav -->
