<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/03-onnx.md) · [السابق: Docker](../23-mlops/02-docker.md) · [التالي: تتبع التجارب](../23-mlops/04-experiment-tracking.md)
<!-- /nav -->

# ONNX

## ماذا ستتعلم

- ما هو ONNX: وصف قياسي لحساب النموذج كرسم من العمليات، يعمل خارج إطار تدريبه.
- تتبع نموذج PyTorch إلى رسم عمليات، وحفظه ملفًا مستقلًا.
- تشغيل الرسم بمحرك صغير مكتوب بـnumpy وحدها، والتأكد أن النتائج مطابقة.

## المشكلة

دربت النموذج بـPyTorch، لكن تطبيق الجوال يعمل بـJava، والموقع بـJavaScript، والجهاز الطرفي لا يتسع لـPyTorch (مئات الميغابايتات). وتريد تشغيله بأسرع محرك متاح لكل جهاز. هل تعيد كتابة النموذج بكل لغة؟ النموذج في النهاية سلسلة عمليات حسابية: ضرب مصفوفات، وجمع، ودوال تنشيط. لو وصفناها بصيغة يفهمها الجميع، لاستطاع أي محرك تشغيلها.

## مثال من الحياة

النوتة الموسيقية: الملحن يكتب اللحن بنوتة قياسية مرة واحدة. عازف البيانو يعزفه، وعازف الكمان يعزفه، والأوركسترا تعزفه، كل بآلته. لا أحد يحتاج الملحن نفسه ليعزف. ONNX هو النوتة، والمحركات (ONNX Runtime، وTensorRT، ومحركات الجوال) هي العازفون.

## الفكرة بالرسم

```mermaid
flowchart TB
    T["نموذج PyTorch"] --> X["تتبع: سجل العمليات"]
    X --> G["رسم: linear، relu، linear + الأوزان"]
    G --> F["ملف مستقل"]
    F --> R1["محرك على الخادم"]
    F --> R2["محرك على الجوال"]
    F --> R3["محرك في المتصفح"]
```

## الشرح

**النموذج كرسم.** حين يمر مدخل في النموذج، يمر في سلسلة عمليات محددة. «التتبع» يسجل هذه السلسلة: كل عقدة عملية (ضرب، جمع، ReLU)، وكل حافة بيانات تنتقل من عملية إلى أخرى. والرسم مع الأوزان يصف النموذج كاملًا، دون أي كود بايثون. هذا ما يحويه ملف ONNX: رسم عمليات قياسية، وأوزان، وأسماء المدخلات والمخرجات وأشكالها.

**مجموعة العمليات (Opset).** لكي يفهم كل محرك الرسم، يجب أن تكون العمليات معرفة بدقة: ماذا تعني «Gemm» و«Relu» و«Softmax»، وما معاملاتها. ONNX يعرف مجموعة عمليات بإصدارات. والمصدّر يحول عمليات PyTorch إلى هذه العمليات القياسية. عملية لا مقابل لها تعني فشل التصدير، لذلك يُختبر التصدير مبكرًا، لا في يوم النشر.

**التحقق بالتطابق.** بعد التصدير، الخطوة الإلزامية: شغل النموذج الأصلي والمصدّر على المدخلات نفسها، وقارن. الفرق يجب أن يكون في حدود أخطاء التقريب العشرية، نحو $10^{-6}$. فرق أكبر يعني خطأ في التصدير، مثل عملية تتصرف بشكل مختلف قليلًا في المحرك الآخر.

**في هذا الدرس.** مكتبتا `onnx` و`onnxruntime` ليستا من متطلبات المرجع، فنبني الفكرة نفسها بأدوات موجودة: `torch.fx` يتتبع النموذج إلى رسم، ونحفظه بصيغة JSON، ثم نشغله بمحرك من عشرين سطرًا بـnumpy لا يعرف شيئًا عن PyTorch. وفي مشروع حقيقي تكتب `torch.onnx.export(model, example, "model.onnx")` بعد تثبيت `onnx`، ثم تشغل الملف بـ`onnxruntime`، وتتحقق بالتطابق كما سنفعل.

## احسبها بيدك

رسم من ثلاث عقد: linear (4→8)، ثم relu، ثم linear (8→3). المدخل شكله $(1, 4)$. بعد الأولى $(1, 8)$، وrelu لا يغير الشكل، وبعد الثالثة $(1, 3)$. والأوزان: $4 \times 8 + 8 = 40$ في الأولى، و$8 \times 3 + 3 = 27$ في الثالثة: 67 رقمًا. هذا كل ما يحتاجه محرك آخر، مع أسماء العمليات وترتيبها.

## جرّبها بالكود

```python
import json
import numpy as np
import torch
from torch import fx, nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()

traced = fx.symbolic_trace(model)                                   # سجل العمليات التي يمر بها المدخل
graph = []
for node in traced.graph.nodes:
    if node.op == "call_module":
        layer = traced.get_submodule(node.target)
        entry = {"op": type(layer).__name__.lower(), "input": str(node.args[0]), "output": node.name}
        if isinstance(layer, nn.Linear):
            entry["weight"] = layer.weight.detach().tolist()
            entry["bias"] = layer.bias.detach().tolist()
        graph.append(entry)
exported = json.dumps({"inputs": ["input_1"], "outputs": [graph[-1]["output"]], "nodes": graph})
print("graph:", [(n["op"], n["input"], "->", n["output"]) for n in graph])
print(f"weights stored: {sum(np.size(n.get('weight', [])) + np.size(n.get('bias', [])) for n in graph)} numbers, file {len(exported) / 1024:.1f} KB of JSON")

def run(file_text, x):
    """محرك مستقل: numpy فقط، لا يعرف PyTorch"""
    spec = json.loads(file_text)
    values = {spec["inputs"][0]: x}
    operations = {
        "linear": lambda v, n: v @ np.array(n["weight"], np.float32).T + np.array(n["bias"], np.float32),
        "relu": lambda v, n: np.maximum(v, 0),
    }
    for n in spec["nodes"]:
        values[n["output"]] = operations[n["op"]](values[n["input"]], n)
    return values[spec["outputs"][0]]

x = np.random.default_rng(1).normal(size=(1000, 4)).astype(np.float32)
with torch.no_grad():
    reference = model(torch.from_numpy(x)).numpy()
ours = run(exported, x)
print(f"largest difference on 1000 inputs: below 1e-5: {np.abs(reference - ours).max() < 1e-5}")
print("same predicted class for every input:", bool((reference.argmax(1) == ours.argmax(1)).all()))
```

```text
graph: [('linear', 'input_1', '->', '_0'), ('relu', '_0', '->', '_1'), ('linear', '_1', '->', '_2')]
weights stored: 67 numbers, file 1.7 KB of JSON
largest difference on 1000 inputs: below 1e-5: True
same predicted class for every input: True
```

التتبع حول النموذج إلى ثلاث عقد بأسمائها وأوزانها، في ملف JSON صغير. ثم شغله محرك numpy الذي لا يعرف شيئًا عن PyTorch، على ألف مدخل: الفرق الأكبر تحت $10^{-5}$، والفئة المتنبأ بها متطابقة في كل الحالات. هذه بالضبط فكرة ONNX، بصيغة قياسية وعمليات أكثر بكثير ومحركات محسنة لكل جهاز.

## أخطاء شائعة

- **النشر دون التحقق بالتطابق.** خطأ تصدير صامت يعطي نتائج مختلفة قليلًا.
- **تصدير النموذج في وضع التدريب.** Dropout وBatchNorm تتصرف بشكل مختلف؛ استعمل `eval()`.
- **أشكال مدخلات ثابتة بلا قصد.** النموذج المصدّر يرفض حجم دفعة مختلف؛ حدد الأبعاد المتغيرة.
- **اختبار التصدير يوم النشر.** عملية بلا مقابل تكتشفها متأخرًا.
- **افتراض أن الأسرع على جهاز هو الأسرع على كل جهاز.** قس على الجهاز الهدف.

## تمارين

**1.** كم رقمًا في أوزان طبقة Linear من 10 إلى 5 مع الانحياز؟

<details>
<summary>الحل</summary>

$10 \times 5 + 5 = 55$.

</details>

**2.** لماذا نقارن الفئة المتنبأ بها، لا الأرقام فقط؟

<details>
<summary>الحل</summary>

لأن الفرق الصغير في الأرقام قد يقلب الفئة حين يتقارب احتمالان؛ مطابقة الفئة هي ما يهم المستخدم.

</details>

**3.** أضف عملية `sigmoid` إلى المحرك.

<details>
<summary>الحل</summary>

`"sigmoid": lambda v, n: 1 / (1 + np.exp(-v))`.

</details>

## الخلاصة

- ONNX يصف النموذج كرسم عمليات قياسية مع الأوزان.
- التتبع يسجل الرسم، وأي محرك يفهم العمليات يشغله.
- قسنا: محرك numpy طابق PyTorch بفرق أقل من $10^{-5}$ على ألف مدخل.
- تحقق بالتطابق بعد كل تصدير، على الجهاز الهدف.

## المراجع

1. ONNX، [Open Neural Network Exchange: introduction](https://onnx.ai/onnx/intro/)
2. PyTorch، [torch.fx documentation](https://docs.pytorch.org/docs/stable/fx.html)
3. PyTorch، [Exporting a model to ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/03-onnx.md) · [السابق: Docker](../23-mlops/02-docker.md) · [التالي: تتبع التجارب](../23-mlops/04-experiment-tracking.md)
<!-- /nav -->
