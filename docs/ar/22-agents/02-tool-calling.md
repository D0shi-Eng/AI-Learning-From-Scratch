<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/02-tool-calling.md) · [السابق: ما هو الوكيل؟](../22-agents/01-what-is-an-agent.md) · [التالي: حلقة الوكيل من الصفر](../22-agents/03-agent-loop.md)
<!-- /nav -->

# استدعاء الأدوات

## ماذا ستتعلم

- كيف «يستدعي» نموذج لغوي دالة، رغم أنه لا يخرج إلا نصًا.
- مخطط الأداة: الاسم والوصف والمعاملات وأنواعها.
- التحقق قبل التنفيذ، وإعادة الخطأ رسالة يقرؤها النموذج، ولماذا لا نستعمل eval أبدًا.

## المشكلة

النماذج اللغوية سيئة في الحساب الدقيق، ولا تعرف تاريخ اليوم، ولا تستطيع قراءة قاعدة بياناتك. لكن الدوال البسيطة تفعل هذا بلا خطأ. الفكرة: نترك النموذج يقرر متى يحتاج دالة وبأي معاملات، ونترك الكود ينفذها. لكن النموذج يخرج نصًا فقط. كيف يتحول النص إلى استدعاء دالة؟ وماذا لو طلب دالة غير موجودة، أو أرسل نصًا حيث يلزم رقم، أو طلب شيئًا خطيرًا؟

## مثال من الحياة

مدير يعطي سكرتيرًا قائمة بالخدمات المتاحة: «احجز قاعة: التاريخ وعدد الأشخاص»، «اطلب طعامًا: النوع والكمية». المدير لا يحجز بنفسه؛ يكتب طلبًا بالصيغة المطلوبة. والسكرتير يتحقق: هل الخدمة موجودة؟ هل التاريخ مكتوب صحيحًا؟ ثم ينفذ، ويعود بالنتيجة أو بسبب الرفض. النموذج هو المدير، والكود هو السكرتير.

## الفكرة بالرسم

```mermaid
sequenceDiagram
    participant U as المستخدم
    participant M as النموذج
    participant C as الكود
    U->>M: كم يومًا حتى 1 مارس؟
    M->>C: {"tool": "days_between", "args": {...}}
    C->>C: تحقق ثم نفذ
    C->>M: {"ok": true, "result": 63}
    M->>U: 63 يومًا
```

## الشرح

**المخطط.** نعطي النموذج قائمة أدوات، لكل أداة اسم، ووصف قصير يقول متى تُستعمل، ومعاملات بأسماء وأنواع. والنموذج دُرب في مرحلة الضبط على أن يجيب، حين يحتاج أداة، بنص منظم (عادة JSON) يحوي اسم الأداة والمعاملات، بدل الجواب العادي. الوصف مهم جدًا: النموذج يختار الأداة منه، فالوصف الغامض يعني اختيارًا خاطئًا.

**التحقق قبل التنفيذ.** الكود لا يثق بطلب النموذج أبدًا. يتحقق: هل الأداة موجودة؟ هل كل المعاملات المطلوبة موجودة، ولا شيء زائد؟ هل كل معامل من النوع الصحيح؟ ثم ينفذ. وإذا فشل أي شيء، لا يتوقف البرنامج، بل يعيد رسالة خطأ واضحة إلى النموذج: «المعامل value يجب أن يكون رقمًا». النموذج يقرأ الخطأ، ويصحح طلبه في المحاولة التالية، كما رأينا في المخرجات المنظمة (الوحدة 21).

**لا eval أبدًا.** آلة حاسبة سهلة الكتابة بـ`eval(expression)`، لكن `eval` ينفذ أي كود بايثون. والنموذج قد يكتب أي شيء، خاصة إذا قرأ نصًا خبيثًا في صفحة ويب أو بريد (حقن الطلبات، الوحدة 24). الطريقة الآمنة: نحلل التعبير إلى شجرة، ونقبل فقط الأعداد والعمليات الأساسية، ونرفض كل شيء آخر. القاعدة العامة: كل أداة تعطي النموذج أقل صلاحية ممكنة.

**من الدالة إلى المخطط.** بدل كتابة المخطط يدويًا، نستخرجه من الدالة نفسها: اسمها، ونص توثيقها، وأنواع معاملاتها. هكذا يبقى المخطط مطابقًا للكود دائمًا. مكتبات الوكلاء الحقيقية تفعل الشيء نفسه.

## احسبها بيدك

الطلب `{"tool": "convert_units", "args": {"value": "5", "from": "km", "to": "mile"}}`، والدالة معاملاتها `value` و`unit_from` و`unit_to`. المعاملات المفقودة: `unit_from` و`unit_to`. والزائدة: `from` و`to`. يرفض الكود الطلب قبل فحص الأنواع، ويعيد الخطأ بالأسماء الصحيحة، فيصححه النموذج. ولو صُححت الأسماء وبقي `"5"` نصًا، لرفضه فحص النوع.

## جرّبها بالكود

```python
import inspect
import json
from datetime import date
from labs.toolkit import calculate

TOOLS = {}

def tool(function):
    TOOLS[function.__name__] = function
    return function

@tool
def convert_units(value: float, unit_from: str, unit_to: str) -> float:
    """Convert a length between km, mile and m."""
    metres = {"km": 1000, "mile": 1609.344, "m": 1}
    return round(value * metres[unit_from] / metres[unit_to], 3)

@tool
def days_between(start: str, end: str) -> int:
    """Count days between two dates written as YYYY-MM-DD."""
    return (date.fromisoformat(end) - date.fromisoformat(start)).days

tool(calculate)                                                    # آلة حاسبة آمنة من المختبر: لا eval

def schema():
    return [{"name": name, "description": f.__doc__.strip().split("\n")[0],
             "parameters": {p.name: p.annotation.__name__ for p in inspect.signature(f).parameters.values()}}
            for name, f in TOOLS.items()]

def call(request):
    function = TOOLS.get(request["tool"])
    if function is None:
        return {"ok": False, "error": f"unknown tool {request['tool']!r}; available: {sorted(TOOLS)}"}
    parameters = inspect.signature(function).parameters
    missing, extra = set(parameters) - set(request["args"]), set(request["args"]) - set(parameters)
    if missing or extra:
        return {"ok": False, "error": f"missing {sorted(missing)}, unexpected {sorted(extra)}"}
    for name, value in request["args"].items():
        wanted = parameters[name].annotation
        if not (isinstance(value, wanted) or (wanted is float and isinstance(value, int))):
            return {"ok": False, "error": f"{name} must be {wanted.__name__}, got {type(value).__name__}"}
    try:
        return {"ok": True, "result": function(**request["args"])}
    except (ValueError, KeyError) as error:                         # الخطأ رسالة للنموذج، لا توقف للبرنامج
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}

print(json.dumps(schema()[0]))
requests = [                                                        # طلبات بالشكل الذي تخرجه النماذج، محفوظة كي يعمل الكود بلا خادم
    {"tool": "calculate", "args": {"expression": "12 * 7.5 + 3"}},
    {"tool": "convert_units", "args": {"value": "5", "from": "km", "to": "mile"}},
    {"tool": "convert_units", "args": {"value": "5", "unit_from": "km", "unit_to": "mile"}},
    {"tool": "convert_units", "args": {"value": 5, "unit_from": "km", "unit_to": "mile"}},
    {"tool": "days_between", "args": {"start": "2026-12-28", "end": "2027-03-01"}},
    {"tool": "delete_files", "args": {"path": "/"}},
    {"tool": "calculate", "args": {"expression": "__import__('os').remove('notes.txt')"}},
]
for request in requests:
    print(f"{request['tool']:14} -> {call(request)}")
```

```text
{"name": "convert_units", "description": "Convert a length between km, mile and m.", "parameters": {"value": "float", "unit_from": "str", "unit_to": "str"}}
calculate      -> {'ok': True, 'result': 93.0}
convert_units  -> {'ok': False, 'error': "missing ['unit_from', 'unit_to'], unexpected ['from', 'to']"}
convert_units  -> {'ok': False, 'error': 'value must be float, got str'}
convert_units  -> {'ok': True, 'result': 3.107}
days_between   -> {'ok': True, 'result': 63}
delete_files   -> {'ok': False, 'error': "unknown tool 'delete_files'; available: ['calculate', 'convert_units', 'days_between']"}
calculate      -> {'ok': False, 'error': 'ValueError: not allowed: Call(func=Attribute(value=Call(func=Name'}
```

المخطط استُخرج من الدالة نفسها. ثم مرت سبعة طلبات: الحساب نجح. طلب التحويل الأول رُفض لأسماء المعاملات، والثاني لنوع القيمة، والثالث نجح. وحساب الأيام نجح. والأداة غير الموجودة رُفضت مع قائمة الأدوات المتاحة. والأهم: محاولة تنفيذ كود عبر الآلة الحاسبة رُفضت، لأنها لا تقبل إلا الأعداد والعمليات. لو استعملنا `eval`، لحُذف الملف.

## أخطاء شائعة

- **تنفيذ طلب النموذج بلا تحقق.** الأسماء والأنواع تخطئ أحيانًا.
- **استعمال eval أو تنفيذ أوامر نظام من نص النموذج.** باب مفتوح لأي هجوم.
- **إيقاف البرنامج عند خطأ الأداة.** أعد الخطأ رسالة يصحح منها النموذج.
- **وصف غامض للأداة.** النموذج يختار الأداة الخاطئة.
- **أدوات بصلاحيات واسعة.** أداة «نفذ أي أمر» تجعل كل خطأ كارثة.

## تمارين

**1.** دالة `weather(city: str, days: int)`. ماذا يعيد الكود لـ`{"city": "Riyadh", "days": "3"}`؟

<details>
<summary>الحل</summary>

خطأ: `days must be int, got str`.

</details>

**2.** لماذا نقبل عددًا صحيحًا حيث يُطلب عشري، ولا نقبل العكس؟

<details>
<summary>الحل</summary>

لأن 5 تساوي 5.0 بلا خسارة، أما 5.7 فلا تصير عددًا صحيحًا دون فقد معلومات.

</details>

**3.** اكتب وصفًا جيدًا لأداة تبحث في طلبات العملاء.

<details>
<summary>الحل</summary>

مثلًا: «ابحث عن طلب عميل برقم الطلب، وأعد حالته وتاريخ الشحن. لا تعدل الطلب».

</details>

## الخلاصة

- النموذج يطلب الأداة بنص منظم، والكود ينفذ.
- المخطط يُستخرج من الدالة: اسم ووصف ومعاملات بأنواع.
- تحقق قبل التنفيذ، وأعد الخطأ رسالة.
- لا eval أبدًا؛ قسنا: محاولة حذف ملف عبر الآلة الحاسبة رُفضت.

## المراجع

1. Schick et al. (2023)، [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)
2. Patil et al. (2023)، [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)
3. Python documentation، [ast: Abstract Syntax Trees](https://docs.python.org/3/library/ast.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/02-tool-calling.md) · [السابق: ما هو الوكيل؟](../22-agents/01-what-is-an-agent.md) · [التالي: حلقة الوكيل من الصفر](../22-agents/03-agent-loop.md)
<!-- /nav -->
