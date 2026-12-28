<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/03-structured-output.md) · [السابق: System Prompt](../21-prompting-and-rag/02-system-prompts.md) · [التالي: البحث المتجهي](../21-prompting-and-rag/04-vector-search.md)
<!-- /nav -->

# مخرجات منظمة

## ماذا ستتعلم

- لماذا تحتاج البرامج إلى مخرجات منظمة مثل JSON، لا نصًا حرًا.
- التحقق من المخرج بمخطط، وحلقة الإصلاح حين يفشل.
- فك الترميز المقيد: منع النموذج من كتابة أي رمز يخالف الشكل المطلوب.

## المشكلة

تريد أن يقرأ برنامجك آلاف رسائل العملاء ويستخرج من كل رسالة: نوع المشكلة، ورقم الطلب، ودرجة الاستعجال، ثم يضعها في قاعدة بيانات. النموذج يجيب بجمل لطيفة مثل «بالتأكيد! يبدو أن العميل غاضب...». البرنامج لا يفهم الجمل اللطيفة. يحتاج شكلًا ثابتًا: حقولًا بأسماء معروفة وأنواع معروفة، كل مرة، بلا استثناء. وخطأ واحد في الشكل يوقف البرنامج كله.

## مثال من الحياة

استمارة حكومية: لا تُقبل رسالة حرة تشرح فيها حالتك، بل خانات محددة: الاسم، والتاريخ بصيغة معينة، ورقم الهوية بعشرة أرقام. الموظف يرد الاستمارة إذا كانت خانة فارغة أو مكتوبة خطأ. المخطط هو الاستمارة، والتحقق هو الموظف، والإصلاح هو أن تعيد تعبئة الخانة الخاطئة.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["الطلب + المخطط"] --> M["النموذج"]
    M --> V{"تحقق من المخطط"}
    V -->|"صحيح"| D["البرنامج يستعمل البيانات"]
    V -->|"خطأ"| R["أعد الطلب مع رسالة الخطأ"]
    R --> M
```

## الشرح

**JSON والمخطط.** JSON صيغة نصية بسيطة لكائنات وقوائم، تفهمها كل لغات البرمجة. والمخطط (Schema) يصف الشكل المطلوب: الحقول الإلزامية، ونوع كل حقل، والقيم المسموحة. نضع المخطط في الطلب، ونطلب الجواب بـJSON فقط بلا أي نص حوله.

**التحقق ثم الإصلاح.** النموذج يخطئ أحيانًا رغم الطلب: يضيف «بالتأكيد!» قبل JSON، أو ينسى حقلًا، أو يكتب قيمة غير مسموحة. لذلك نتحقق دائمًا في الكود: نستخرج JSON، ونفحصه بالمخطط. وإذا فشل، نعيد الطلب ومعه رسالة الخطأ المحددة: «الحقل urgency مفقود». رسالة خطأ واضحة تجعل المحاولة الثانية تنجح غالبًا. ونضع حدًا للمحاولات، ثم نسجل الحالة الفاشلة بدل أن ندور بلا نهاية.

**فك الترميز المقيد.** طريقة أقوى: لا ننتظر الخطأ ثم نصلحه، بل نمنعه. في كل خطوة توليد، يخرج النموذج درجة لكل رمز في المفردات. قبل الاختيار، نحذف كل رمز يجعل النص مخالفًا للشكل، بوضع درجته سالب ما لا نهاية. فيبقى الاختيار بين الرموز الصحيحة فقط. النتيجة صحيحة الشكل دائمًا، بالبناء لا بالأمل. مكتبات وخوادم كثيرة تفعل هذا بمخططات JSON أو قواعد نحوية كاملة.

**الشكل الصحيح لا يعني المحتوى الصحيح.** فك الترميز المقيد يضمن أن الجواب JSON صحيح بالحقول المطلوبة، لا أن رقم الطلب صحيح. النموذج قد يملأ الخانات بثقة بقيم خاطئة. فتحقق من المحتوى أيضًا حيث تستطيع: هل رقم الطلب موجود فعلًا في قاعدة البيانات؟

## احسبها بيدك

المسموح: `positive` و`negative` و`neutral`. النموذج كتب `ne`. الرموز التالية الممكنة: `g` (نحو negative) و`u` (نحو neutral) فقط؛ كل حرف آخر يُحذف. إذا كانت أعلى درجة للحرف `x`، فهو محذوف، ونأخذ الأعلى بين `g` و`u`. وبعد `neg` لا يبقى إلا مسار واحد حتى النهاية.

## جرّبها بالكود

```python
import json
import re
import numpy as np

SCHEMA = {"problem": str, "order": int, "urgency": ["low", "medium", "high"]}

def validate(text):
    found = re.search(r"\{.*\}", text, re.S)                  # تجاهل أي نص حول JSON
    if not found:
        return None, "no JSON object found"
    try:
        data = json.loads(found.group())
    except json.JSONDecodeError as error:
        return None, f"invalid JSON: {error.msg}"
    for field, rule in SCHEMA.items():
        if field not in data:
            return None, f"the field {field} is missing"
        if isinstance(rule, list) and data[field] not in rule:
            return None, f"{field} must be one of {rule}"
        if isinstance(rule, type) and not isinstance(data[field], rule):
            return None, f"{field} must be {rule.__name__}"
    return data, None

replies = iter([                                                 # ردود نموذج حقيقية الشكل لكنها محفوظة هنا كي يعمل الكود بلا خادم
    'Sure! Here is the data: {"problem": "broken item", "order": "4411"}',
    '{"problem": "broken item", "order": 4411}',
    '{"problem": "broken item", "order": 4411, "urgency": "high"}',
])
prompt = "Extract the fields as JSON."
for attempt in range(1, 4):
    data, error = validate(next(replies))
    print(f"attempt {attempt}: {'valid ' + str(data) if data else 'error: ' + error}")
    if data:
        break
    prompt += f"\nYour previous answer was rejected: {error}. Answer with JSON only."

labels, letters = ["positive", "negative", "neutral"], "abcdefghijklmnopqrstuvwxyz"

def decode(scores_for, constrained):
    text = ""
    while text not in labels and len(text) < 8:
        scores = scores_for(text).copy()
        if constrained:
            allowed = {label[len(text)] for label in labels if label.startswith(text)}
            scores[[i for i, ch in enumerate(letters) if ch not in allowed]] = -np.inf   # احذف كل حرف يكسر الشكل
        text += letters[int(np.argmax(scores))]
    return text

valid = {False: 0, True: 0}
for seed in range(200):
    rng = np.random.default_rng(seed)
    table = {}
    model = lambda text: table.setdefault(text, rng.normal(size=26))   # نموذج عشوائي: أسوأ حالة ممكنة
    for constrained in (False, True):
        valid[constrained] += decode(model, constrained) in labels
print(f"valid labels from 200 random models: free decoding {valid[False]}, constrained decoding {valid[True]}")
```

```text
attempt 1: error: order must be int
attempt 2: error: the field urgency is missing
attempt 3: valid {'problem': 'broken item', 'order': 4411, 'urgency': 'high'}
valid labels from 200 random models: free decoding 0, constrained decoding 200
```

المحاولة الأولى فشلت لأن رقم الطلب كُتب نصًا لا عددًا (ولاحظ أن الكود تجاهل «Sure!» واستخرج JSON). الثانية أصلحت الرقم لكنها نسيت حقل الاستعجال، والثالثة صحيحة. وفي التجربة الثانية استعملنا أسوأ «نموذج» ممكن: درجات عشوائية تمامًا. بلا قيد، نادرًا جدًا ما يكتب كلمة مسموحة. ومع القيد، كل الإجابات صحيحة الشكل، رغم أن النموذج لا يعرف شيئًا. هذه قوة فك الترميز المقيد: الضمان يأتي من الكود، لا من ذكاء النموذج.

## أخطاء شائعة

- **الثقة بأن النموذج سيلتزم بالشكل دائمًا.** تحقق في الكود كل مرة.
- **إعادة المحاولة بلا رسالة الخطأ.** النموذج يكرر الخطأ نفسه.
- **محاولات بلا حد.** ضع حدًا وسجل الحالات الفاشلة.
- **الخلط بين الشكل الصحيح والمحتوى الصحيح.** تحقق من القيم أيضًا.
- **مخطط معقد جدًا.** حقول كثيرة متداخلة تزيد الأخطاء؛ قسم المهمة.

## تمارين

**1.** المسموح `yes` و`no`. النموذج لم يكتب شيئًا بعد. ما الحروف المسموحة؟

<details>
<summary>الحل</summary>

`y` و`n` فقط.

</details>

**2.** ما الخطأ الذي سيعيده المدقق في الكود لـ`{"problem": "late", "order": 7, "urgency": "urgent"}`؟

<details>
<summary>الحل</summary>

`urgency must be one of ['low', 'medium', 'high']`.

</details>

**3.** لماذا لا يكفي فك الترميز المقيد وحده لاستخراج رقم الطلب؟

<details>
<summary>الحل</summary>

لأنه يضمن أن الحقل رقم صحيح، لا أنه الرقم الصحيح؛ نتحقق منه في قاعدة البيانات.

</details>

## الخلاصة

- البرامج تحتاج شكلًا ثابتًا: JSON بمخطط.
- تحقق في الكود، وأعد المحاولة مع رسالة الخطأ، وبحد أقصى.
- فك الترميز المقيد يمنع الأخطاء بالبناء؛ قسنا: كل الإجابات صحيحة الشكل حتى من نموذج عشوائي.
- الشكل الصحيح ليس محتوى صحيحًا.

## المراجع

1. Willard & Louf (2023)، [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
2. JSON Schema، [Getting started](https://json-schema.org/learn/getting-started-step-by-step)
3. llama.cpp، [GBNF grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/03-structured-output.md) · [السابق: System Prompt](../21-prompting-and-rag/02-system-prompts.md) · [التالي: البحث المتجهي](../21-prompting-and-rag/04-vector-search.md)
<!-- /nav -->
