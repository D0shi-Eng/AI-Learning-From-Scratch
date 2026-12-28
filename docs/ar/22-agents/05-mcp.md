<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/05-mcp.md) · [السابق: التخطيط والتصحيح](../22-agents/04-planning.md) · [التالي: الأنظمة متعددة الوكلاء](../22-agents/06-multi-agent.md)
<!-- /nav -->

# MCP

## ماذا ستتعلم

- ما المشكلة التي يحلها بروتوكول سياق النموذج (MCP): أداة تُكتب مرة وتعمل مع كل تطبيق.
- رسائل MCP الأساسية: JSON-RPC، و`tools/list`، و`tools/call`، ونوعا الخطأ.
- بناء خادم MCP صغير يتبع مراجعة المواصفة 2026-07-28، وعميل يتحدث معه.

## المشكلة

كتبت أداة تبحث في قاعدة بيانات شركتك. تريد استعمالها من مساعد البرمجة، ومن تطبيق الدردشة، ومن وكيل داخلي. كل تطبيق له طريقته في تعريف الأدوات واستدعائها. هل تكتب الأداة ثلاث مرات؟ ومع عشرة تطبيقات وعشرين أداة، تصير 200 وصلة مختلفة. هذه مشكلة قديمة في البرمجيات، وحلها المعروف: بروتوكول مشترك.

## مثال من الحياة

منفذ USB: قبله، كان لكل جهاز وصلته الخاصة: للطابعة وصلة، وللفأرة أخرى، وللكاميرا ثالثة. بعده، أي جهاز يعمل مع أي حاسوب، لأن الطرفين يتكلمان اللغة نفسها. MCP يحاول أن يكون «USB» الأدوات: خادم يعرض أدوات، وأي عميل يفهم البروتوكول يستعملها.

## الفكرة بالرسم

```mermaid
flowchart RL
    A1["مساعد البرمجة"] --> P(("MCP"))
    A2["تطبيق الدردشة"] --> P
    A3["وكيل داخلي"] --> P
    P --> S1["خادم: قاعدة البيانات"]
    P --> S2["خادم: الملفات"]
    P --> S3["خادم: التقويم"]
```

## الشرح

**الأطراف.** «المضيف» تطبيق يستعمله الإنسان، مثل مساعد برمجة. داخله «عميل» MCP يتصل بـ«خادم» MCP. الخادم برنامج صغير يعرض قدرات: أدوات يستدعيها النموذج، وموارد يقرؤها (ملفات، سجلات)، وقوالب طلبات جاهزة. والنقل إما عبر stdin/stdout لخادم محلي، رسالة JSON في كل سطر، وإما عبر HTTP لخادم بعيد.

**JSON-RPC.** كل رسالة كائن JSON فيه `"jsonrpc": "2.0"`، ورقم `id` يربط الجواب بالطلب، واسم `method`، و`params`. والجواب يحوي `result` عند النجاح أو `error` برمز ورسالة. طريقتان أساسيتان للأدوات: `tools/list` تعيد قائمة الأدوات، لكل أداة اسم ووصف و`inputSchema` بصيغة JSON Schema؛ و`tools/call` تستدعي أداة باسمها و`arguments`، فتعيد `content`، قائمة أجزاء (نص أو صورة)، و`isError`.

**نوعا الخطأ.** المواصفة تفرق بينهما بوضوح. «خطأ البروتوكول»: الطلب نفسه خاطئ، كأداة غير موجودة؛ يعود خطأ JSON-RPC برمز مثل `-32602`. و«خطأ التنفيذ»: الأداة موجودة لكن المدخل خاطئ أو فشلت العملية؛ يعود نتيجة عادية فيها `isError: true` ونص يشرح الخطأ. الثاني يُعطى للنموذج كي يصحح نفسه، تمامًا كما فعلنا في الدرسين السابقين.

**الإصدار في كل طلب.** في مراجعة 2026-07-28، صار كل طلب يحمل في `_meta` إصدار البروتوكول ومعلومات العميل، والخادم يخدم كل طلب مستقلًا بلا جلسة. والمراجعات حتى 2025-11-25 كانت تبدأ بمصافحة `initialize`. إذا طلب العميل إصدارًا لا يدعمه الخادم، يعود خطأ برمز `-32022` وقائمة الإصدارات المدعومة، فيعيد العميل المحاولة بإصدار مشترك. البروتوكول يتطور بسرعة، فاقرأ المواصفة الحالية دائمًا قبل البناء.

**الأمان.** خادم MCP كود يعمل بصلاحياتك. تثبيت خادم من مصدر مجهول كتثبيت أي برنامج مجهول. والمواصفة تلزم الخوادم بالتحقق من كل مدخل والتحكم في الوصول. ووصف الأداة نفسه نص يقرؤه النموذج، فقد يحوي تعليمات خبيثة (الوحدة 24).

## احسبها بيدك

عشرة تطبيقات وعشرون أداة. بلا بروتوكول مشترك: كل تطبيق يحتاج وصلة لكل أداة، أي $10 \times 20 = 200$ وصلة. مع MCP: كل تطبيق يكتب عميلًا واحدًا، وكل أداة خادمًا واحدًا، أي $10 + 20 = 30$. وإضافة تطبيق جديد تكلف وصلة واحدة بدل عشرين.

## جرّبها بالكود

```python
import inspect
import json
from labs.toolkit import Tools, calculate

VERSION = "2026-07-28"
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array"}
tools = Tools()
tools.register(calculate)

@tools.register
def days_in_month(year: int, month: int) -> int:
    """Return the number of days in a month."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1 to 12, got {month}")
    return [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]

def input_schema(function):
    parameters = inspect.signature(function).parameters
    return {"type": "object", "properties": {n: {"type": JSON_TYPES[p.annotation]} for n, p in parameters.items()},
            "required": list(parameters)}

def handle(line):
    """خادم: سطر JSON يدخل، سطر JSON يخرج، بلا جلسة"""
    request = json.loads(line)
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    params = request.get("params", {})
    asked = params.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion")
    if asked != VERSION:
        reply["error"] = {"code": -32022, "message": "Unsupported protocol version", "data": {"supported": [VERSION], "requested": asked}}
    elif request["method"] == "tools/list":
        reply["result"] = {"resultType": "complete", "tools": [
            {"name": n, "description": f.__doc__.strip().split("\n")[0], "inputSchema": input_schema(f)} for n, f in tools.functions.items()]}
    elif request["method"] == "tools/call":
        if params["name"] not in tools.functions:
            reply["error"] = {"code": -32602, "message": f"Unknown tool: {params['name']}"}     # خطأ بروتوكول
        else:
            outcome = tools.call({"tool": params["name"], "args": params.get("arguments", {})})
            text = str(outcome["result"]) if outcome["ok"] else outcome["error"]
            reply["result"] = {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": not outcome["ok"]}   # خطأ التنفيذ نتيجة يقرؤها النموذج
    else:
        reply["error"] = {"code": -32601, "message": f"Method not found: {request['method']}"}
    return json.dumps(reply)

counter = iter(range(1, 100))

def send(method, params=None, version=VERSION):
    meta = {"io.modelcontextprotocol/protocolVersion": version, "io.modelcontextprotocol/clientInfo": {"name": "lesson-client", "version": "1.0"}}
    line = json.dumps({"jsonrpc": "2.0", "id": next(counter), "method": method, "params": {**(params or {}), "_meta": meta}})
    return json.loads(handle(line))                                 # في الواقع: يُكتب السطر إلى stdin الخادم ويُقرأ الجواب من stdout

listing = send("tools/list")["result"]["tools"]
print("tools/list ->", [t["name"] for t in listing])
print("schema of days_in_month:", json.dumps(listing[1]["inputSchema"]))
for name, arguments in [("days_in_month", {"year": 2028, "month": 2}), ("days_in_month", {"year": 2028, "month": 13}),
                        ("calculate", {"expression": "2 ** 10"}), ("send_email", {"to": "x"})]:
    answer = send("tools/call", {"name": name, "arguments": arguments})
    shown = answer.get("result") or answer.get("error")
    print(f"tools/call {name} {arguments} ->", json.dumps(shown))
print("old client ->", json.dumps(send("tools/list", version="2024-11-05")["error"]))
```

```text
tools/list -> ['calculate', 'days_in_month']
schema of days_in_month: {"type": "object", "properties": {"year": {"type": "integer"}, "month": {"type": "integer"}}, "required": ["year", "month"]}
tools/call days_in_month {'year': 2028, 'month': 2} -> {"resultType": "complete", "content": [{"type": "text", "text": "29"}], "isError": false}
tools/call days_in_month {'year': 2028, 'month': 13} -> {"resultType": "complete", "content": [{"type": "text", "text": "ValueError: month must be 1 to 12, got 13"}], "isError": true}
tools/call calculate {'expression': '2 ** 10'} -> {"resultType": "complete", "content": [{"type": "text", "text": "1024"}], "isError": false}
tools/call send_email {'to': 'x'} -> {"code": -32602, "message": "Unknown tool: send_email"}
old client -> {"code": -32022, "message": "Unsupported protocol version", "data": {"supported": ["2026-07-28"], "requested": "2024-11-05"}}
```

الخادم أعاد أداتيه مع مخطط كل منهما بصيغة JSON Schema، مستخرجًا من الدالة نفسها. والاستدعاء الصحيح أعاد نتيجة نصية بـ`isError: false`. والشهر 13 أعاد نتيجة بـ`isError: true` ورسالة واضحة يصحح منها النموذج. أما الأداة غير الموجودة فأعادت خطأ بروتوكول برمز `-32602`. والعميل القديم تلقى `-32022` مع الإصدار المدعوم. كل هذا من دالة واحدة `handle`: سطر JSON يدخل، وسطر يخرج. هذه بساطة البروتوكول، وهي سبب انتشاره.

## أخطاء شائعة

- **الخلط بين نوعي الخطأ.** خطأ المدخل نتيجة بـ`isError`، لا خطأ بروتوكول؛ وإلا لا يراه النموذج غالبًا.
- **تثبيت خوادم من مصادر مجهولة.** الخادم كود يعمل بصلاحياتك.
- **الثقة بوصف الأداة.** قد يحوي تعليمات خبيثة للنموذج.
- **الاعتماد على مراجعة قديمة من المواصفة.** البروتوكول يتغير؛ اقرأ الحالية.
- **أدوات تكشف أكثر مما يلزم.** خادم ملفات لا يحتاج الوصول إلى القرص كله.

## تمارين

**1.** خمسة تطبيقات وثماني أدوات. كم وصلة بلا بروتوكول مشترك، وكم مع MCP؟

<details>
<summary>الحل</summary>

$5 \times 8 = 40$ بلا بروتوكول، و$5 + 8 = 13$ مع MCP.

</details>

**2.** أداة بحث فشلت لأن الخدمة الخارجية لا ترد. أي نوع خطأ تعيد؟

<details>
<summary>الحل</summary>

خطأ تنفيذ: نتيجة بـ`isError: true` ونص يشرح الفشل، كي يقرر النموذج إعادة المحاولة أو طريقًا آخر.

</details>

**3.** ما فائدة `id` في رسائل JSON-RPC؟

<details>
<summary>الحل</summary>

يربط كل جواب بطلبه، فيعمل العميل بطلبات متعددة في الوقت نفسه دون خلط.

</details>

## الخلاصة

- MCP بروتوكول مشترك: أداة تُكتب مرة وتعمل مع كل عميل.
- رسائل JSON-RPC، و`tools/list` للمخططات، و`tools/call` للاستدعاء.
- خطأ البروتوكول للطلب الخاطئ، و`isError` لخطأ التنفيذ الذي يصححه النموذج.
- في مراجعة 2026-07-28 يحمل كل طلب إصداره في `_meta`؛ اقرأ المواصفة الحالية دائمًا.

## المراجع

1. Model Context Protocol، [Specification, revision 2026-07-28: Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
2. Model Context Protocol، [Specification, revision 2026-07-28: Versioning and compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/lifecycle)
3. JSON-RPC Working Group، [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/05-mcp.md) · [السابق: التخطيط والتصحيح](../22-agents/04-planning.md) · [التالي: الأنظمة متعددة الوكلاء](../22-agents/06-multi-agent.md)
<!-- /nav -->
