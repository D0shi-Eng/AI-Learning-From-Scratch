<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/01-serve-an-api.md) · [السابق: تقييم الوكلاء](../22-agents/07-evaluating-agents.md) · [التالي: Docker](../23-mlops/02-docker.md)
<!-- /nav -->

# انشر نموذجك كـAPI

## ماذا ستتعلم

- كيف يصل نموذجك إلى الناس: واجهة برمجية (API) تستقبل طلبًا وتعيد تنبؤًا.
- بناء خادم HTTP صغير بمكتبة بايثون القياسية: نقطة تنبؤ، ونقطة صحة، وتحقق من المدخلات.
- لماذا يُحمل النموذج مرة واحدة، ولماذا ترفض الواجهة المدخلات الخاطئة برمز 400.

## المشكلة

دربت نموذجًا ممتازًا في دفتر Jupyter. صديقك يريد استعماله من تطبيق جوال، وزميلك من موقع ويب. لن ترسل لهم الدفتر وتطلب تثبيت بايثون وPyTorch. تريد عنوانًا على الشبكة: يرسلون إليه بيانات، فيعود التنبؤ. وتريد أن يرفض البيانات الخاطئة بوضوح، لا أن ينهار، أو الأسوأ: أن يعيد تنبؤًا لا معنى له بصمت.

## مثال من الحياة

نافذة طلبات في مطعم وجبات سريعة: الزبون لا يدخل المطبخ. يقدم طلبًا بصيغة معروفة («برجر، بلا بصل»)، والموظف يتحقق أن الطلب في القائمة، ثم يعود بالوجبة. وإذا طلب شيئًا غير موجود، يُقال له ذلك فورًا. المطبخ (النموذج) جاهز طوال اليوم، لا يُبنى من جديد مع كل طلب.

## الفكرة بالرسم

```mermaid
sequenceDiagram
    participant A as التطبيق
    participant S as الخادم
    participant M as النموذج (محمل مرة)
    A->>S: POST /predict {"features": [...]}
    S->>S: تحقق: العدد والنوع
    S->>M: predict
    M->>S: الفئة + الاحتمال
    S->>A: 200 {"label": "...", "probability": ...}
    A->>S: POST /predict {"features": "abc"}
    S->>A: 400 {"error": "..."}
```

## الشرح

**HTTP في جملتين.** العميل يرسل طلبًا فيه طريقة (GET للقراءة، POST للإرسال) ومسار مثل `/predict` وجسم بيانات، عادة JSON. والخادم يعيد رمز حالة وجسمًا: 200 نجاح، و400 «طلبك خاطئ»، و404 «لا يوجد هذا المسار»، و500 «خطأ عندي». الرمز الصحيح مهم: تطبيق العميل يقرر بناء عليه هل يعيد المحاولة أم يصحح طلبه.

**حمّل النموذج مرة واحدة.** تحميل النموذج من القرص قد يأخذ ثواني، وتحميله مع كل طلب يجعل كل طلب بطيئًا. نحمّله مرة عند بدء الخادم، ونبقيه في الذاكرة. ونقطة `/health` تقول لمن يدير الخادم «أنا جاهز»: أنظمة النشر تفحصها قبل أن ترسل الطلبات، وتعيد تشغيل الخادم إن توقفت عن الرد.

**تحقق من كل مدخل.** الواجهة حد ثقة: أي أحد قد يرسل أي شيء. نتحقق أن الجسم JSON صحيح، وأن الحقل موجود، وأن عدد الميزات صحيح، وأن كل قيمة رقم. والأهم: نتحقق أن القيم في المدى المعقول. نموذج زهور دُرب على أطوال بين 0 و8 سنتيمترات سيعيد تنبؤًا واثقًا لطول 9,000، وهذا أخطر من رسالة خطأ.

**من التجربة إلى الإنتاج.** هنا نستعمل `http.server` من مكتبة بايثون القياسية كي يعمل الكود بلا أي تثبيت، وكي ترى كل خطوة. وفي الإنتاج تُستعمل أطر مثل FastAPI، تولد التحقق والتوثيق من أنواع البيانات تلقائيًا، وتخدم طلبات كثيرة بالتوازي. والفكرة نفسها: حمّل مرة، تحقق، تنبأ، أعد رمزًا صحيحًا.

## احسبها بيدك

نموذج يأخذ 4 ميزات. الطلب `{"features": [5.1, 3.5, 1.4]}` فيه 3 فقط: 400. و`{"features": [5.1, 3.5, 1.4, "x"]}`: الرابعة ليست رقمًا: 400. و`{"features": [5.1, 3.5, 1.4, 900]}`: رقم، لكن خارج مدى التدريب (الأقصى نحو 2.5 للميزة الرابعة): 400 أيضًا. فقط `{"features": [5.1, 3.5, 1.4, 0.2]}` يصل إلى النموذج.

## جرّبها بالكود

```python
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=1000).fit(iris.data, iris.target)   # يُحمل مرة واحدة عند بدء الخادم
low, high = iris.data.min(0), iris.data.max(0)
margin = (high - low) * 0.25                                           # هامش حول مدى التدريب

def validate(body):
    try:
        features = json.loads(body)["features"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, 'send JSON like {"features": [4 numbers]}'
    if not isinstance(features, list) or len(features) != 4:
        return None, "features must be a list of 4 numbers"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in features):
        return None, "every feature must be a number"
    x = np.array(features, float)
    if np.any(x < low - margin) or np.any(x > high + margin):
        return None, "values outside the range the model was trained on"
    return x, None

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"status": "ok"}) if self.path == "/health" else self.reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "not found"})
        x, error = validate(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if error:
            return self.reply(400, {"error": error})                    # الطلب الخاطئ لا يصل إلى النموذج
        probabilities = model.predict_proba([x])[0]
        best = int(probabilities.argmax())
        self.reply(200, {"label": str(iris.target_names[best]), "probability": round(float(probabilities[best]), 3)})

    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)               # المنفذ 0: النظام يختار منفذًا حرًا
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"

def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode() if not isinstance(payload, str) else payload.encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data), timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())

print("GET  /health ->", *call("/health"))
for payload in ({"features": [5.1, 3.5, 1.4, 0.2]}, {"features": [6.7, 3.0, 5.2, 2.3]}, {"features": [5.1, 3.5, 1.4]},
                {"features": [5.1, 3.5, 1.4, "x"]}, {"features": [5.1, 3.5, 1.4, 900]}, "not json"):
    print(f"POST /predict {json.dumps(payload):38} ->", *call("/predict", payload))
print("GET  /train  ->", *call("/train"))
server.shutdown()
```

```text
GET  /health -> 200 {'status': 'ok'}
POST /predict {"features": [5.1, 3.5, 1.4, 0.2]}     -> 200 {'label': 'setosa', 'probability': 0.982}
POST /predict {"features": [6.7, 3.0, 5.2, 2.3]}     -> 200 {'label': 'virginica', 'probability': 0.92}
POST /predict {"features": [5.1, 3.5, 1.4]}          -> 400 {'error': 'features must be a list of 4 numbers'}
POST /predict {"features": [5.1, 3.5, 1.4, "x"]}     -> 400 {'error': 'every feature must be a number'}
POST /predict {"features": [5.1, 3.5, 1.4, 900]}     -> 400 {'error': 'values outside the range the model was trained on'}
POST /predict "not json"                             -> 400 {'error': 'send JSON like {"features": [4 numbers]}'}
GET  /train  -> 404 {'error': 'not found'}
```

الخادم بدأ على منفذ حر، ونقطة الصحة ردت بـ200. الطلبان الصحيحان أعادا الفئة واحتمالها. أما الطلبات الأربعة الخاطئة فرُفضت كلها بـ400 ورسالة تقول للعميل بالضبط ما الخطأ، ومنها طول 900 الذي كان النموذج سيعطيه تنبؤًا واثقًا لو وصله. والمسار غير الموجود أعاد 404. هذا هيكل كل واجهة نموذج في الإنتاج، مهما كبرت.

## أخطاء شائعة

- **تحميل النموذج مع كل طلب.** كل طلب يصير بطيئًا.
- **بلا تحقق من المدخلات.** الواجهة حد ثقة؛ أي أحد يرسل أي شيء.
- **قبول قيم خارج مدى التدريب.** تنبؤ واثق بلا معنى أخطر من خطأ.
- **رمز 200 مع رسالة خطأ.** العميل لا يعرف أن طلبه فشل.
- **بلا نقطة صحة.** نظام النشر لا يعرف متى الخادم جاهز أو متوقف.

## تمارين

**1.** ما الرمز المناسب حين ينفد ذاكرة الخادم أثناء التنبؤ؟

<details>
<summary>الحل</summary>

500: الخطأ عند الخادم، لا في طلب العميل.

</details>

**2.** لماذا نستعمل المنفذ 0 في الكود؟

<details>
<summary>الحل</summary>

كي يختار النظام منفذًا حرًا، فلا يفشل الخادم إذا كان منفذ محدد مشغولًا.

</details>

**3.** مدى الميزة في التدريب من 1 إلى 7، والهامش 25% من المدى. ما أقصى قيمة مقبولة؟

<details>
<summary>الحل</summary>

$7 + 0.25 \times 6 = 8.5$.

</details>

## الخلاصة

- الواجهة: طلب HTTP بـJSON، وتنبؤ يعود برمز حالة صحيح.
- حمّل النموذج مرة، وأضف نقطة صحة.
- تحقق من الشكل والنوع والمدى؛ قسنا: أربعة طلبات خاطئة رُفضت بـ400.
- في الإنتاج أطر مثل FastAPI، والفكرة نفسها.

## المراجع

1. Python documentation، [http.server: HTTP servers](https://docs.python.org/3/library/http.server.html)
2. Fielding, Nottingham & Reschke (2022)، [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110)
3. FastAPI، [First steps](https://fastapi.tiangolo.com/tutorial/first-steps/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/01-serve-an-api.md) · [السابق: تقييم الوكلاء](../22-agents/07-evaluating-agents.md) · [التالي: Docker](../23-mlops/02-docker.md)
<!-- /nav -->
