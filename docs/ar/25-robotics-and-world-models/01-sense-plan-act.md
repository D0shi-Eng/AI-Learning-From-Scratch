<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/01-sense-plan-act.md) · [السابق: بطاقة النموذج والمسؤولية](../24-safety/06-model-cards.md) · [التالي: البحث وتخطيط المسار](../25-robotics-and-world-models/02-search-and-planning.md)
<!-- /nav -->

# الإحساس والتخطيط والفعل

## ماذا ستتعلم

- حلقة الروبوت الأساسية: يحس، ثم يخطط، ثم يفعل، ثم يحس من جديد.
- لماذا الحساسات مشوشة، وكيف يدمج مرشح كالمان القياس مع التوقع.
- التحكم بالتغذية الراجعة (PID): كيف يصحح الروبوت خطأه باستمرار، بقياس.

## المشكلة

روبوت صغير يجب أن يتوقف على بعد 10 أمتار من نقطة البداية. حساس المسافة عنده مشوش: يخطئ بنصف متر في كل قراءة. والمحركات غير دقيقة: أمر «تحرك متر» يحرك 0.9 أو 1.1. إذا أعطيته أمرًا واحدًا «تحرك 10 أمتار» وأغمضت عينيه، تتراكم الأخطاء. وإذا صدق كل قراءة حساس كما هي، يرتجف ذهابًا وإيابًا. كيف يصل بدقة؟

## مثال من الحياة

قيادة سيارة على طريق: لا تدير المقود مرة واحدة وتغمض عينيك. تنظر إلى الطريق باستمرار (تحس)، وتقرر كم تدير (تخطط)، وتدير قليلًا (تفعل)، ثم تنظر من جديد. وحين يتشوش النظر بالضباب، تعتمد أكثر على ما تتوقعه من سرعتك واتجاهك، وأقل على ما تراه. هذا بالضبط ما يفعله الروبوت.

## الفكرة بالرسم

```mermaid
flowchart TB
    S["يحس: قراءة مشوشة"] --> E["يقدّر: يدمج القراءة مع التوقع"]
    E --> P["يخطط: كم بقي؟"]
    P --> A["يفعل: أمر للمحرك"]
    A --> W["العالم يتغير"]
    W --> S
```

## الشرح

**الحلقة.** كل روبوت، من المكنسة الآلية إلى السيارة الذاتية، يكرر الحلقة نفسها عشرات المرات في الثانية. والقوة في التكرار: خطأ في خطوة يُكتشف في القراءة التالية ويُصحح. هذا «التحكم بحلقة مغلقة»، عكس «الحلقة المفتوحة» التي تنفذ أمرًا دون أن تتحقق من نتيجته.

**التقدير: مرشح كالمان.** عند الروبوت مصدرا معلومات عن موقعه: التوقع (أين يجب أن أكون بعد الأمر الذي أعطيته؟) والقياس (ماذا يقول الحساس؟). كلاهما مشوش. مرشح كالمان يدمجهما بمتوسط موزون: الوزن الأكبر للمصدر الأقل تشويشًا. والوزن يُحسب تلقائيًا من التباين: $K = P / (P + R)$، حيث $P$ عدم اليقين في التوقع و$R$ في القياس. ثم يتقلص عدم اليقين بعد كل دمج. والنتيجة أدق من كل مصدر وحده.

**الفعل: متحكم PID.** يحسب أمر المحرك من الخطأ $e$ (المسافة المتبقية) بثلاثة حدود: تناسبي $K_p e$ (خطأ كبير، دفعة كبيرة)، وتكاملي $K_i \sum e$ (يصحح الانحراف الثابت المتراكم)، وتفاضلي $K_d \Delta e$ (يكبح حين يقترب الهدف بسرعة، فيمنع التجاوز). ضبط الثوابت الثلاثة فن: تناسبي كبير جدًا يجعل الروبوت يتجاوز الهدف ويتأرجح. وفي الكود نقارن P وPI؛ فالتفاضلي يضخم ضجيج الحساس إلا مع تقدير نظيف.

## احسبها بيدك

التوقع: الموقع 5.0 بعدم يقين $P = 0.4$. القياس: 5.6 بعدم يقين $R = 0.25$. الوزن $K = 0.4 / (0.4 + 0.25) = 0.615$. التقدير $5.0 + 0.615 \times (5.6 - 5.0) = 5.37$. وعدم اليقين الجديد $(1 - 0.615) \times 0.4 = 0.154$: أقل من كلا المصدرين. التقدير أقرب إلى القياس لأنه أقل تشويشًا.

## جرّبها بالكود

```python
import numpy as np

K = 0.4 / (0.4 + 0.25)
print(f"by hand: estimate {5.0 + K * (5.6 - 5.0):.2f}, uncertainty {(1 - K) * 0.4:.3f}")

TARGET, STEPS = 10.0, 80
SENSOR_NOISE, MOTOR_NOISE = 0.5, 0.1
SLIP, SLOPE = 0.9, -0.03                                                   # العجلات تنزلق 10%، ومنحدر يدفع للخلف

def run(estimator, controller, seed):
    rng = np.random.default_rng(seed)
    position, estimate, uncertainty, integral, path = 0.0, 0.0, 0.01, 0.0, []
    for step in range(STEPS):
        reading = position + rng.normal(0, SENSOR_NOISE)                    # يحس
        if estimator == "kalman":
            gain = uncertainty / (uncertainty + SENSOR_NOISE ** 2)          # يقدّر: يثق بالأقل تشويشًا
            estimate += gain * (reading - estimate)
            uncertainty *= 1 - gain
        else:
            estimate = reading                                              # يصدق الحساس كما هو
        error = TARGET - estimate                                           # يخطط
        integral = np.clip(integral + error, -20, 20)                       # تكامل محدود: يمنع التشبع
        if controller == "open loop":
            command = 0.5 if step < 20 else 0.0                             # خطة ثابتة: 20 × 0.5 = 10 أمتار، بلا نظر
        else:
            kp, ki = controller
            command = np.clip(kp * error + ki * integral, -1, 1)
        position += command * rng.normal(SLIP, MOTOR_NOISE) + SLOPE        # يفعل، والعالم لا يطيع تمامًا
        if estimator == "kalman":
            estimate += command                                             # التوقع: أين يجب أن أكون بعد الأمر
            uncertainty += (MOTOR_NOISE * abs(command)) ** 2 + 0.01
        path.append(position)
    path = np.array(path)
    return abs(path[-1] - TARGET), path.max() - TARGET, np.abs(np.diff(path[-20:])).mean()

setups = [("open loop", "raw", "open loop"), ("P, raw sensor", "raw", (0.5, 0)), ("P, Kalman estimate", "kalman", (0.5, 0)),
          ("PI, Kalman estimate", "kalman", (0.5, 0.01)), ("P too aggressive, Kalman", "kalman", (2.4, 0))]
for name, estimator, controller in setups:
    final, overshoot, jitter = np.array([run(estimator, controller, seed) for seed in range(200)]).mean(0)
    print(f"{name:25} final error {final:.2f} m, overshoot {max(overshoot, 0):.2f} m, jitter at the end {jitter:.3f} m/step")
```

```text
by hand: estimate 5.37, uncertainty 0.154
open loop                 final error 3.38 m, overshoot 0.00 m, jitter at the end 0.030 m/step
P, raw sensor             final error 0.23 m, overshoot 0.53 m, jitter at the end 0.205 m/step
P, Kalman estimate        final error 0.23 m, overshoot 0.01 m, jitter at the end 0.036 m/step
PI, Kalman estimate       final error 0.12 m, overshoot 0.28 m, jitter at the end 0.037 m/step
P too aggressive, Kalman  final error 0.39 m, overshoot 0.66 m, jitter at the end 0.723 m/step
```

الحساب اليدوي مطابق. وفي 200 تجربة لكل إعداد: الحلقة المفتوحة نفذت خطة «10 أمتار» دون أن تنظر، فأضاع انزلاق العجلات والمنحدر أكثر من 3 أمتار. والمتحكم التناسبي مع الحساس الخام وصل قريبًا، لكنه يرتجف في النهاية لأنه يطارد ضجيج كل قراءة. ومرشح كالمان خفض الارتجاف إلى نحو السدس: الروبوت يعرف موقعه أدق من أي قراءة منفردة. لكن بقي انحراف ثابت صغير يسببه المنحدر، فأزاله الحد التكاملي جزئيًا، بثمن تجاوز صغير للهدف. والمتحكم العدواني يتأرجح حول الهدف، كما يتوقع الشرح.

## أخطاء شائعة

- **حلقة مفتوحة لمهمة دقيقة.** الأخطاء تتراكم بلا تصحيح.
- **تصديق كل قراءة حساس.** الروبوت يطارد الضجيج.
- **تناسبي كبير جدًا.** تجاوز للهدف وتأرجح.
- **تكاملي بلا حد.** يتراكم ويسبب تجاوزًا كبيرًا (تشبع التكامل).
- **تقدير عدم يقين خاطئ في مرشح كالمان.** يثق بالمصدر الخطأ.

## تمارين

**1.** التوقع بعدم يقين 1.0، والقياس بعدم يقين 1.0. ما وزن كالمان؟

<details>
<summary>الحل</summary>

$1.0 / (1.0 + 1.0) = 0.5$: متوسط عادي، لأن المصدرين متساويان في الثقة.

</details>

**2.** روبوت يتوقف دائمًا قبل الهدف بقليل. أي حد في PID يصحح ذلك؟

<details>
<summary>الحل</summary>

التكاملي: يجمع الخطأ الصغير الثابت حتى يصير كافيًا لدفع الروبوت إلى الهدف.

</details>

**3.** لماذا يتقلص عدم اليقين بعد كل قياس في مرشح كالمان؟

<details>
<summary>الحل</summary>

لأن دمج مصدرين مستقلين يعطي معلومة أكثر من كل واحد؛ والحركة تعيد زيادته قليلًا لأن المحرك غير دقيق.

</details>

## الخلاصة

- الحلقة: يحس، ويقدّر، ويخطط، ويفعل، ويكرر.
- مرشح كالمان يدمج التوقع والقياس بوزن من عدم اليقين.
- PID: تناسبي وتكاملي وتفاضلي.
- قسنا: الحلقة المفتوحة أضاعت أكثر من 3 أمتار، وكالمان خفض الارتجاف، والتكاملي أزال جزءًا من الانحراف الثابت.

## المراجع

1. Kalman (1960)، [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552)
2. Thrun (2002)، [Probabilistic Robotics](https://doi.org/10.1145/504729.504754)
3. Åström & Murray (2021)، [Feedback Systems: An Introduction for Scientists and Engineers](https://fbswiki.org/wiki/index.php/Main_Page)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/01-sense-plan-act.md) · [السابق: بطاقة النموذج والمسؤولية](../24-safety/06-model-cards.md) · [التالي: البحث وتخطيط المسار](../25-robotics-and-world-models/02-search-and-planning.md)
<!-- /nav -->
