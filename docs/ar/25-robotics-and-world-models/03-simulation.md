<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/03-simulation.md) · [السابق: البحث وتخطيط المسار](../25-robotics-and-world-models/02-search-and-planning.md) · [التالي: نماذج العالم](../25-robotics-and-world-models/04-world-models.md)
<!-- /nav -->

# المحاكاة

## ماذا ستتعلم

- لماذا تتدرب الروبوتات في المحاكاة قبل العالم الحقيقي.
- كيف تعمل المحاكاة الفيزيائية خطوة بخطوة، ولماذا تختلف طرق التكامل في دقتها.
- فجوة المحاكاة والواقع، وكيف تسدها العشوائية في المجال، بقياس.

## المشكلة

تدريب روبوت يمشي بالتعلم المعزز (الوحدة 15) يحتاج ملايين المحاولات. في العالم الحقيقي، كل سقطة قد تكسر الروبوت، وكل محاولة تأخذ ثواني. ملايين المحاولات تعني سنوات وروبوتات محطمة. في المحاكاة، المحاولة تأخذ جزءًا من الثانية، والسقوط مجاني، ويمكن تشغيل ألف نسخة معًا. لكن المحاكاة ليست الواقع: سياسة ممتازة في المحاكاة قد تسقط فور تشغيلها على الروبوت الحقيقي.

## مثال من الحياة

الطيار يتدرب ساعات طويلة في جهاز محاكاة الطيران قبل أن يقود طائرة حقيقية. يتدرب على الأعطال والعواصف بأمان. لكن مدربه لا يكرر الظروف نفسها كل مرة: يغير الرياح، والحمولة، ويعطل محركًا فجأة. لو تدرب الطيار على يوم مثالي واحد، لارتبك في أول يوم مختلف. التنوع في التدريب هو ما يجعل المهارة تنتقل إلى الواقع.

## الفكرة بالرسم

```mermaid
flowchart LR
    S1["محاكاة بثوابت مثالية"] --> P1["سياسة مضبوطة على عالم واحد"]
    S2["محاكاة بثوابت عشوائية: الطول، والتأخير"] --> P2["سياسة متينة لعوالم كثيرة"]
    P1 --> R["الواقع: ثوابت مجهولة"]
    P2 --> R
```

## الشرح

**المحاكاة خطوة بخطوة.** قوانين الحركة تعطي التسارع من القوى. المحاكي يتقدم بخطوات زمنية صغيرة $\Delta t$: يحسب التسارع، ثم يحدّث السرعة، ثم الموقع. هذا «التكامل العددي». وطريقة أويلر الصريحة البسيطة تحدّث الموقع بالسرعة القديمة، فتضيف طاقة صغيرة في كل خطوة: البندول يتأرجح أعلى فأعلى بلا سبب. وطريقة أويلر شبه الضمنية تحدّث السرعة أولًا ثم تستعملها للموقع، فتحافظ على الطاقة تقريبًا بالتكلفة نفسها. فرق سطر واحد يحدد هل المحاكاة تنفجر أم لا.

**فجوة المحاكاة والواقع.** المحاكي يفترض ثوابت: الكتلة، والطول، والاحتكاك، وزمن استجابة المحرك. الواقع يختلف عنها دائمًا قليلًا، ولا نعرف الفرق بالضبط. والسياسة المضبوطة على ثوابت محددة قد تستغل خصائص لا توجد في الواقع، كمحرك يستجيب فورًا. فتنجح في المحاكاة وتفشل خارجها.

**العشوائية في المجال.** بدل محاولة جعل المحاكي مطابقًا للواقع تمامًا (مستحيل)، نجعل الواقع حالة من حالات كثيرة رآها النموذج. في كل حلقة تدريب نختار الثوابت عشوائيًا من مدى واسع: طول بين 0.5 و1.5، وتأخير المحرك بين 0 و5 خطوات. السياسة التي تنجح في كل هذه العوالم تكون غالبًا متينة بما يكفي للواقع، لأنه واحد منها. والثمن: سياسة أكثر تحفظًا، وتدريب أطول.

## احسبها بيدك

بندول ساكن عند زاوية صغيرة، السرعة $\omega = 0$، والتسارع $\alpha = -10$. خطوة $\Delta t = 0.1$. أويلر الصريح: الموقع يتحدث بالسرعة القديمة (0)، فلا يتحرك، والسرعة تصير $-1$. شبه الضمني: السرعة أولًا $-1$، ثم الموقع يتحرك بـ$-1 \times 0.1 = -0.1$. الأول متأخر خطوة دائمًا عن الواقع، وهذا التأخر يضخ طاقة في كل دورة.

## جرّبها بالكود

```python
import numpy as np

G, DT = 9.8, 0.02

def pendulum_energy_after(method, seconds=100, dt=0.05):
    theta, omega = 1.0, 0.0
    energy = lambda t, w: 0.5 * w ** 2 + G * (1 - np.cos(t))
    start = energy(theta, omega)
    for _ in range(int(seconds / dt)):
        if method == "explicit Euler":
            theta, omega = theta + dt * omega, omega - dt * G * np.sin(theta)      # الموقع بالسرعة القديمة
        else:
            omega = omega - dt * G * np.sin(theta)
            theta = theta + dt * omega                                          # الموقع بالسرعة الجديدة
    return energy(theta, omega) / start

for method in ("explicit Euler", "semi-implicit Euler"):
    print(f"{method:20} energy after 100 s: {pendulum_energy_after(method):.0f} x the start")

def balance(kp, kd, length, delay, seed, steps=500):
    """بندول مقلوب يوازنه متحكم PD؛ المحرك يتأخر delay خطوات"""
    rng = np.random.default_rng(seed)
    theta, omega = rng.uniform(-0.1, 0.1), 0.0
    pending = [0.0] * delay
    for _ in range(steps):
        pending.append(np.clip(-(kp * theta + kd * omega), -12, 12))
        torque = pending.pop(0)
        omega += DT * (G / length * np.sin(theta) + torque / length ** 2)
        theta += DT * omega
        if abs(theta) > 0.8:
            return False
    return True

def success(kp, kd, worlds):
    return np.mean([balance(kp, kd, length, delay, seed) for seed, (length, delay) in enumerate(worlds)])

rng = np.random.default_rng(1)
ideal = [(1.0, 0)] * 5                                                          # المحاكي: طول 1 متر، ومحرك فوري
randomised = [(rng.uniform(0.5, 1.5), int(rng.integers(0, 6))) for _ in range(30)]
reality = [(rng.uniform(0.5, 1.5), int(rng.integers(0, 6))) for _ in range(200)]   # الواقع: ثوابت لم يرها التدريب
gains = [(kp, kd) for kp in np.linspace(10, 60, 6) for kd in np.linspace(0, 6, 7)]
for name, worlds in (("tuned in the ideal sim", ideal), ("tuned with randomisation", randomised)):
    scores = [success(kp, kd, worlds) for kp, kd in gains]
    kp, kd = gains[max(range(len(gains)), key=lambda i: (scores[i], -gains[i][0]))]   # الأفضل، ثم الأهدأ (أقل كسب)
    print(f"{name:25} kp={kp:.0f} kd={kd:.0f}: success in its own sim {success(kp, kd, worlds):.0%}, in reality {success(kp, kd, reality):.0%}")
```

```text
explicit Euler       energy after 100 s: 52 x the start
semi-implicit Euler  energy after 100 s: 1 x the start
tuned in the ideal sim    kp=10 kd=0: success in its own sim 100%, in reality 20%
tuned with randomisation  kp=20 kd=3: success in its own sim 100%, in reality 100%
```

أويلر الصريح ضخ في البندول طاقة هائلة خلال 100 ثانية، فصار يدور بلا توقف، بينما حافظ شبه الضمني على الطاقة تقريبًا. هذا الخطأ لا يظهر في ثانية واحدة، بل يتراكم: محاكٍ بتكامل سيئ يعلم الروبوت فيزياء غير موجودة. وفي فجوة الواقع: المتحكم المضبوط في المحاكي المثالي نجح فيه بنسبة 100%، واختار أهدأ كسب ممكن بلا تخميد، لأن المحرك الفوري لا يحتاج أكثر. لكن في الواقع، بأطوال مختلفة ومحرك متأخر، نجح في نحو خُمس الحالات فقط. والمتحكم المضبوط مع العشوائية اختار تخميدًا يتحمل التأخير، ونجح في كل حالات الواقع المئتين.

## أخطاء شائعة

- **أويلر الصريح لمحاكاة طويلة.** الطاقة تنفجر.
- **خطوة زمنية كبيرة.** الأخطاء تكبر، وقد تنفجر المحاكاة.
- **ضبط السياسة على ثوابت محاكٍ واحدة.** تستغل خصائص غير واقعية.
- **نطاق عشوائية ضيق جدًا.** الواقع يقع خارجه.
- **نطاق عشوائية واسع بلا داعٍ.** سياسة متحفظة جدًا أو تدريب يفشل.

## تمارين

**1.** السرعة 2، والتسارع −4، والخطوة 0.5. ما الموقع الجديد بأويلر شبه الضمني، إن كان الموقع 0؟

<details>
<summary>الحل</summary>

السرعة أولًا: $2 + 0.5 \times (-4) = 0$، ثم الموقع: $0 + 0.5 \times 0 = 0$.

</details>

**2.** لماذا اختار المتحكم المضبوط في المحاكي المثالي تخميدًا صفرًا؟

<details>
<summary>الحل</summary>

لأن المحرك الفوري يوازن البندول دون تخميد، فكل الخيارات نجحت 100%، واخترنا أهدأها؛ لم يكن في المحاكي ما يكشف الحاجة إلى تخميد.

</details>

**3.** اقترح ثابتين آخرين للعشوائية في محاكاة روبوت يمسك الأشياء.

<details>
<summary>الحل</summary>

مثال: احتكاك سطح الجسم، وكتلته؛ وأيضًا الإضاءة وزاوية الكاميرا إن كان يرى بالصور.

</details>

## الخلاصة

- المحاكاة: محاولات رخيصة وآمنة وكثيرة.
- طريقة التكامل مهمة؛ قسنا: أويلر الصريح ضخ طاقة، وشبه الضمني حافظ عليها.
- فجوة الواقع: سياسة مضبوطة على عالم واحد تفشل في غيره.
- قسنا: العشوائية في المجال رفعت النجاح في الواقع من نحو الخمس إلى كل الحالات.

## المراجع

1. Tobin et al. (2017)، [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907)
2. Todorov, Erez & Tassa (2012)، [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109)
3. Hairer, Lubich & Wanner (2003)، [Geometric numerical integration illustrated by the Störmer–Verlet method](https://doi.org/10.1017/S0962492902000144)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/03-simulation.md) · [السابق: البحث وتخطيط المسار](../25-robotics-and-world-models/02-search-and-planning.md) · [التالي: نماذج العالم](../25-robotics-and-world-models/04-world-models.md)
<!-- /nav -->
