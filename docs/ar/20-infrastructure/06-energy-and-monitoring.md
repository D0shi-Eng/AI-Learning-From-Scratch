<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/06-energy-and-monitoring.md) · [السابق: التدريب الموزع](../20-infrastructure/05-distributed-training.md) · [التالي: كيف تكتب Prompt جيدًا؟](../21-prompting-and-rag/01-prompt-basics.md)
<!-- /nav -->

# الطاقة والمراقبة

## ماذا ستتعلم

- قياس استهلاك الطاقة أثناء التدريب، وتحويله إلى جول لكل رمز.
- مراقبة الحرارة والقدرة والاستخدام بـnvidia-smi.
- تقدير البصمة الكربونية بصدق.

## المشكلة

التدريب يستهلك كهرباء، والنماذج الكبيرة تستهلك ما يكفي مدنًا صغيرة. وعلى جهازك، تدريب طويل يرفع الحرارة، وقد تبطئ البطاقة نفسها لتحمي نفسها دون أن تعلم. لا تستطيع إدارة ما لا تقيسه: كم واط يسحب التدريب فعلًا؟ وهل البطاقة تعمل بكامل طاقتها أم تنتظر البيانات؟

## مثال من الحياة

عداد الكهرباء في البيت لا يخبرك أي جهاز يستهلك أكثر. لو قرأته قبل تشغيل الغسالة وبعدها، عرفت ما تكلفه دورة واحدة. نقرأ قدرة البطاقة مرات كثيرة أثناء التدريب، ونجمعها عبر الزمن، فنعرف الطاقة التي كلفها.

## الفكرة بالرسم

```mermaid
flowchart TB
    S["nvidia-smi كل 0.1 ثانية"] --> W["القدرة بالواط"]
    W --> J["التكامل عبر الزمن: جول"]
    J --> T["÷ عدد الرموز"]
    J --> K["÷ 3.6 مليون: كيلوواط ساعة"]
    K --> C["× كثافة الكربون للشبكة"]
```

## الشرح

**القدرة والطاقة.** القدرة بالواط: المعدل اللحظي. والطاقة بالجول: القدرة مضروبة في الزمن. نقرأ القدرة من `nvidia-smi` عدة مرات في الثانية، ونحسب المساحة تحت المنحنى بقاعدة شبه المنحرف. هذا يقيس البطاقة وحدها: المعالج والذاكرة والمراوح ومزود الطاقة تضيف عادة 30–60% فوقها.

**ما نراقبه.** الاستخدام (utilization): نسبة الوقت الذي تعمل فيه نواة على البطاقة؛ إن كان منخفضًا فالبطاقة تنتظر البيانات أو Python. الحرارة مع هامشها من حد الإبطاء (`temperature.gpu.tlimit`)، وأعلام الإبطاء الحراري. والقدرة مقارنة بحدها. البطاقة الحارة تخفض ترددها فيبطؤ التدريب دون أي رسالة خطأ.

**الكربون.** الكيلوواط ساعة يتحول إلى كربون بضربه في كثافة الشبكة الكهربائية، وهي تختلف كثيرًا: من أقل من 50 غرامًا لكل كيلوواط ساعة في شبكات تعتمد على الماء والرياح والطاقة النووية، إلى أكثر من 700 في شبكات تعتمد على الفحم. أي رقم كربون بلا ذكر الشبكة لا معنى له. وتشغيل النموذج لملايين المستخدمين قد يستهلك على مدى عمره أكثر من تدريبه.

## احسبها بيدك

قسنا أثناء 400 خطوة تدريب لنموذجنا متوسط 116.5 واط لمدة 11.2 ثانية: $116.5 \times 11.2 \approx 1305$ جولًا، والتكامل الدقيق أعطى 1290. الرموز $400 \times 32 \times 256 = 3.28$ مليون، فالطاقة 0.39 جول لكل ألف رمز. التدريب الكامل 114.7 مليون رمز: $114.7 \times 10^6 \times 0.39 / 1000 \approx 45{,}000$ جول، أي $45000 / 3.6 \times 10^6 = 0.0125$ كيلوواط ساعة للبطاقة وحدها، طاقة مصباح 10 واط لساعة وربع.

## جرّبها بالكود

```python
import numpy as np

def energy_joules(times, watts):
    return float(np.trapezoid(watts, times))      # المساحة تحت منحنى القدرة

# عينات قدرة مصنوعة: خمول 15 واط ثم تدريب نحو 115 واط لمدة 10 ثوانٍ
times = np.arange(0, 12, 0.1)
watts = np.where((times > 1) & (times < 11), 115.0, 15.0)
total = energy_joules(times, watts)
training = energy_joules(times, watts - 15.0)
print(f"total {total:.0f} J, above idle {training:.0f} J")

def carbon_grams(joules, grams_per_kwh, overhead=1.4):
    return joules / 3.6e6 * overhead * grams_per_kwh

full_run = 0.394 / 1000 * 114.7e6                 # جول لكل رمز من قياسنا × رموز التدريب
for grid, intensity in (("low-carbon grid", 40), ("average grid", 450), ("coal-heavy grid", 800)):
    print(f"full 10M training, {grid}: {carbon_grams(full_run, intensity):.1f} g CO2 (card + 40% for the rest of the machine)")
```

```text
total 1168 J, above idle 990 J
full 10M training, low-carbon grid: 0.7 g CO2 (card + 40% for the rest of the machine)
full 10M training, average grid: 7.9 g CO2 (card + 40% for the rest of the machine)
full 10M training, coal-heavy grid: 14.1 g CO2 (card + 40% for the rest of the machine)
```

الطاقة فوق الخمول هي ما يكلفه التدريب نفسه، والباقي يُدفع ولو كان الجهاز خاملًا. وتدريب نموذجنا كاملًا كلف غرامات من الكربون، والرقم يتغير عشرين مرة بين الشبكات. والآن القياس الفعلي على البطاقة:

> تحتاج هذه الكتلة إلى ملفات على جهازك. أنشئها أولًا بأوامر درس [درّب نموذج 1M](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card; measured with the card otherwise idle -->
```python
import subprocess, threading, time
import numpy as np, torch
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)
def batch(n):
    return torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, n)]).astype(np.int64)).cuda()
def read(fields):
    return subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout

samples, stop = [], threading.Event()
def poll():
    while not stop.is_set():
        power, util, temp = (float(v) for v in read("power.draw,utilization.gpu,temperature.gpu").split(","))
        samples.append((time.perf_counter(), power, util, temp))
        time.sleep(0.1)

idle = [float(read("power.draw")) for _ in range(5)]      # قُرئ مباشرة بعد عمل سابق
torch.manual_seed(0)
model = GPT(SIZES["10m"]).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
thread = threading.Thread(target=poll)
thread.start()
start = time.perf_counter()
for step in range(400):
    chunk = batch(32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(chunk[:, :-1], chunk[:, 1:])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
torch.cuda.synchronize()
seconds = time.perf_counter() - start
stop.set()
thread.join()
watts = [s[1] for s in samples]
joules = np.trapezoid(watts, [s[0] for s in samples])
tokens = 400 * 32 * 256
print(f"idle reading {np.mean(idle):.0f} W, training {seconds:.1f} s, mean {np.mean(watts):.1f} W, max {max(watts):.0f} W")
print(f"utilisation {np.mean([s[2] for s in samples]):.0f}%, max temperature {max(s[3] for s in samples):.0f} C, {len(samples)} samples")
print(f"energy {joules:.0f} J for {tokens:,} tokens = {joules / tokens * 1000:.3f} J per 1000 tokens")
```

```text
idle reading 101 W, training 11.2 s, mean 116.5 W, max 120 W
utilisation 95%, max temperature 49 C, 79 samples
energy 1290 J for 3,276,800 tokens = 0.394 J per 1000 tokens
```

البطاقة تعمل بنسبة استخدام 95%، أي أنها لا تنتظر البيانات، والحرارة 49 درجة، والقدرة بعيدة عن حدها 180 واط، لأن نموذجنا صغير لا يشغل كل وحدات البطاقة. لاحظ قراءة الخمول: 101 واط، قريبة من التدريب، لأنها قُرئت مباشرة بعد عمل سابق والبطاقة ما زالت في حالة أداء عالية؛ خمول هذه البطاقة الفعلي نحو 5 واط. هذا هو الخطأ الثاني في القائمة أدناه، فلا تطرح قراءة كهذه من الطاقة. وحين أعدنا القياس والبطاقة تشارك نموذجًا آخر يعمل، خرجت الأرقام بلا معنى: قس والبطاقة لعملك وحده. الطاقة لكل رمز رقم يصلح للمقارنة: كرر القياس بعد أي تحسين، فإن نزل فقد وفّرت طاقة فعلًا.

## أخطاء شائعة

- **قراءة القدرة مرة واحدة.** القدرة تتذبذب؛ خذ عينات كثيرة وكامل عبر الزمن.
- **قياس الخمول مباشرة بعد حمل.** البطاقة تبقى في حالة أداء عالية ثوانٍ بعد العمل.
- **نسيان بقية الجهاز.** البطاقة ليست كل الاستهلاك.
- **رقم كربون دون ذكر الشبكة.**
- **تجاهل الحرارة في التدريب الطويل.** الإبطاء الحراري صامت.

## تمارين

**1.** بطاقة تسحب 300 واط لمدة 24 ساعة. كم كيلوواط ساعة؟

<details>
<summary>الحل</summary>

$0.3 \times 24 = 7.2$ كيلوواط ساعة.

</details>

**2.** الاستخدام 40% أثناء التدريب. ماذا يعني؟

<details>
<summary>الحل</summary>

البطاقة خاملة 60% من الوقت، تنتظر غالبًا تحميل البيانات أو تعليمات Python. حسّن تحميل البيانات أو كبّر الدفعة.

</details>

**3.** لماذا تقيس الطاقة فوق الخمول؟

<details>
<summary>الحل</summary>

لأن الخمول يُستهلك ولو لم تدرب، والفرق هو ما يكلفه التدريب نفسه، وهو الرقم الذي يتغير مع تحسيناتك.

</details>

## الخلاصة

- الطاقة = تكامل القدرة عبر الزمن؛ اقسمها على الرموز للمقارنة.
- راقب الاستخدام والحرارة وأعلام الإبطاء والقدرة.
- الكربون = الطاقة × كثافة الشبكة، والشبكة تغير الرقم عشرين مرة.
- نموذجنا: نحو 0.39 جول لكل ألف رمز على البطاقة.

## المراجع

1. Strubell et al. (2019)، [Energy and Policy Considerations for Deep Learning in NLP](https://arxiv.org/abs/1906.02243)
2. Patterson et al. (2021)، [Carbon Emissions and Large Neural Network Training](https://arxiv.org/abs/2104.10350)
3. Luccioni et al. (2022)، [Estimating the Carbon Footprint of BLOOM, a 176B Parameter Language Model](https://arxiv.org/abs/2211.02001)
4. NVIDIA، [nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/20-infrastructure/06-energy-and-monitoring.md) · [السابق: التدريب الموزع](../20-infrastructure/05-distributed-training.md) · [التالي: كيف تكتب Prompt جيدًا؟](../21-prompting-and-rag/01-prompt-basics.md)
<!-- /nav -->
