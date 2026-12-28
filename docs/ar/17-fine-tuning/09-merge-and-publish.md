<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/09-merge-and-publish.md) · [السابق: النسيان والتعلم المستمر](../17-fine-tuning/08-continual-learning.md) · [التالي: لماذا التقييم أهم من التدريب؟](../18-evaluation/01-why-evaluate.md)
<!-- /nav -->

# دمج النموذج ونشره

## ماذا ستتعلم

- دمج LoRA في النموذج والتأكد أن الدمج لم يغير شيئًا.
- حفظ الأوزان بصيغة safetensors وبصمتها.
- بطاقة النموذج: ما يجب أن يعرفه من يستخدم نموذجك.

## المشكلة

انتهى الضبط. عندك نموذج أساسي وتعديل LoRA وأرقام في دفترك. لو أرسلت الملفين لزميل، فسيحتاج إلى كودك ليجمعهما، وسيحتاج إلى أن يعرف على أي بيانات دُرب النموذج وأين يخطئ. وصيغة `torch.save` العادية تستخدم pickle، فتحميل ملف من مصدر مجهول قد يشغل كودًا عليه. هذا الدرس يحول النتيجة إلى شيء يمكن نشره بأمان.

## مثال من الحياة

دواء جديد لا يكفي أن يكون فعالًا. يحتاج إلى عبوة مختومة تثبت أنه لم يُعبث به، ونشرة تقول ماذا فيه ولمن يصلح ومتى لا يُستخدم. البصمة هي الختم، وبطاقة النموذج هي النشرة.

## الفكرة بالرسم

```mermaid
flowchart TB
    B["أساس + LoRA"] -->|"دمج"| M["نموذج واحد"]
    M --> C{"نفس المخرجات؟"}
    C -->|"نعم"| S["model.safetensors + sha256"]
    S --> R["README: بطاقة النموذج"]
    R --> P["نشر"]
```

## الشرح

**الدمج والتحقق.** `merge_lora` تحسب $W + BA\alpha/r$ لكل طبقة وتضع مكانها طبقة عادية. لا نثق بالدمج دون فحص: نمرر الدخل نفسه في النموذج قبل الدمج وبعده، ونقارن أكبر فرق في الـlogits. الفرق يجب أن يكون في حدود خطأ الأرقام العشرية فقط، ثم نقيس الدقة مرة أخرى.

**safetensors.** صيغة لا تحمل إلا مصفوفات وأسماءها وأشكالها، مع قاموس نصي صغير للبيانات الوصفية. لا يمكن أن تحمل كودًا، فتحميلها آمن، وهي أسرع لأنها تُقرأ مباشرة من القرص. هي الصيغة الافتراضية اليوم في Hugging Face. ملاحظة: نموذجنا يربط مصفوفة الإخراج بمصفوفة الرموز، وsafetensors ترفض حفظ مصفوفتين تتشاركان الذاكرة، فنحفظ واحدة ونعيد الربط بعد التحميل.

**البصمة.** نحسب sha256 للملف وننشرها معه. من يحمّل الملف يحسبها ويقارن، فيعرف أن الملف لم يتغير في الطريق.

**بطاقة النموذج.** ملف README يرافق الأوزان، فيه: ما النموذج وحجمه وإعداداته، والبيانات ورخصتها، وكيف دُرب وضُبط، والنتائج بأرقامها مع طريقة القياس، والقيود المعروفة، والاستخدامات غير المناسبة. لنموذجنا القيود واضحة: يعد الكلمات خطأ في نحو ثلث الحالات، ونص ويكيبيديا رخصته CC BY-SA، ولا يصلح لأي استخدام حقيقي. كتابة القيود ليست تواضعًا، بل هي ما يمنع الآخرين من استخدام النموذج حيث يضر.

**أين ننشر؟** Hugging Face Hub هو المكان المعتاد: مستودع فيه الملف والبطاقة والـtokenizer. النشر قرار مالك النموذج، ويحتاج إلى حسابه ومفتاحه، فلا نفعله في هذا الدرس، بل نجهز المجلد كاملًا ليُرفع كما هو.

## احسبها بيدك

نموذجنا 10,101,760 معاملًا. بـfloat32 حجم الملف نحو $10.1 \times 10^6 \times 4 = 40.4$ مليون بايت. ولو لم نزل المصفوفة المربوطة لحفظنا مصفوفة الرموز مرتين: $8192 \times 320 = 2{,}621{,}440$ رقمًا إضافيًا، أي 10.5 مليون بايت زائدة، ربع الملف.

## جرّبها بالكود

```python
import hashlib, json, tempfile, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from labs.llm.finetune import add_lora, merge_lora
from labs.llm.model import GPT, Config

torch.manual_seed(0)
config = Config(vocab=300, context=32, width=48, layers=2, heads=4)
model = GPT(config)
add_lora(model)
for p in model.parameters():
    if p.requires_grad:
        p.data.normal_(0, 0.05)   # كأنها تدربت
x = torch.randint(0, 300, (2, 16))
before = model(x)
merged = merge_lora(model)
print("difference after merge below 1e-5:", (merged(x) - before).abs().max().item() < 1e-5)

folder = Path(tempfile.mkdtemp())
weights = {k: v for k, v in merged.state_dict().items() if k != "head.weight"}
save_file(weights, folder / "model.safetensors", metadata={"config": json.dumps(config.__dict__)})
digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
print("files:", sorted(p.name for p in folder.iterdir()), "sha256 length:", len(digest))

restored = GPT(config)
missing = restored.load_state_dict(load_file(folder / "model.safetensors"), strict=False)
print("missing keys:", missing.missing_keys, "tied again:", restored.head.weight is restored.tokens.weight)
print("same outputs after reload:", torch.allclose(restored(x), merged(x)))
```

```text
difference after merge below 1e-5: True
files: ['model.safetensors'] sha256 length: 64
missing keys: ['head.weight'] tied again: True
same outputs after reload: True
```

الدمج غيّر المخرجات بمقدار خطأ الأرقام العشرية فقط. والمفتاح الوحيد الناقص بعد التحميل هو مصفوفة الإخراج، وهي مربوطة بمصفوفة الرموز فلا تحتاج إلى حفظ. والآن النموذج الحقيقي: نضبطه بـLoRA وندمجه ونحفظه ونكتب بطاقته، ثم نحمّله من الملف ونقيس دقته.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import hashlib, json, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from labs.llm.finetune import accuracy, add_lora, merge_lora, task_data, tune
from labs.llm.model import GPT, Config
from labs.llm.report import load, tokenizer_of

data, out = Path("datasets/tokens"), Path("runs/publish")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
model, _ = load("runs/10m/best.pt", "cuda")
torch.manual_seed(0)
tune(model, add_lora(model), train, tok, lr=1e-3, device="cuda")
x = torch.tensor([tok.encode("### Q\nWhich language is this text? hello\n### A\n")], device="cuda")
with torch.no_grad():
    before = model(x)
    merged = merge_lora(model).eval()
    print(f"largest difference after merge: {(merged(x) - before).abs().max().item():.1e}")
score = accuracy(merged, tok, test, "cuda")

out.mkdir(parents=True, exist_ok=True)
weights = {k: v.float().cpu().contiguous() for k, v in merged.state_dict().items() if k != "head.weight"}
save_file(weights, out / "model.safetensors", metadata={"config": json.dumps(merged.config.__dict__)})
tok.save(out / "tokenizer.json")
digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
(out / "README.md").write_text(f"""# Bilingual 10M instruction model (teaching model)
- 10,101,760 parameters, GPT decoder, context 256, BPE vocabulary of 8192 trained on Arabic and Simple English Wikipedia (CC BY-SA 4.0).
- Pre-trained for 14,000 steps, then LoRA-tuned (rank 8) on two generated tasks: text language and word count.
- Test accuracy on 300 held-out examples: {score:.3f}. Counting is the weak task.
- Not fit for any real use. Answers short questions in the fixed `### Q / ### A` format only.
- model.safetensors sha256: {digest}
""", encoding="utf-8")

restored = GPT(Config(**json.loads(json.dumps(merged.config.__dict__))))
restored.load_state_dict(load_file(out / "model.safetensors"), strict=False)
restored.cuda().eval()
print(f"files: {sorted(p.name for p in out.iterdir())}")
print(f"size: {(out / 'model.safetensors').stat().st_size / 1e6:.1f} MB")
print(f"accuracy merged={score:.3f} reloaded={accuracy(restored, tok, test, 'cuda'):.3f}")
```

```text
largest difference after merge: 1.2e-05
files: ['README.md', 'model.safetensors', 'tokenizer.json']
size: 40.4 MB
accuracy merged=0.837 reloaded=0.837
```

الدقة بعد التحميل من الملف هي نفسها قبل الحفظ، والحجم مطابق للحساب اليدوي تقريبًا. المجلد جاهز للرفع، والقرار والحساب لمالك النموذج.

## أخطاء شائعة

- **نشر دون فحص الدمج.** خطأ صغير في المقياس $\alpha/r$ يفسد النموذج بصمت.
- **تحميل ملفات pickle من مصادر مجهولة.** استخدم safetensors.
- **نسيان الـtokenizer.** الأوزان بلا الـtokenizer نفسه لا تفيد شيئًا.
- **بطاقة بلا قيود ورخص.** من يستخدم النموذج لا يعرف حدوده ولا شروط بياناته.
- **نشر أرقام لم تُقس على النسخة المنشورة نفسها.** قِس بعد التحميل من الملف.

## تمارين

**1.** نموذج بسبعة مليارات معامل بـbfloat16. كم حجم ملفه تقريبًا؟

<details>
<summary>الحل</summary>

$7 \times 10^9 \times 2 = 14$ جيجابايت، وتُقسم عادة إلى عدة ملفات safetensors مع فهرس.

</details>

**2.** لماذا نقيس الدقة بعد التحميل لا قبل الحفظ فقط؟

<details>
<summary>الحل</summary>

لأن أخطاء الحفظ (مفتاح ناقص، ربط ضائع، نوع أرقام مختلف) لا تظهر إلا في النسخة المحمّلة، وهي التي سيستخدمها الناس.

</details>

**3.** اكتب ثلاثة قيود يجب أن تذكرها بطاقة نموذجنا.

<details>
<summary>الحل</summary>

يخطئ في العد في نحو ثلث الحالات؛ لا يفهم إلا القالب `### Q / ### A`؛ دُرب على ويكيبيديا فقط فلا يعرف أحداثًا بعد نوفمبر 2023، ورخصة بياناته CC BY-SA.

</details>

## الخلاصة

- ادمج LoRA وتحقق أن المخرجات لم تتغير إلا بخطأ الأرقام العشرية.
- احفظ بـsafetensors لأنها لا تحمل كودًا، وانشر بصمة sha256.
- بطاقة النموذج تذكر البيانات والرخص والنتائج والقيود.
- قِس النسخة المحمّلة من الملف، والنشر قرار المالك.

## المراجع

1. Hugging Face، [safetensors](https://huggingface.co/docs/safetensors/index)
2. Mitchell et al. (2018)، [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
3. Hugging Face، [Model Cards](https://huggingface.co/docs/hub/model-cards)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/09-merge-and-publish.md) · [السابق: النسيان والتعلم المستمر](../17-fine-tuning/08-continual-learning.md) · [التالي: لماذا التقييم أهم من التدريب؟](../18-evaluation/01-why-evaluate.md)
<!-- /nav -->
