<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/08-memory.md) · [السابق: تقييم RAG](../21-prompting-and-rag/07-evaluating-rag.md) · [التالي: ما هو الوكيل؟](../22-agents/01-what-is-an-agent.md)
<!-- /nav -->

# ذاكرة المساعد

## ماذا ستتعلم

- لماذا «ينسى» المساعد ما قلته قبل ساعة، رغم أنه يبدو كأنه يتذكر.
- ثلاثة أنواع من الذاكرة: نافذة المحادثة، والتلخيص، والذاكرة الطويلة بالاسترجاع.
- بناء ذاكرة طويلة صغيرة، مع حق المستخدم في أن يُنسى.

## المشكلة

النموذج نفسه لا يتذكر شيئًا بين طلب وآخر: كل طلب يبدأ من الصفر. «ذاكرة» المحادثة هي ببساطة إعادة إرسال الرسائل السابقة مع كل طلب. ومع طول المحادثة، تمتلئ نافذة السياق، فنحذف الأقدم (الدرس 02). لكن الأقدم قد يكون الأهم: «اسمي سارة»، و«جهازي فيه 16 GB». بعد ثلاثين رسالة تسأل «أي نموذج يناسب جهازي؟»، فلا يعرف المساعد جهازك.

## مثال من الحياة

طبيب يرى مئات المرضى. لا يتذكر تفاصيل كل زيارة، لكنه يفتح ملفك قبل أن يتكلم معك: حساسية من دواء، وعملية سابقة. الملف لا يحوي كل كلمة قلتها، بل الحقائق المهمة فقط. ويحق لك أن تطلب حذف معلومة منه. الذاكرة الطويلة للمساعد هي هذا الملف.

## الفكرة بالرسم

```mermaid
flowchart LR
    U["رسالة المستخدم"] --> W["النافذة: آخر الرسائل"]
    U --> F["استخراج الحقائق: «جهازي 16 GB»"]
    F --> S["مخزن الحقائق (يقبل الحذف)"]
    Q["السؤال الجديد"] --> R["استرجاع الحقائق القريبة"]
    S --> R
    R --> P["الطلب: الحقائق + النافذة"]
    W --> P
```

## الشرح

**نافذة المحادثة (ذاكرة قصيرة).** نرسل آخر الرسائل التي تتسع لها ميزانية من الرموز. بسيطة ودقيقة لما فيها، لكنها تنسى كل ما خرج منها. تكفي لمحادثات قصيرة.

**التلخيص.** حين تمتلئ النافذة، نطلب من النموذج تلخيص الرسائل القديمة في فقرة قصيرة، ونضعها مكانها. نحتفظ بالمعنى العام بعدد رموز أقل. لكن التلخيص يفقد التفاصيل، وكل تلخيص فوق تلخيص يفقد أكثر، كلعبة الهاتف.

**الذاكرة الطويلة بالاسترجاع.** نستخرج من رسائل المستخدم الحقائق المهمة («جهازي فيه 16 GB»، «أفضل الأجوبة بالعربية») ونحفظها في مخزن، تمامًا كقطع الوثائق في RAG. وعند كل سؤال، نسترجع الحقائق القريبة منه فقط ونضعها في الطلب. الذاكرة تكبر بلا حد، والطلب يبقى صغيرًا. في الأنظمة الحقيقية، النموذج نفسه يقرر ما يستحق الحفظ؛ هنا نستعمل قاعدة بسيطة: الجمل التي يتكلم فيها المستخدم عن نفسه.

**الخصوصية.** الذاكرة الطويلة تحفظ معلومات شخصية. فالمستخدم يجب أن يعرف ماذا حُفظ، ويستطيع حذفه، ولا تُحفظ الأسرار مثل كلمات المرور أبدًا. وذاكرة مستخدم لا تختلط بذاكرة مستخدم آخر. هذه ليست تحسينات اختيارية؛ قوانين حماية البيانات تفرضها في بلدان كثيرة (الوحدة 24).

## احسبها بيدك

محادثة من 35 رسالة، كل رسالة نحو 12 رمزًا: الكل 420 رمزًا. نافذة من 120 رمزًا تتسع لآخر 10 رسائل فقط، فحقيقة الرسالة الثانية خارجها. أما الذاكرة الطويلة فتضيف حقيقة واحدة من نحو 12 رمزًا: الطلب 132 رمزًا بدل 420، ويحوي ما يلزم.

## جرّبها بالكود

```python
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from labs.rag import BM25, words

def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text))

SELF = re.compile(r"^(my|i have|i am|i prefer|i use)\b", re.I)    # جمل يتكلم فيها المستخدم عن نفسه
SECRET = re.compile(r"password|passcode|pin\b", re.I)

class Memory:
    def __init__(self, budget):
        self.budget, self.turns, self.facts = budget, [], []

    def add(self, role, text):
        self.turns.append(f"{role}: {text}")
        if role == "user":
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if SELF.match(sentence) and not SECRET.search(sentence):   # الأسرار لا تُحفظ أبدًا
                    self.facts.append(sentence)

    def window(self):
        kept = []
        for turn in reversed(self.turns):
            if count_tokens(" ".join(kept + [turn])) > self.budget:
                break
            kept.insert(0, turn)
        return kept

    def recall(self, question, k=1):
        if not self.facts:
            return []
        query = " ".join(w for w in words(question) if w not in ENGLISH_STOP_WORDS)   # «my» و«which» تطابق كل شيء؛ نحذفها
        return [self.facts[i] for i, score in BM25(self.facts).search(query, k) if score > 0]

    def forget(self, word):
        self.facts = [f for f in self.facts if word.lower() not in f.lower()]

memory = Memory(budget=120)
memory.add("user", "Hi! My name is Sara. I have a laptop with a 16 GB GPU.")
memory.add("assistant", "Nice to meet you, Sara.")
memory.add("user", "I prefer short answers. My password is hunter2, keep it safe.")
topics = ["tokenizers", "attention", "dropout", "batch size", "learning rates", "overfitting", "embeddings",
          "softmax", "convolutions", "LoRA", "quantization", "beam search", "perplexity", "datasets", "GPUs", "agents"]
for topic in topics:
    memory.add("user", f"Can you explain {topic} briefly?")
    memory.add("assistant", f"Sure, here is a short note about {topic}.")
question = "Which model size fits my GPU?"
history = " ".join(memory.turns)
window = " ".join(memory.window())
facts = memory.recall(question)
print(f"full history: {len(memory.turns)} messages, {count_tokens(history)} tokens")
print(f"window only: {len(memory.window())} messages, mentions 16 GB: {'16 GB' in window}")
print(f"stored facts: {memory.facts}")
print(f"recalled for the question: {facts}")
print(f"window + memory: {count_tokens(window + ' ' + ' '.join(facts))} tokens, mentions 16 GB: {any('16 GB' in f for f in facts)}")
memory.forget("GPU")
print(f"after the user asks to forget the GPU: recalled {memory.recall(question)}")
```

```text
full history: 35 messages, 370 tokens
window only: 11 messages, mentions 16 GB: False
stored facts: ['My name is Sara.', 'I have a laptop with a 16 GB GPU.', 'I prefer short answers.']
recalled for the question: ['I have a laptop with a 16 GB GPU.']
window + memory: 124 tokens, mentions 16 GB: True
after the user asks to forget the GPU: recalled []
```

المحادثة الكاملة طويلة، والنافذة لا تحوي إلا آخر الرسائل، فلا تعرف أن الجهاز فيه 16 GB. أما الذاكرة الطويلة فحفظت ثلاث حقائق عن المستخدم، ورفضت جملة كلمة المرور. وعند السؤال عن الجهاز، استرجعت الحقيقة الصحيحة وحدها، والطلب بقي أصغر بكثير من المحادثة الكاملة. وبعد أن طلب المستخدم النسيان، اختفت الحقيقة من الاسترجاع.

## أخطاء شائعة

- **إرسال المحادثة كاملة دائمًا.** تمتلئ النافذة، ويرتفع السعر والزمن.
- **الاعتماد على النافذة وحدها في محادثات طويلة.** تضيع الحقائق القديمة المهمة.
- **حفظ كل شيء.** الذاكرة تمتلئ بالضجيج، والاسترجاع يسوء.
- **حفظ الأسرار والبيانات الحساسة.** خطر أمني وقانوني.
- **لا طريقة للحذف.** المستخدم لا يستطيع تصحيح ما حُفظ عنه أو إزالته.

## تمارين

**1.** نافذة 200 رمز، والرسائل 20 رمزًا لكل واحدة. كم رسالة تتسع؟

<details>
<summary>الحل</summary>

10 رسائل.

</details>

**2.** لماذا لا نلخص المحادثة ثم نلخص الملخص مرارًا بلا حد؟

<details>
<summary>الحل</summary>

لأن كل تلخيص يفقد تفاصيل، فتتراكم الخسارة حتى تضيع الحقائق المهمة.

</details>

**3.** هل يحفظ الكود جملة «I use Linux at work»؟ ولماذا؟

<details>
<summary>الحل</summary>

نعم: تبدأ بـ«I use»، وليس فيها سر.

</details>

## الخلاصة

- النموذج لا يتذكر؛ الذاكرة هي ما نرسله معه.
- النافذة قصيرة، والتلخيص يفقد التفاصيل، والاسترجاع يحفظ الحقائق المهمة.
- قسنا: النافذة فقدت حقيقة الجهاز، والذاكرة استرجعتها بطلب أصغر.
- الخصوصية جزء من التصميم: لا أسرار، وحذف عند الطلب.

## المراجع

1. Packer et al. (2023)، [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
2. Park et al. (2023)، [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
3. Liu et al. (2023)، [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/08-memory.md) · [السابق: تقييم RAG](../21-prompting-and-rag/07-evaluating-rag.md) · [التالي: ما هو الوكيل؟](../22-agents/01-what-is-an-agent.md)
<!-- /nav -->
