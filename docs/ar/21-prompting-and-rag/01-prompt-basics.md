<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/01-prompt-basics.md) · [السابق: الطاقة والمراقبة](../20-infrastructure/06-energy-and-monitoring.md) · [التالي: System Prompt](../21-prompting-and-rag/02-system-prompts.md)
<!-- /nav -->

# كيف تكتب Prompt جيدًا؟

## ماذا ستتعلم

- لماذا يغير نص الطلب (Prompt) جودة الجواب، رغم أن النموذج نفسه لم يتغير.
- أجزاء الطلب الجيد: الدور، والمهمة، والسياق، والقيود، وشكل الجواب، والأمثلة.
- ثمن الأمثلة بالرموز، ومتى يستحق.

## المشكلة

النموذج اللغوي يكمل النص الذي أمامه بأكثر تكملة محتملة. إذا كتبت «لخص هذا»، فكل تلخيص ممكن: سطر أو صفحة، لمدير أو لطفل، بالعربية أو بالإنجليزية. النموذج لا يقرأ أفكارك؛ يقرأ نصك فقط. وكل معلومة لم تكتبها، سيخمنها. والتخمين قد يصيب، لكنه لا يتكرر بثبات. كتابة الطلب الجيد هي فن تقليل التخمين.

## مثال من الحياة

تخيل أنك ترسل موظفًا جديدًا ذكيًا جدًا لكنه لا يعرف شيئًا عن شركتك. إذا قلت له «جهز تقريرًا»، سيعود بشيء، لكنه غالبًا ليس ما أردت. أما إذا قلت «جهز تقريرًا من صفحة واحدة لمدير المبيعات، عن مبيعات الربع الأخير، بثلاث نقاط وجدول، واترك التوصيات للنهاية»، فسيعود بما تريد من المرة الأولى. النموذج اللغوي هو هذا الموظف: ذكي، ولا يعرف إلا ما تقوله له.

## الفكرة بالرسم

```mermaid
flowchart LR
    R["الدور: من يتكلم؟"] --> P["الطلب الكامل"]
    T["المهمة: فعل واضح"] --> P
    C["السياق: ما يحتاج أن يعرفه"] --> P
    F["شكل الجواب والقيود"] --> P
    E["أمثلة عند الحاجة"] --> P
    P --> M["النموذج"]
```

## الشرح

**المهمة بفعل واضح.** ابدأ بفعل يحدد العمل: لخص، صنف، استخرج، ترجم، قارن. ثم حدد الموضوع والجمهور. «لخص البريد التالي لمدير الدعم» أوضح بكثير من «ماذا تقول في هذا؟». والجمهور مهم: تلخيص لطبيب يختلف عن تلخيص لمريض.

**السياق.** النموذج لا يعرف ملفاتك ولا شركتك ولا ما حدث أمس. ضع في الطلب ما يحتاجه فقط: النص المطلوب تلخيصه، والمصطلحات الخاصة، والقرارات السابقة. وافصل السياق عن التعليمات بعلامات واضحة، مثل عنوان «السياق:» أو وسوم، كي لا يخلط النموذج بين نص يعالجه ونص يطيعه.

**شكل الجواب والقيود.** قل كيف تريد الجواب: ثلاث نقاط، جدول، أقل من مئة كلمة، بالعربية. وقل ما يجب تجنبه: «لا تخترع أرقامًا؛ إن لم تجد المعلومة فقل لا أعرف». القيود الصريحة أقوى من التمنيات الضمنية. والطلب الإيجابي أوضح من النفي: «اكتب بجمل قصيرة» أفضل من «لا تكتب جملًا طويلة».

**الأمثلة (Few-shot).** حين يصعب وصف الشكل المطلوب بالكلمات، أعط مثالًا أو ثلاثة: مدخل ومخرجه. النموذج يقلد النمط بدقة مدهشة. لكن الأمثلة تكلف: تُرسل مع كل طلب، فتزيد عدد الرموز والسعر والزمن. والنموذج قد يقلد تفاصيل غير مقصودة في الأمثلة، كطولها أو موضوعها. فاختر أمثلة متنوعة، وأضفها فقط حين يفشل الوصف وحده.

**التكرار والقياس.** لا يوجد طلب مثالي من المحاولة الأولى. اكتب، وجرب على عدة مدخلات حقيقية، ولاحظ أين يخطئ النموذج، وعدل. والأهم: قيم على مجموعة ثابتة من الأمثلة (الوحدة 18)، لا على مثال واحد أعجبك. تغيير صغير قد يحسن حالة ويفسد ثلاثًا.

## احسبها بيدك

طلب أساسي من 40 رمزًا، وكل مثال يضيف 30 رمزًا. بثلاثة أمثلة: $40 + 3 \times 30 = 130$ رمزًا، أي أكثر من ثلاثة أضعاف. إذا أرسلت الطلب 10,000 مرة يوميًا، فالأمثلة وحدها تضيف $90 \times 10000 = 900{,}000$ رمز يوميًا. لهذا نجرب أولًا بلا أمثلة، ونضيفها فقط إذا حسنت النتيجة فعلًا.

## جرّبها بالكود

```python
import re

def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text))              # تقريب: كلمة أو علامة لكل رمز

def build_prompt(task, role=None, context=None, output=None, examples=()):
    parts = [f"You are {role}."] if role else []
    if context:
        parts.append(f"Context:\n<<<\n{context}\n>>>")           # علامات تفصل النص المعالج عن التعليمات
    parts.append(f"Task: {task}")
    for given, wanted in examples:
        parts.append(f"Example input: {given}\nExample output: {wanted}")
    if output:
        parts.append(f"Answer format: {output}")
    return "\n".join(parts)

CHECKS = {
    "clear verb": r"\b(summari[sz]e|classify|extract|translate|compare|list)\b",
    "audience": r"\bfor (a|an|the) \w+",
    "context given": r"Context:",
    "answer format": r"Answer format:",
    "fallback when unsure": r"(don't|do not) know",
}

def review(prompt):
    return [name for name, pattern in CHECKS.items() if not re.search(pattern, prompt, re.I)]

email = "Hi, my order #4411 arrived broken. I want a refund, not a replacement. Please reply soon."
vague = "What do you make of this? " + email
clear = build_prompt(
    "Summarize the customer email for the support manager. If the request is unclear, say you do not know.",
    role="an assistant for a customer support team",
    context=email,
    output="three bullets: problem, what the customer wants, urgency",
)
print(clear)
print("missing in the vague prompt:", review(vague))
print("missing in the clear prompt:", review(clear))

shots = [("The app crashes on login.", "- problem: crash at login\n- wants: a fix\n- urgency: high"),
         ("Can I change my delivery address?", "- problem: none\n- wants: address change\n- urgency: low"),
         ("Charged twice this month!", "- problem: double charge\n- wants: refund\n- urgency: high")]
for n in (0, 1, 3):
    print(f"{n} examples: {count_tokens(build_prompt('Summarize the customer email.', context=email, examples=shots[:n]))} tokens")
```

```text
You are an assistant for a customer support team.
Context:
<<<
Hi, my order #4411 arrived broken. I want a refund, not a replacement. Please reply soon.
>>>
Task: Summarize the customer email for the support manager. If the request is unclear, say you do not know.
Answer format: three bullets: problem, what the customer wants, urgency
missing in the vague prompt: ['clear verb', 'audience', 'context given', 'answer format', 'fallback when unsure']
missing in the clear prompt: []
0 examples: 37 tokens
1 examples: 64 tokens
3 examples: 114 tokens
```

الطلب الغامض ينقصه كل شيء في قائمتنا، والطلب الواضح لا ينقصه شيء. ولاحظ عدد الرموز: كل مثال يضيف عشرات الرموز إلى كل طلب. قائمة الفحص هذه بسيطة، لكنها تلتقط أكثر الأخطاء شيوعًا قبل أن تجرب الطلب على النموذج أصلًا.

## أخطاء شائعة

- **طلب بلا جمهور ولا شكل.** النموذج يخمن، والتخمين يتغير بين المرات.
- **خلط السياق بالتعليمات.** النموذج قد يطيع جملة داخل النص المعالج.
- **أمثلة متشابهة جدًا.** النموذج يقلد طولها وموضوعها، لا القاعدة فقط.
- **الحكم على الطلب بمثال واحد.** قيم على مجموعة ثابتة.
- **طلب طويل بلا داعٍ.** تفاصيل كثيرة غير مهمة تشتت الانتباه وتكلف رموزًا.

## تمارين

**1.** أعد كتابة «اكتب عن الطقس» كطلب واضح.

<details>
<summary>الحل</summary>

مثلًا: «اكتب فقرة من 60 كلمة لطلاب المرحلة الابتدائية تشرح لماذا تمطر السماء، بجمل قصيرة ومثال من الحياة اليومية».

</details>

**2.** طلب أساسي 50 رمزًا، وكل مثال 25 رمزًا. كم رمزًا بخمسة أمثلة؟

<details>
<summary>الحل</summary>

$50 + 5 \times 25 = 175$ رمزًا.

</details>

**3.** لماذا نضع علامات حول النص المطلوب تلخيصه؟

<details>
<summary>الحل</summary>

كي يعرف النموذج أين ينتهي النص المعالج وتبدأ التعليمات، فلا يطيع جملة داخل النص.

</details>

## الخلاصة

- النموذج لا يعرف إلا ما تكتبه؛ كل نقص يصير تخمينًا.
- الطلب الجيد: دور، ومهمة بفعل واضح، وسياق مفصول، وشكل جواب، وقيود.
- الأمثلة قوية لكنها تكلف رموزًا مع كل طلب.
- جرب وقس على مجموعة ثابتة، لا على مثال واحد.

## المراجع

1. Brown et al. (2020)، [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
2. Anthropic، [Prompt engineering overview](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
3. OpenAI، [Prompt engineering guide](https://platform.openai.com/docs/guides/prompt-engineering)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/01-prompt-basics.md) · [السابق: الطاقة والمراقبة](../20-infrastructure/06-energy-and-monitoring.md) · [التالي: System Prompt](../21-prompting-and-rag/02-system-prompts.md)
<!-- /nav -->
