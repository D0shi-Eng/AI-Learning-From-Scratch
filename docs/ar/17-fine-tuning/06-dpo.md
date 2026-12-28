<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/06-dpo.md) · [السابق: QLoRA](../17-fine-tuning/05-qlora.md) · [التالي: التقطير](../17-fine-tuning/07-distillation.md)
<!-- /nav -->

# DPO: الضبط بالتفضيلات

## ماذا ستتعلم

- كيف يتعلم النموذج من أزواج تفضيل: جواب مفضل وجواب مرفوض.
- دالة خسارة DPO، ولماذا تحتاج إلى نموذج مرجعي.
- فشل حقيقي قسناه: انزياح الاحتمال، وكيف يخففه مصطلح SFT.

## المشكلة

الضبط بالتعليمات يحتاج إلى الجواب الصحيح. لكن في مهام كثيرة يصعب كتابة الجواب المثالي، ويسهل أن تقول أي الجوابين أفضل. التعلم من التفضيلات يستخدم هذه الأحكام. الطريقة القديمة RLHF تدرب نموذج مكافأة ثم تستخدم التعلم المعزز. وDPO تصل إلى الهدف نفسه بخسارة واحدة بسيطة. لكن البساطة تخفي فخًا وقعنا فيه، وسنعرضه بالأرقام.

## مثال من الحياة

تعلم الطبخ من ذواق لا يطبخ: يتذوق طبقين ويقول «الأول أفضل». مع الوقت تفهم ما يحبه. لكن لو ركزت فقط على أن تجعل الطبق الثاني أسوأ، قد تفسد الأول أيضًا، فيبقى الأول «أفضل» نسبيًا وكلاهما سيئ.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["سؤال"] --> C["جواب مفضل"]
    P --> R["جواب مرفوض"]
    C --> M["الهامش: كم تغير كل منهما مقارنة بالمرجع"]
    R --> M
    M --> L["-log σ(β · الهامش)"]
```

## الشرح

**الخسارة.** لكل زوج نحسب لوغاريتم احتمال الجواب المفضل والمرفوض تحت النموذج الذي ندربه، وتحت نموذج مرجعي مجمد هو نسخة من النموذج قبل DPO. الهامش هو: كم زاد احتمال المفضل مقارنة بالمرجع، ناقص كم زاد احتمال المرفوض. والخسارة $-\log \sigma(\beta \cdot \text{margin})$. كلما كبر الهامش صغرت الخسارة.

**لماذا المرجع؟** يقيس التغيير لا الاحتمال المطلق، ويعمل كحبل يمنع النموذج من الابتعاد كثيرًا عن نقطة البداية. والمعامل $\beta$ يحدد قوة هذا الحبل: كلما صغر سمح بابتعاد أكبر. استخدمنا 0.1، القيمة الشائعة.

**تجربتنا.** أخذنا النموذج بعد ضبط LoRA، وطرحنا عليه أسئلة العد من أمثلة تدريب جديدة. كل جواب خاطئ أنتجه صار جوابًا مرفوضًا، والعدد الصحيح جوابًا مفضلًا. هذا هو الشكل الشائع اليوم: تفضيلات مبنية على أخطاء النموذج نفسه.

**الفشل.** DPO وحدها رفعت نسبة الأزواج التي يفضل فيها النموذج الجواب الصحيح إلى أكثر من 90%، لكن الدقة الفعلية على العد انهارت إلى قرب الصفر. السبب ظاهر في رقم واحد: لوغاريتم احتمال الجواب المفضل نفسه نزل كثيرًا. الخسارة لا تطلب رفع احتمال المفضل، بل رفع الفرق. وأسهل طريق إلى الفرق أن ينخفض الاثنان، والمرفوض أسرع. ذهب الاحتمال إلى أجوبة أخرى لم تظهر في الأزواج، ومنها أجوبة بلا معنى. يسمي الباحثون هذا انزياح الاحتمال.

**العلاج.** نضيف إلى الخسارة مصطلح SFT على الجواب المفضل: متوسط سالب لوغاريتم احتماله. هذا يجبر النموذج على إبقاء المفضل محتملًا. مع هذا المصطلح ارتفع احتمال المفضل بدل أن ينهار، وبقي النموذج سليمًا. لكن الدقة على العد لم تتحسن، بل نقصت من نحو 0.69 إلى 0.50. والدرس الأعمق: التفضيلات تغير ما يختاره النموذج من بين ما يستطيعه، ولا تعلمه مهارة لا يملكها. للعد، أمثلة SFT صحيحة أكثر أنفع.

## احسبها بيدك

زوج واحد. لوغاريتم احتمال المفضل تحت النموذج $-2.0$ وتحت المرجع $-1.5$، والمرفوض $-6.0$ و$-1.0$. الهامش $(-2.0 + 1.5) - (-6.0 + 1.0) = -0.5 + 5.0 = 4.5$. والخسارة مع $\beta = 0.1$: $-\log \sigma(0.45) = 0.49$. لاحظ أن المفضل نفسه صار أقل احتمالًا من المرجع، ومع ذلك الهامش كبير والخسارة نزلت. هذا هو الانزياح في زوج واحد.

## جرّبها بالكود

```python
import torch
from labs.llm.finetune import dpo_loss

policy_chosen, ref_chosen = torch.tensor([-2.0]), torch.tensor([-1.5])
policy_rejected, ref_rejected = torch.tensor([-6.0]), torch.tensor([-1.0])
loss, win = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1)
print(f"loss={loss.item():.2f} preferred wins={win.item():.0f}")

print("both answers fall, rejected faster:")
for drop in (0.0, 2.0, 5.0, 10.0):
    loss, _ = dpo_loss(ref_chosen - drop, ref_rejected - 2 * drop, ref_chosen, ref_rejected)
    print(f"  chosen logprob={(ref_chosen - drop).item():6.1f} probability={torch.exp(ref_chosen - drop).item():.5f} loss={loss.item():.3f}")
```

```text
loss=0.49 preferred wins=1
both answers fall, rejected faster:
  chosen logprob=  -1.5 probability=0.22313 loss=0.693
  chosen logprob=  -3.5 probability=0.03020 loss=0.598
  chosen logprob=  -6.5 probability=0.00150 loss=0.474
  chosen logprob= -11.5 probability=0.00001 loss=0.313
```

الخسارة تنزل باستمرار بينما احتمال الجواب المفضل ينهار من 0.22 إلى 0.00001. الخسارة وحدها لا ترى المشكلة. والآن التجربة الحقيقية:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.finetune import accuracy, add_lora, answer, batch, dpo_loss, make_tasks, merge_lora, sentences, sequence_logprob, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
torch.manual_seed(0)
tune(base, add_lora(base), train, tok, lr=1e-3, device="cuda")
reference = merge_lora(base).eval()

counting = [e for e in make_tasks(sentences(tok, data)[0], 6000, 2) if e[0].startswith(("كم", "How"))][:1500]
pairs = [(q, a, got) for q, a in counting if (got := answer(reference, tok, q, device="cuda")) != a]
count_test = [e for e in test if e[0].startswith(("كم", "How"))]
print(f"pairs from mistakes: {len(pairs)} of {len(counting)}  counting accuracy before: {accuracy(reference, tok, count_test, 'cuda'):.3f}")

for name, sft_weight in (("DPO", 0.0), ("DPO + SFT term", 1.0)):
    torch.manual_seed(0)
    policy = copy.deepcopy(reference)
    optimizer = torch.optim.AdamW(add_lora(policy), lr=1e-4)
    rng = np.random.default_rng(0)
    for step in range(300):
        chosen = [pairs[i] for i in rng.integers(0, len(pairs), 16)]
        xc, yc, mc = batch([(q, a) for q, a, _ in chosen], tok, 256, "cuda")
        xr, yr, mr = batch([(q, r) for q, _, r in chosen], tok, 256, "cuda")
        with torch.no_grad():
            ref_c, ref_r = sequence_logprob(reference, xc, yc, mc), sequence_logprob(reference, xr, yr, mr)
        pol_c = sequence_logprob(policy, xc, yc, mc)
        loss, win = dpo_loss(pol_c, sequence_logprob(policy, xr, yr, mr), ref_c, ref_r)
        loss = loss - sft_weight * (pol_c / mc.sum(1)).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    change = (pol_c - ref_c).mean().item()
    print(f"{name}: preferred wins={win.item():.2f} preferred logprob change={change:+.2f} "
          f"counting accuracy={accuracy(policy, tok, count_test, 'cuda'):.3f} all tasks={accuracy(policy, tok, test, 'cuda'):.3f}")
```

```text
pairs from mistakes: 407 of 1500  counting accuracy before: 0.692
DPO: preferred wins=0.81 preferred logprob change=-8.29 counting accuracy=0.006 all tasks=0.430
DPO + SFT term: preferred wins=0.81 preferred logprob change=+0.73 counting accuracy=0.503 all tasks=0.737
```

DPO وحدها: يفوز المفضل في أغلب الأزواج، لكن احتماله نفسه نزل كثيرًا، وانهار العد ومعه المهام الأخرى. ومع مصطلح SFT: ارتفع احتمال المفضل ولم ينهر النموذج، لكن العد لم يتحسن بل نقص. هذه نتيجة صادقة ومهمة: لا تستخدم DPO لتعليم مهارة، واستخدمها لاختيار أسلوب أو سلوك يستطيعه النموذج أصلًا، وراقب دائمًا احتمال الجواب المفضل لا الخسارة وحدها.

## أخطاء شائعة

- **مراقبة الخسارة ونسبة الفوز فقط.** قد ترتفعان والنموذج ينهار.
- **DPO لتعليم مهارة غير موجودة.** التفضيلات تختار، لا تعلّم.
- **مرجع مختلف عن نقطة البداية.** الهامش يقيس تغييرًا غير حقيقي.
- **معدل تعلم الضبط مع DPO.** DPO حساس، وابدأ بمعدل أصغر.
- **أزواج المفضل والمرفوض فيها متطابقان.** تُحذف قبل التدريب.

## تمارين

**1.** احسب الخسارة في الحساب اليدوي لو كان $\beta = 0.5$.

<details>
<summary>الحل</summary>

$-\log \sigma(2.25) = 0.10$. معامل أكبر يجعل الهامش نفسه يعطي خسارة أقل، أي ضغطًا أقل للابتعاد أكثر.

</details>

**2.** ما الرقم الذي يكشف الانزياح أثناء التدريب؟

<details>
<summary>الحل</summary>

تغير لوغاريتم احتمال الجواب المفضل مقارنة بالمرجع. إذا صار سالبًا ويكبر، فالنموذج يخفض المفضل مع المرفوض.

</details>

**3.** اقترح مهمة تناسب DPO في نموذجنا أكثر من العد.

<details>
<summary>الحل</summary>

مثال: تفضيل الجواب بلغة السؤال على الجواب باللغة الأخرى، مثل «العربية» على «Arabic» لسؤال عربي. النموذج يعرف الشكلين، والتفضيل يختار بينهما.

</details>

## الخلاصة

- DPO ترفع هامش المفضل على المرفوض مقارنة بنموذج مرجعي مجمد.
- الهامش قد يكبر والاحتمالان ينخفضان: هذا انزياح الاحتمال.
- مصطلح SFT على المفضل يمنع الانهيار.
- التفضيلات تختار بين ما يستطيعه النموذج، ولا تعلمه مهارة جديدة.

## المراجع

1. Rafailov et al. (2023)، [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
2. Pal et al. (2024)، [Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228)
3. Pang et al. (2024)، [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733)
4. Razin et al. (2024)، [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/06-dpo.md) · [السابق: QLoRA](../17-fine-tuning/05-qlora.md) · [التالي: التقطير](../17-fine-tuning/07-distillation.md)
<!-- /nav -->
