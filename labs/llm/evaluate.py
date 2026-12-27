"""أدوات التقييم: الحيرة وبتات الحرف، وأسئلة الاختيار بالاحتمال، وفترات الثقة والمقارنة المزدوجة."""
import math
import random

import torch
from torch.nn import functional as F


def perplexity(loss):
    """الحيرة = e^الخسارة: كأن النموذج يتردد بين هذا العدد من الرموز المتساوية."""
    return math.exp(loss)


def bits_per_char(loss, chars_per_token):
    """خسارة لكل حرف بالبت: تقارن نماذج بمفردات مختلفة، لأن الحيرة تعتمد على تقطيع النص."""
    return loss / math.log(2) / chars_per_token


@torch.no_grad()
def choice_logprob(model, prefix, choice):
    """مجموع لوغاريتم احتمال رموز الخيار بعد البادئة."""
    ids = torch.tensor([prefix + choice], device=model.head.weight.device)
    logp = F.log_softmax(model(ids[:, :-1]).float(), -1)[0]
    return sum(logp[len(prefix) - 1 + i, t].item() for i, t in enumerate(choice))


def pick(model, tokenizer, prefix, choices, normalise=False):
    """الخيار الأعلى احتمالًا. normalise يقسم على عدد الرموز كي لا يُظلم الخيار الطويل."""
    p = tokenizer.encode(prefix)
    scores = []
    for c in choices:
        ids = tokenizer.encode(c)
        s = choice_logprob(model, p, ids)
        scores.append(s / len(ids) if normalise else s)
    return max(range(len(choices)), key=scores.__getitem__)


def bootstrap(hits, n=2000, seed=0):
    """فترة ثقة 95% للمتوسط: نعيد سحب الأمثلة مع الإرجاع ونأخذ المئين 2.5 و97.5."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(hits, k=len(hits))) / len(hits) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap(a, b, n=2000, seed=0):
    """الفرق بين نظامين على الأمثلة نفسها: نسحب الأمثلة لا الأنظمة، فيُلغى أثر صعوبة المثال."""
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = sorted(sum(a[i] - b[i] for i in s) / len(a) for s in (rng.choices(idx, k=len(a)) for _ in range(n)))
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def mcnemar(a, b):
    """اختبار ماكنمار الدقيق: يعتمد فقط على الأمثلة التي اختلف فيها النظامان."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def cohen_kappa(a, b):
    """الاتفاق بين حكمين بعد طرح الاتفاق المتوقع بالصدفة."""
    labels = set(a) | set(b)
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    chance = sum((a.count(l) / len(a)) * (b.count(l) / len(b)) for l in labels)
    return (observed - chance) / (1 - chance) if chance < 1 else 1.0
