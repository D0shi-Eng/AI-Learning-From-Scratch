import unittest

import torch

from labs.llm.corpus import clean, deduplicate, is_valid, jaccard
from labs.llm.model import GPT, SIZES, Config
from labs.llm.tokenizer import Tokenizer
from labs.llm.train import Plan, fit, rate, starts

TEXT = "القطة تجلس على السجادة. والقطة تأكل السمك. The cat sat on the mat. The cat ate 123 fish!\n" * 20


class Corpus(unittest.TestCase):
    def test_clean_arabic(self):
        self.assertEqual(clean("مـــرحبًا   بكم.\n\n في ﻻ؟\nالمراجع\nمواليد 1993"), "مرحبا بكم.\nفي لا؟")
        self.assertEqual(clean("عنوان", sentences_only=False), "عنوان")

    def test_dedup_and_split(self):
        self.assertEqual(list(deduplicate(["a", "b", "a"])), ["a", "b"])
        self.assertEqual(is_valid("doc-7"), is_valid("doc-7"))
        self.assertAlmostEqual(sum(is_valid(i, 0.2) for i in range(5000)) / 5000, 0.2, delta=0.02)
        self.assertEqual(jaccard("a b c d e f g", "a b c d e f h"), 2 / 4)  # 3 شرائح لكل نص، مشتركتان


class Tokens(unittest.TestCase):
    def test_round_trip_and_compression(self):
        tok = Tokenizer.train(TEXT, 300)
        self.assertEqual(tok.size, 300)
        for text in (TEXT, "نص جديد لم يره 😀", ""):
            self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertLess(len(tok.encode(TEXT)), len(TEXT.encode("utf-8")) / 2)

    def test_fast_training_matches_the_clear_version(self):
        self.assertEqual(Tokenizer.train(TEXT, 330).merges, Tokenizer.train_slowly(TEXT, 330).merges)

    def test_merges_never_cross_words(self):
        tok = Tokenizer.train(TEXT, 320)
        self.assertTrue(all(b" " not in tok.vocab[t][1:] for t in tok.vocab))


class Model(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(0)
        model = GPT(Config(vocab=50, context=16, width=32, layers=2, heads=4)).eval()
        x = torch.randint(0, 50, (1, 16))
        y = x.clone(); y[0, 10:] = (y[0, 10:] + 1) % 50
        self.assertTrue(torch.allclose(model(x)[0, :10], model(y)[0, :10], atol=1e-6))
        self.assertFalse(torch.allclose(model(x)[0, 10:], model(y)[0, 10:]))

    def test_sizes(self):
        self.assertTrue(0.8e6 < GPT(SIZES["1m"]).count() < 1.2e6)
        self.assertTrue(8e6 < GPT(SIZES["10m"]).count() < 12e6)

    def test_learns_a_repeating_text(self):
        import numpy as np
        tokens = np.array(list(range(20)) * 200, dtype=np.uint16)
        config = Config(vocab=20, context=16, width=32, layers=2, heads=2)
        _, history = fit(tokens, tokens, config, Plan(steps=150, batch=16, top=3e-3, warmup=10, every=150), log=lambda *_: None)
        self.assertLess(history[-1]["valid"], 0.1)

    def test_evaluation_covers_the_whole_file(self):
        s = starts(10_000, 16, 20)
        self.assertEqual((s[0], len(s)), (0, 20))
        self.assertEqual(s[-1] + 17, 10_000)

    def test_bigram_baseline(self):
        import numpy as np
        from labs.llm.report import bigram_loss
        cycle = np.array([0, 1, 2] * 100, dtype=np.uint16)
        self.assertLess(bigram_loss(cycle, cycle, 3, smoothing=1e-6), 1e-4)        # كل رمز يحدد التالي
        noise = np.random.default_rng(0).integers(0, 3, 30000).astype(np.uint16)
        self.assertAlmostEqual(bigram_loss(noise, noise[:3000], 3), np.log(3), delta=0.01)

    def test_schedule(self):
        plan = Plan(steps=1000, warmup=100, top=1.0)
        self.assertAlmostEqual(rate(99, plan), 1.0)
        self.assertAlmostEqual(rate(1000, plan), 0.1)


class FineTuneTests(unittest.TestCase):
    def test_mask_covers_only_the_answer(self):
        from labs.llm.finetune import END, encode
        tok = Tokenizer.train("### Q\nhow many\n### A\n3\n" * 5, 270)
        ids, mask = encode(tok, "how many", "3", context=64)
        self.assertEqual(ids[-1], END)
        self.assertEqual([i for i, m in zip(ids, mask) if m], tok.encode("3") + [END])

    def test_lora_starts_as_the_base_and_merges_exactly(self):
        import torch
        from labs.llm.finetune import LoRALinear
        torch.manual_seed(0)
        base = torch.nn.Linear(8, 6)
        lora = LoRALinear(base, rank=2)
        x = torch.randn(3, 8)
        self.assertTrue(torch.equal(lora(x), base(x)))
        lora.B.data.normal_()
        self.assertTrue(torch.allclose(lora.merged()(x), lora(x), atol=1e-5))

    def test_nf4_beats_even_levels_on_normal_weights(self):
        import torch
        from labs.llm.finetune import NF4, dequantize, quantize
        w = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
        def error(levels):
            codes, scale = quantize(w, levels)
            return (dequantize(codes, scale, w.shape, levels) - w).pow(2).mean()
        self.assertEqual(int(quantize(torch.zeros(64) + 1.0)[0].max()), 15)  # القيمة العظمى تصبح المستوى الأخير
        self.assertLess(error(NF4), error(torch.linspace(-1, 1, 16)))

    def test_dpo_rewards_the_margin_not_the_probability(self):
        import torch
        from labs.llm.finetune import dpo_loss
        ref = torch.tensor([-1.0])
        lower_both, _ = dpo_loss(ref - 5, ref - 10, ref, ref)
        self.assertLess(lower_both.item(), dpo_loss(ref, ref, ref, ref)[0].item())   # هذا هو انزياح الاحتمال


class EvaluateTests(unittest.TestCase):
    def test_perplexity_and_bits(self):
        import math
        from labs.llm.evaluate import bits_per_char, perplexity
        self.assertAlmostEqual(perplexity(math.log(50)), 50)
        self.assertAlmostEqual(bits_per_char(math.log(2) * 3, 3), 1.0)

    def test_bootstrap_contains_the_mean(self):
        from labs.llm.evaluate import bootstrap
        low, high = bootstrap([1] * 80 + [0] * 20)
        self.assertTrue(low < 0.8 < high and high - low < 0.2)

    def test_mcnemar_ignores_agreements(self):
        from labs.llm.evaluate import mcnemar
        same = [1] * 50
        self.assertEqual(mcnemar(same + [1] * 10, same + [0] * 10), (10, 0, 2 / 1024))

    def test_kappa(self):
        from labs.llm.evaluate import cohen_kappa
        self.assertEqual(cohen_kappa(list("aabb"), list("aabb")), 1.0)
        self.assertAlmostEqual(cohen_kappa(list("abab"), list("aabb")), 0.0)


class CompressTests(unittest.TestCase):
    def test_gptq_and_awq_beat_rounding_on_output_error(self):
        from labs.llm.compress import awq, gptq, output_error, quantize_rtn
        g = torch.Generator().manual_seed(0)
        x = torch.randn(512, 64, generator=g) * torch.linspace(0.1, 3, 64)   # قنوات بأحجام مختلفة كما في الشبكات
        w = torch.randn(32, 64, generator=g)
        H = 2 * x.T @ x / len(x)
        rtn = output_error(w, quantize_rtn(w, 3, 32), H)
        self.assertLess(output_error(w, gptq(w, H, 3, 32), H), rtn)
        self.assertLessEqual(output_error(w, awq(w, H, x.abs().mean(0), 3, 32), H), rtn + 1e-6)

    def test_prune_ratio(self):
        from labs.llm.compress import prune
        w = torch.arange(1.0, 101.0).reshape(10, 10)
        self.assertEqual(int((prune(w, 0.3) == 0).sum()), 30)

    def test_cache_matches_plain_generation(self):
        from labs.llm.serve import generate_cached
        torch.manual_seed(0)
        model = GPT(Config(vocab=50, context=32, width=32, layers=2, heads=4)).eval()
        for p in model.parameters():
            p.data.normal_(0, 0.5)          # أوزان كبيرة كي يؤثر الانتباه في الرمز التالي فيكشف أي خطأ في الذاكرة
        start = torch.randint(0, 50, (2, 5))
        self.assertTrue(torch.equal(generate_cached(model, start, 10), model.generate(start, 10, temperature=0)))


class GGUFTests(unittest.TestCase):
    def test_round_trip(self):
        import os, tempfile
        import numpy as np
        from labs.llm.gguf import read_header, write
        path = os.path.join(tempfile.mkdtemp(), "m.gguf")
        write(path, {"general.architecture": "gpt", "gpt.context_length": 128}, {"a": np.ones((3, 5)), "b": np.zeros(7)})
        version, meta, info = read_header(path)
        self.assertEqual((version, meta["gpt.context_length"]), (3, 128))
        self.assertEqual([(n, s, t) for n, s, t, _ in info], [("a", (5, 3), "F32"), ("b", (7,), "F32")])
        self.assertEqual(info[1][3] % 32, 0)


if __name__ == "__main__":
    unittest.main()
