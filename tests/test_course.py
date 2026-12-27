import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from labs import agent, line, train, vision

ROOT = Path(__file__).resolve().parent.parent


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class Labs(unittest.TestCase):
    def test_regression_learns_the_rate(self):
        self.assertAlmostEqual(quiet(line.train), 3)

    def test_learning_rate_limit(self):
        # الحد النظري للاستقرار هنا 2 / (2 * mean(x^2)) أي نحو 0.2143
        self.assertAlmostEqual(quiet(line.train, 0.21, 2000), 3)
        self.assertGreater(abs(quiet(line.train, 0.22, 2000)), 1e6)

    def test_agent_prefers_the_goal(self):
        for left, right in quiet(agent.train)[1:4]:
            self.assertGreater(right, left)

    def test_vision_rule(self):
        self.assertEqual(vision.predict([0, 1, 0] * 3), "vertical")

    def test_vision_network_learns_what_one_neuron_cannot(self):
        clean, _ = vision.dataset()
        self.assertLess(vision.accuracy(vision.train(hidden=0), clean), 1)
        self.assertEqual(vision.accuracy(vision.train(hidden=6), clean), 1)

    def test_language_model_improves(self):
        for lang in ("ar", "en"):
            start, best = quiet(train.train, ROOT / "data" / lang)
            self.assertLess(best, start)

    def test_leakage_is_rejected(self):
        with TemporaryDirectory() as d:
            for name in ("train", "valid", "test"):
                Path(d, name + ".txt").write_text("same example")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                train.train(Path(d))

    def test_generated_arabic_is_valid_utf8_without_env_setup(self):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
        with TemporaryDirectory() as d:
            model = Path(d, "ar.json")
            for args in (["labs/train.py", "data/ar", "--out", str(model)], ["labs/generate.py", str(model)]):
                run = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, check=True)
        words = set((ROOT / "data/ar/train.txt").read_text(encoding="utf-8").split())
        self.assertLessEqual(set(run.stdout.decode("utf-8").split()), words)


class Data(unittest.TestCase):
    def test_arabic_subject_and_verb_agree(self):
        # كل الأفعال مؤنثة، فيجب أن تكون كل الأسماء مؤنثة
        feminine = {"سارة", "مريم", "هند"}
        for split in ("train", "valid", "test"):
            for sentence in (ROOT / f"data/ar/{split}.txt").read_text(encoding="utf-8").splitlines():
                self.assertIn(sentence.split()[0], feminine)

    def test_learner_data_is_ignored_by_git(self):
        run = subprocess.run(["git", "check-ignore", "-q", "data/my/train.txt"], cwd=ROOT)
        self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
