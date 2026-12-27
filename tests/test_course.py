from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import re
from labs import line, agent, train, vision

class Course(unittest.TestCase):
    def test_regression(self):
        self.assertAlmostEqual(line.train(),3)

    def test_agent(self):
        for left,right in agent.train()[1:4]:
            self.assertGreater(right,left)

    def test_image(self):
        self.assertEqual(vision.predict([0,1,0]*3),"vertical")

    def test_language(self):
        for lang in ("ar","en"):
            start,best = train.train(Path("data")/lang)
            self.assertLess(best,start)

    def test_leakage(self):
        with TemporaryDirectory() as d:
            for name in ("train","valid","test"):
                Path(d,name+".txt").write_text("same example")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                train.train(Path(d))

    def test_links(self):
        for page in Path(".").rglob("*.md"):
            for target in re.findall(r'\]\(([^)]+)\)',page.read_text(encoding="utf8")):
                if not target.startswith("https://"):
                    self.assertTrue((page.parent/target).exists(),target)
        self.assertEqual({p.name for p in Path("ar").glob("*.md")},{p.name for p in Path("en").glob("*.md")})
