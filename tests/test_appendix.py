import unittest
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import appendix

Module = namedtuple("Module", "number folder title part lessons")
Lesson = namedtuple("Lesson", "file title needs")
PAGES = {
    "en": "# A\n\n## Explanation\n\n**Backprop** is the chain rule. More.\n\n**Pairs:** Intro only. Pairs are two.\n\n"
          "## References\n\n1. X (2020), [Paper](https://example.com/p)\n2. Y (2021), [Same](https://example.com/p)\n",
    "ar": "# أ\n\n## الشرح\n\n**الانتشار** هو قاعدة السلسلة. المزيد.\n\n**الأزواج:** تمهيد فقط. الأزواج اثنان.\n\n"
          "## المراجع\n\n1. X (2020), [Paper](https://example.com/p)\n",
}


class Appendix(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.docs = Path(folder.name)
        for lang, text in PAGES.items():
            (self.docs / lang / "01-m").mkdir(parents=True)
            (self.docs / lang / "01-m" / "01-a.md").write_text(text, encoding="utf-8")
        self.source = self.docs / "glossary.psv"
        self.modules = [Module("01", "01-m", {"ar": "م", "en": "M"}, "A",
                               [Lesson("01-a.md", {"ar": "أ", "en": "A"}, "read")])]

    def build(self, rows):
        self.source.write_text("# header\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return appendix.pages(self.modules, self.docs, self.source)

    def test_definition_keeps_the_term_when_it_is_the_subject(self):
        pages, problems = self.build(["01-m/01-a.md|Backprop|Backprop|الانتشار"])
        self.assertEqual(problems, [])
        self.assertIn("Backprop is the chain rule. [", pages[self.docs / "en" / appendix.GLOSSARY])
        self.assertIn("الانتشار هو قاعدة السلسلة. [", pages[self.docs / "ar" / appendix.GLOSSARY])

    def test_colon_heading_and_intro_sentence(self):
        pages, problems = self.build(["01-m/01-a.md|Pairs|Pairs|الأزواج"])
        self.assertEqual(problems, [])
        self.assertIn("Intro only. Pairs are two. [", pages[self.docs / "en" / appendix.GLOSSARY])

    def test_missing_heading_is_reported(self):
        _, problems = self.build(["01-m/01-a.md|Nothing|Nothing|لا شيء"])
        self.assertEqual(len(problems), 1)

    def test_references_are_listed_once(self):
        pages, _ = self.build([])
        self.assertEqual(pages[self.docs / "en" / appendix.REFERENCES].count("https://example.com/p"), 1)


if __name__ == "__main__":
    unittest.main()
