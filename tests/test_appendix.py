import unittest
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import appendix

Module = namedtuple("Module", "number folder title part lessons")
Lesson = namedtuple("Lesson", "file title needs")
PAGES = {
    "en": "# A\n\n## Explanation\n\n**Backprop** is the chain rule. More.\n\n**Pairs:** Intro only. Pairs are two.\n\n"
          "**Fair.** Fair means equal rates, i.e. the same share. Second.\n\n**Table:**\n\n| a |\n|---|\n\n"
          "**Rule.** Fair holds when:\n\n"
          "## References\n\n1. X (2020), [Paper](https://example.com/p)\n2. Y (2021), [Other](https://example.com/q).\n"
          "3. [Contents](../README.md)\n",
    "ar": "# أ\n\n## الشرح\n\n**الانتشار** هو قاعدة السلسلة. المزيد.\n\n**الأزواج:** تمهيد فقط. الأزواج اثنان.\n\n"
          "**العدالة.** العدالة تعني تساوي النسب. ثانية.\n\n**الجدول:**\n\n| أ |\n|---|\n\n"
          "**القاعدة.** تتحقق العدالة حين:\n\n"
          "## المراجع\n\n1. X (2020), [Paper](https://example.com/p)\n2. Y (2021), [Other](https://example.com/q).\n"
          "3. [الفهرس](../README.md)\n",
}


class Appendix(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.docs = Path(folder.name)
        for lang, text in PAGES.items():
            for lesson in ("01-a.md", "02-b.md"):
                (self.docs / lang / "01-m").mkdir(parents=True, exist_ok=True)
                (self.docs / lang / "01-m" / lesson).write_text(text, encoding="utf-8")
        self.source = self.docs / "glossary.psv"
        self.modules = [Module("01", "01-m", {"ar": "م", "en": "M"}, "A",
                               [Lesson(f, {"ar": "أ", "en": "A"}, "read") for f in ("01-a.md", "02-b.md")])]

    def build(self, rows):
        self.source.write_text("# header\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return appendix.pages(self.modules, self.docs, self.source)

    def glossary(self, pages, lang="en"):
        return pages[self.docs / lang / appendix.GLOSSARY]

    def test_definition_keeps_the_term_when_it_is_the_subject(self):
        pages, problems = self.build(["01-m/01-a.md|Backprop|Backprop|الانتشار"])
        self.assertEqual(problems, [])
        self.assertIn("Backprop is the chain rule. [", self.glossary(pages))
        self.assertIn("الانتشار هو قاعدة السلسلة. [", self.glossary(pages, "ar"))

    def test_colon_heading_and_intro_sentence(self):
        pages, problems = self.build(["01-m/01-a.md|Pairs|Pairs|الأزواج"])
        self.assertEqual(problems, [])
        self.assertIn("Intro only. Pairs are two. [", self.glossary(pages))

    def test_abbreviation_does_not_end_the_sentence(self):
        pages, _ = self.build(["01-m/01-a.md|Fair|Fair|العدالة"])
        self.assertIn("equal rates, i.e. the same share. [", self.glossary(pages))
        self.assertIn("العدالة تعني تساوي النسب. [", self.glossary(pages, "ar"))

    def test_empty_or_unfinished_definition_is_reported_unless_written(self):
        _, problems = self.build(["01-m/01-a.md|Table|Table|الجدول", "01-m/01-a.md|Rule|Rule|القاعدة"])
        self.assertEqual(len(problems), 2)
        pages, problems = self.build(["01-m/01-a.md|Table|Table|الجدول|A grid of values.|شبكة من القيم."])
        self.assertEqual(problems, [])
        self.assertIn("A grid of values. [", self.glossary(pages))

    def test_missing_heading_is_reported(self):
        _, problems = self.build(["01-m/01-a.md|Nothing|Nothing|لا شيء"])
        self.assertEqual(len(problems), 1)

    def test_translation_equal_up_to_case_is_not_repeated(self):
        pages, _ = self.build(["01-m/01-a.md|Backprop|Backprop|BACKPROP (Backprop)"])
        self.assertIn("**Backprop**: ", self.glossary(pages))

    def test_references_are_complete_listed_once_with_every_lesson(self):
        pages, problems = self.build([])
        page = pages[self.docs / "en" / appendix.REFERENCES]
        self.assertEqual(problems, [])
        self.assertEqual(page.count("https://example.com/p"), 1)
        self.assertIn("https://example.com/q", page)
        self.assertIn("(01-m/01-a.md) · [Lesson](01-m/02-b.md)", page)
        self.assertNotIn("README", page.split("# Reference index")[1])


if __name__ == "__main__":
    unittest.main()
