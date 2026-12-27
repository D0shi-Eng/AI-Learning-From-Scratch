import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from tools import course


class Tools(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.page = self.root / "page.md"
        patch = mock.patch.object(course, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, text):
        self.page.write_text(text, encoding="utf-8")

    def test_links(self):
        self.write("[a](#top) [b](http://example.com) [c](mailto:x) [d](page.md#x) [e](missing.md)")
        self.assertEqual(list(course.broken_links(self.page)), ["missing.md"])

    def test_code_runs_as_one_program(self):
        self.write("```python\nx = 2\n```\n\n```python\nprint(x + 1)\n```\n\n```text\n3\n```\n")
        self.assertEqual(course.run_page(self.page), [])

    def test_wrong_output_is_reported(self):
        self.write("```python\nprint(3)\n```\n\n```text\n4\n```\n")
        self.assertEqual(len(course.run_page(self.page)), 1)

    def test_crash_and_undocumented_output_are_reported(self):
        self.write("```python\n1/0\n```\n")
        self.assertIn("ZeroDivisionError", course.run_page(self.page)[0])
        self.write("```python\nprint(3)\n```\n")
        self.assertEqual(len(course.run_page(self.page)), 1)

    def test_record_writes_the_real_output(self):
        self.write("```python\nprint(3)\n```\n\n```text\nwrong\n```\n\nafter\n")
        self.assertEqual(course.record_page(self.page), [])
        self.assertEqual(course.run_page(self.page), [])
        self.assertIn("```text\n3\n```\n\nafter", self.page.read_text(encoding="utf-8"))

    def test_record_reports_output_that_has_no_block(self):
        self.write("```python\nprint(3)\n```\n\nprose\n\n```text\n-\n```\n")
        self.assertEqual(len(course.record_page(self.page)), 1)

    def test_curriculum_is_consistent(self):
        modules = course.load(Path(course.__file__).parent.parent / "curriculum.psv")
        self.assertEqual((len(modules), sum(len(m.lessons) for m in modules)), (27, 200))
        for m in modules:
            self.assertIn(m.part, course.PARTS)
            self.assertEqual(len({l.file for l in m.lessons}), len(m.lessons))
            for l in m.lessons:
                self.assertIn(l.needs, course.NEEDS)


if __name__ == "__main__":
    unittest.main()
