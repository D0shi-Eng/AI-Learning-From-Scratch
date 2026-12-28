import hashlib
import tempfile
import unittest
from pathlib import Path

from tools import vendor


class VendorTest(unittest.TestCase):
    def test_cached_file_is_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            cache, digest = Path(folder), hashlib.sha256(b"good").hexdigest()
            (cache / digest[:16]).write_bytes(b"good")
            self.assertEqual(vendor.fetch("unused:", digest, cache), b"good")
            (cache / digest[:16]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                vendor.fetch("unused:", digest, cache)

    def test_theme_uses_the_local_copy(self):
        self.assertEqual(vendor.localize(f'load("{vendor.THEME_URL}")', "/m.js"), 'load("/m.js")')
        with self.assertRaises(ValueError):
            vendor.localize("load()", "/m.js")


if __name__ == "__main__":
    unittest.main()
