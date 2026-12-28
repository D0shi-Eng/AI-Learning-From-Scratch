import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

from labs.llm.download import download


class DownloadTest(unittest.TestCase):
    def test_only_a_file_with_the_right_hash_is_kept(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            source, out = Path(folder, "source"), Path(folder, "out")
            (source / "ar").mkdir(parents=True)
            (source / "ar" / "a.parquet").write_bytes(b"data")
            url = source.as_uri() + "/"
            download(out, {"ar/a.parquet": hashlib.sha256(b"data").hexdigest()}, url)
            self.assertEqual((out / "ar-a.parquet").read_bytes(), b"data")
            with self.assertRaises(SystemExit):
                download(out, {"ar/a.parquet": hashlib.sha256(b"other").hexdigest()}, url)
            self.assertEqual([p.name for p in out.iterdir()], ["ar-a.parquet"])


if __name__ == "__main__":
    unittest.main()
