import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import app


class Tests(unittest.TestCase):
    def test_bad_upload(self):
        with app.app.test_client() as client:
            for _ in range(2):
                self.assertEqual(client.post("/extract").status_code, 400)

    def test_audio(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.separate", lambda x: x):
            raw = Path(tmp) / "test"
            frames = app.STEP + 123
            raw.write_bytes(b"\0" * frames * 8)
            data = b"".join(app.generate(raw, frames))
            with wave.open(io.BytesIO(data)) as audio:
                self.assertEqual(audio.getnframes(), frames)
                self.assertEqual(len(audio.readframes(frames)), frames * 4)
            self.assertTrue(b"".join(app.encode_mp3(app.generate(raw, frames))))
