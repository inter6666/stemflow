import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
import app


class Tests(unittest.TestCase):
    def test_bad_upload(self):
        with app.app.test_client() as client:
            for _ in range(2):
                self.assertEqual(client.post("/extract").status_code, 400)

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.separate", lambda x: x):
            raw = Path(tmp) / "test"
            for frames in (1, app.STEP, app.STEP + 1, app.STEP * 2 + 123):
                data = np.random.default_rng(42).random((frames, 2), dtype=np.float32)
                data.tofile(raw)
                for high in (False, True):
                    out = np.concatenate(list(app.chunks(raw, frames, high)))
                    self.assertEqual(out.shape, data.shape)
                    if high:
                        data_expected = data * (0.25 + 0.75 / 1.022)
                    else:
                        data_expected = data
                    np.testing.assert_allclose(out, data_expected, atol=2e-7)

    @patch("app.get_model")
    @patch("app.separate", lambda x: x)
    def test_modes(self, model):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            app.ffmpeg(
                "-f",
                "lavfi",
                "-i",
                "color=s=160x120",
                "-f",
                "lavfi",
                "-i",
                "sine=sample_rate=48000",
                "-t",
                "1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                video,
            )

            def extract(mode, fmt):
                with app.app.test_client() as client:
                    with client.post(
                        f"/extract?mode={mode}&format={fmt}",
                        data={"video": (io.BytesIO(video.read_bytes()), "clip.mp4")},
                    ) as res:
                        self.assertEqual(res.status_code, 200)
                        self.assertEqual(len(res.data), int(res.headers["X-Bytes"]))
                        return res.data

            with wave.open(io.BytesIO(extract("original", "wav"))) as wav:
                self.assertEqual(wav.getframerate(), 48000)
                self.assertEqual(wav.getsampwidth(), 3)
            self.assertIn(b"ftyp", extract("original", "m4a")[:16])
            model.assert_not_called()
            self.assertGreater(len(extract("music", "mp3")), 30000)
            self.assertIn(b"ftyp", extract("video", "mp4")[:16])
