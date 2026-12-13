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
        with tempfile.TemporaryDirectory() as tmp, patch(
            "app.process_window", lambda x, quality, job: x
        ):
            raw = Path(tmp) / "test"
            for frames in (1, app.STEP, app.STEP + 1, app.STEP * 2 + 123):
                data = np.random.default_rng(42).random((frames, 2), dtype=np.float32)
                data.tofile(raw)
                for quality in ("fast", "high", "strong", "game", "classic"):
                    out = np.concatenate(list(app.chunks(raw, frames, quality)))
                    self.assertEqual(out.shape, data.shape)
                    np.testing.assert_allclose(out, data, atol=2e-7)

    def test_model_bias_on_silence(self):
        silence = np.zeros((2, app.SIZE), dtype=np.float32)
        with patch("app.separate", return_value=np.full_like(silence, 0.001)):
            for mode in ("fast", "high", "strong", "game"):
                self.assertFalse(app.process_window(silence, mode).any())

    def test_balanced_polarities(self):
        x = np.random.default_rng(3).normal(0, 0.05, (2, app.SIZE)).astype("f")

        def biased(data, vocals):
            return data + 0.001

        with patch("app.separate", side_effect=biased) as model:
            result = app.process_window(x, "high")
            self.assertEqual(model.call_count, 2)
            np.testing.assert_allclose(result, x, atol=2e-7)

    def test_vocal_mask(self):
        t = np.arange(app.SIZE, dtype=float) / app.RATE
        voice = np.tile(np.sin(2 * np.pi * 500 * t), (2, 1)).astype("f")
        music = np.tile(np.sin(2 * np.pi * 2400 * t), (2, 1)).astype("f")
        mix = music + voice
        leaked = music + 0.45 * voice
        normal = app.clean(mix, leaked)
        strong = app.clean(mix, leaked, voice)
        self.assertLess(np.mean(strong * voice), 0.2 * np.mean(normal * voice))
        self.assertGreater(np.mean(strong * music), 0.98 * np.mean(music**2))

    def test_game_preserves_effects_and_rejects_voice(self):
        t = np.arange(44100) / 44100
        tone = np.sin(2 * np.pi * 2800 * t) * 0.1
        speech = np.sin(2 * np.pi * 360 * t) * 0.4
        effects = np.stack([tone, -0.5 * tone]).astype("f")
        speech = np.stack([speech, speech]).astype("f")
        mix = effects + speech
        estimate = 0.95 * effects + 0.15 * speech
        out = app.preserve_effects(mix, estimate, speech)
        # Keep the original stereo difference and the level of the quiet cue.
        np.testing.assert_allclose(out[0] - out[1], effects[0] - effects[1], atol=2e-6)
        self.assertGreater(np.mean(out * effects), 0.98 * np.mean(effects**2))
        self.assertLess(abs(np.mean(out * speech)), 0.05 * np.mean(speech**2))
        # Off-centre voice should not be reintroduced by side restoration.
        speech[1] = 0
        self.assertLess(
            np.max(abs(app.preserve_effects(speech, 0 * speech, speech))), 1e-6
        )

    def test_classic_reproduces_v2(self):
        x = np.ones((2, 100), dtype="f")
        with patch(
            "app.separate", side_effect=lambda data, vocals: data * 0.8
        ) as model:
            out = app.process_window(x, "classic")
            self.assertEqual(model.call_count, 2)
            np.testing.assert_allclose(
                out, x * (0.25 * 0.8 + 0.75 * 0.64 / 1.022), rtol=1e-6
            )

    @patch("app.get_model")
    @patch("app.separate", lambda x, vocals: np.zeros_like(x) if vocals else x)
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

            def extract(mode, fmt, quality="high"):
                with app.app.test_client() as client:
                    with client.post(
                        f"/extract?mode={mode}&format={fmt}&quality={quality}",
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
            for mode in ("game", "classic", "strong"):
                self.assertIn(b"ftyp", extract("video", "mp4", mode)[:16])
