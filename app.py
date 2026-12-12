import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
import wave
import lameenc

from flask import Flask, request, Response, send_file
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
from scipy import signal

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model.onnx"
URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx"
SHA = "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc"
RATE, FFT, HOP = 44100, 6144, 1024
SIZE = 255 * HOP
MARGIN = 16 * HOP
STEP = SIZE - 2 * MARGIN
LIMIT = 500 * 1024**2
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = LIMIT + 65536
busy = threading.Lock()


def load_model():
    if not MODEL.exists():
        part = MODEL.with_suffix(".part")
        print("下载 UVR 模型…", flush=True)
        urllib.request.urlretrieve(URL, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA:
            raise ValueError("模型校验失败，请重新下载")
        part.replace(MODEL)
    elif hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise ValueError("请移除损坏的 model.onnx 并重启")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])


def separate(x):
    # Pack stereo real/imaginary parts in the channel order expected by MDX.
    params = dict(nperseg=FFT, noverlap=FFT - HOP)
    spec = signal.stft(x, **params)[2] * (FFT / 2)
    spec = spec[:, :-1]
    spec[:, :3] = 0
    data = np.stack([spec.real, spec.imag], axis=1).reshape(1, 4, FFT // 2, 256)
    pred = model.run(None, {model.get_inputs()[0].name: data})[0][0]
    out = pred[::2] + 1j * pred[1::2]
    out = np.pad(out, ((0, 0), (0, 1), (0, 0)))
    return signal.istft(out / (FFT / 2), **params)[1] * 1.022


def generate(raw, frames):
    header = io.BytesIO()
    with wave.open(header, "wb") as wav:
        wav.setparams((2, 2, RATE, frames, "NONE", ""))
        wav.writeframesraw(b"")
        yield header.getvalue()
        # Closing wave would patch the local header. The sent bytes stay unchanged.
    with raw.open("rb") as source:
        for pos in range(0, frames, STEP):
            start = max(0, pos - MARGIN)
            left = max(0, MARGIN - pos)
            source.seek(start * 8)
            data = np.fromfile(source, dtype="<f4", count=(SIZE - left) * 2).reshape(
                -1, 2
            )
            x = np.zeros((2, SIZE), np.float32)
            x[:, left : left + len(data)] = data.T
            count = min(STEP, frames - pos)
            y = separate(x)[:, MARGIN : MARGIN + count]
            yield (np.clip(y.T, -1, 1) * 32767).astype("<i2").tobytes()


def encode_mp3(wav):
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(320)
    encoder.set_in_sample_rate(RATE)
    encoder.set_channels(2)
    encoder.set_quality(2)
    next(wav)  # Skip the WAV header.
    for pcm in wav:
        yield bytes(encoder.encode(pcm))
    yield bytes(encoder.flush())


@app.get("/source.zip")
def source():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (
            "app.py",
            "index.html",
            "requirements.txt",
            "README.md",
            "test_app.py",
            "Start.cmd",
            "windows_start.py",
            ".gitignore",
        ):
            archive.write(ROOT / name, "stemflow/" + name)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="stemflow.zip")


@app.get("/")
def index():
    return send_file(ROOT / "index.html")


@app.post("/extract")
def extract():
    if not busy.acquire(False):
        return "正在处理其他视频，请稍后再试", 429
    tmp = tempfile.TemporaryDirectory()
    streaming = False
    try:
        video = request.files.get("video")
        if not video or Path(video.filename).suffix.lower() not in (
            ".mp4",
            ".mov",
            ".webm",
            ".mkv",
            ".avi",
            ".m4v",
        ):
            return "请选择支持的视频文件", 400
        path = Path(tmp.name) / "source"
        raw = path.with_name("audio")
        video.save(path)
        if path.stat().st_size > LIMIT:
            return "视频超过 500 MB", 413
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,webm,avi",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-t",
                "601",
                "-ac",
                "2",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                str(raw),
            ],
            check=True,
            timeout=120,
        )
        frames = raw.stat().st_size // 8
        if frames > RATE * 600:
            return "音轨超过 10 分钟，请先剪短视频", 400
        if not frames:
            return "没有检测到音频", 400
        mp3 = request.args.get("format") == "mp3"
        stream = generate(raw, frames)
        response = Response(
            encode_mp3(stream) if mp3 else stream,
            mimetype="audio/mpeg" if mp3 else "audio/wav",
        )
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
                "X-Bytes": str(frames * 40000 // RATE if mp3 else 44 + frames * 4),
            }
        )
        response.call_on_close(tmp.cleanup)
        response.call_on_close(busy.release)
        streaming = True
        return response
    except (subprocess.SubprocessError, OSError):
        return "读取失败，请检查视频是否完整且包含音轨", 422
    finally:
        if not streaming:
            tmp.cleanup()
            busy.release()


if __name__ == "__main__":
    model = load_model()
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=3000)
