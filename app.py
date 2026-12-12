import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from functools import lru_cache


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


@lru_cache(maxsize=1)
def get_model():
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
    opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
    return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])


def separate(x):
    # Pack stereo real/imaginary parts in the channel order expected by MDX.
    params = dict(nperseg=FFT, noverlap=FFT - HOP)
    spec = signal.stft(x, **params)[2] * (FFT / 2)
    spec = spec[:, :-1]
    spec[:, :3] = 0
    data = np.stack([spec.real, spec.imag], axis=1).reshape(1, 4, FFT // 2, 256)
    model = get_model()
    pred = model.run(None, {model.get_inputs()[0].name: data})[0][0]
    out = pred[::2] + 1j * pred[1::2]
    out = np.pad(out, ((0, 0), (0, 1), (0, 0)))
    return signal.istft(out / (FFT / 2), **params)[1] * 1.022


def chunks(raw, frames, high):
    # Retain context outside each window and crossfade adjacent estimates.
    overlap = 32 * HOP if high else 0
    fade = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    tail = None
    with raw.open("rb") as source:
        for pos in range(0, frames, STEP - overlap):
            start = max(0, pos - MARGIN)
            left = max(0, MARGIN - pos)
            source.seek(start * 8)
            data = np.fromfile(source, dtype="<f4", count=(SIZE - left) * 2).reshape(
                -1, 2
            )
            x = np.zeros((2, SIZE), np.float32)
            x[:, left : left + len(data)] = data.T
            count = min(STEP, frames - pos)
            y = separate(x)
            if high:
                y = 0.25 * y + 0.75 * separate(y) / 1.022
            y = y[:, MARGIN : MARGIN + count]
            if tail is not None:
                y[:, :overlap] = tail * (1 - fade) + y[:, :overlap] * fade
            last = pos + count == frames
            if overlap and not last:
                tail = y[:, -overlap:].copy()
                y = y[:, :-overlap]
            yield y.T
            if last:
                break


def ffmpeg(*args, timeout=180):
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-progress",
            "pipe:1",
            *map(str, args),
        ],
        stdout=subprocess.PIPE,
        check=True,
        timeout=timeout,
        text=True,
    )
    return max(
        [
            int(s.split("=")[1])
            for s in result.stdout.splitlines()
            if s.startswith("out_time_us=") and s[12:].isdigit()
        ]
        or [0]
    )


def source_args(path):
    return [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm,avi",
        "-i",
        path,
    ]


def codec(fmt):
    if fmt == "mp3":
        return [
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            "-compression_level",
            "0",
            "-ac",
            "2",
        ]
    if fmt == "m4a":
        return ["-c:a", "copy"]
    return ["-c:a", "pcm_s24le"]


def export(path, mode, fmt, high, job):
    output = path.with_name("result." + fmt)
    src = source_args(path)
    if mode == "original":
        duration = ffmpeg(
            *src, "-map", "0:a:0", "-t", "601", "-fs", "800M", *codec(fmt), output
        )
        if duration > 600000000 or output.stat().st_size >= 800 * 1024**2:
            raise ValueError("音轨超过 10 分钟或输出过大，请先剪短视频")
        if not duration:
            raise ValueError("没有检测到有效音频")
        return output
    raw = path.with_name("audio")
    sync = ["-af", "aresample=44100:async=1:first_pts=0"] if mode == "video" else []
    ffmpeg(
        *src,
        "-map",
        "0:a:0",
        "-t",
        "601",
        *sync,
        "-ac",
        "2",
        "-ar",
        RATE,
        "-f",
        "f32le",
        raw,
    )
    frames = raw.stat().st_size // 8
    if frames > RATE * 600:
        raise ValueError("音轨超过 10 分钟，请先剪短视频")
    if not frames:
        raise ValueError("没有检测到音频")
    job["stage"] = (
        "正在加载分离模型" if MODEL.exists() else "首次下载分离模型，约 67 MB"
    )
    get_model()
    job["stage"] = "正在分离人声"
    music = path.with_name("music")
    peak = 0.0
    with music.open("wb") as target:
        for samples in chunks(raw, frames, high):
            if job["cancel"]:
                raise ValueError("处理已取消")
            peak = max(peak, float(np.max(np.abs(samples))))
            target.write(samples.astype("<f4").tobytes())
            job["percent"] = round(95 * target.tell() / (frames * 8))
    job["stage"] = "正在导出"
    audio = ["-f", "f32le", "-ar", RATE, "-ac", "2", "-i", music]
    gain = ["-af", f"volume={0.98/peak}"] if peak > 0.98 else []
    if mode == "video":
        inputs = [
            *src,
            *audio,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *gain,
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-movflags",
            "+faststart",
        ]
        try:
            ffmpeg(*inputs, "-c:v", "copy", output)
        except subprocess.CalledProcessError:
            job["stage"] = "正在转换视频编码"
            ffmpeg(
                *inputs,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                output,
                timeout=1800,
            )
    else:
        ffmpeg(*audio, *gain, *codec(fmt), output)
    return output


jobs = {}


@app.route("/progress/<token>", methods=["GET", "DELETE"])
def progress(token):
    job = jobs.get(token)
    if not job:
        return {}, 404
    if request.method == "DELETE":
        job["cancel"] = True
    return job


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
    mode = request.args.get("mode", "music")
    fmt = "mp4" if mode == "video" else request.args.get("format", "wav")
    token = request.args.get("job", "")
    job = {"stage": "正在读取音轨", "percent": 0, "cancel": False}
    if token:
        jobs[token] = job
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
        video.save(path)
        if path.stat().st_size > LIMIT:
            return "视频超过 500 MB", 413
        if (
            mode not in ("original", "music", "video")
            or (mode != "video" and fmt not in ("wav", "mp3", "m4a"))
            or (mode != "original" and fmt == "m4a")
        ):
            return "不支持的处理模式或格式", 400
        output = export(
            path, mode, fmt, request.args.get("quality", "high") == "high", job
        )

        def read_result():
            with output.open("rb") as handle:
                while block := handle.read(256 * 1024):
                    yield block

        mime = {
            "wav": "audio/wav",
            "mp3": "audio/mpeg",
            "mp4": "video/mp4",
            "m4a": "audio/mp4",
        }
        response = Response(read_result(), mimetype=mime[fmt])
        response.headers.update(
            {"Cache-Control": "no-store", "X-Bytes": str(output.stat().st_size)}
        )
        response.call_on_close(tmp.cleanup)
        response.call_on_close(busy.release)
        streaming = True
        return response
    except ValueError as exc:
        return str(exc), 422
    except (subprocess.SubprocessError, OSError):
        if fmt == "m4a":
            return "原音轨无法直接封装为 M4A，请改选 WAV", 422
        if "模型" in job["stage"]:
            return "模型下载或加载失败，请检查网络后重试", 422
        return "读取失败，请检查视频是否完整且包含音轨", 422
    finally:
        jobs.pop(token, None)
        if not streaming:
            tmp.cleanup()
            busy.release()


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=3000)
