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
from scipy.ndimage import gaussian_filter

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


VOCAL_MODEL = ROOT / "vocals.onnx"
VOCAL_URL = URL.rsplit("/", 1)[0] + "/UVR-MDX-NET-Voc_FT.onnx"
VOCAL_SHA = "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"


@lru_cache(maxsize=2)
def get_model(vocals):
    path, url, digest = (
        (VOCAL_MODEL, VOCAL_URL, VOCAL_SHA) if vocals else (MODEL, URL, SHA)
    )
    if not path.exists():
        part = path.with_suffix(".part")
        print(f"下载 {path.name}…", flush=True)
        urllib.request.urlretrieve(url, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != digest:
            raise ValueError("模型校验失败，请重新下载")
        part.replace(path)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"请移除损坏的 {path.name} 并重启")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
    # Avoid keeping two models' scratch arenas resident between passes.
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def separate(x, vocals=False):
    # Both MDX networks expect 3072 bins but use different FFT sizes.
    fft, scale = (7680, 1.021) if vocals else (FFT, 1.022)
    params = dict(nperseg=fft, noverlap=fft - HOP)
    spec = signal.stft(x, **params)[2][:, :3072] * (fft / 2)
    spec[:, :3] = 0
    data = np.stack([spec.real, spec.imag], axis=1).reshape(1, 4, 3072, 256)
    model = get_model(vocals)
    pred = model.run(None, {model.get_inputs()[0].name: data})[0][0]
    out = pred[::2] + 1j * pred[1::2]
    out = np.pad(out, ((0, 0), (0, fft // 2 + 1 - 3072), (0, 0)))
    return signal.istft(out / (fft / 2), **params)[1] * scale


def clean(x, music, voice=None):
    """Suppress leakage while retaining the phase of the estimated accompaniment."""
    kw = dict(nperseg=2048, noverlap=1536)
    mix = signal.stft(x, **kw)[2]
    inst = signal.stft(music, **kw)[2]

    def rms(z):
        # Link channels and smooth power over nearby time/frequency bins.
        power = np.mean(np.abs(z) ** 2, axis=0)
        return np.sqrt(gaussian_filter(power, (1.3, 1.5)))

    kept = rms(inst)
    removed = rms(mix - inst)
    ratio = kept / (kept + removed + 1e-9)
    gain = np.minimum(1, ratio * 1.65) ** 1.3
    if voice is not None:
        v = signal.stft(voice, **kw)[2]
        speech = rms(v)
        confidence = speech / (rms(mix - v) + speech + 1e-9)
        gain = np.minimum(1, ratio * 1.45) ** 2 * (1 - 0.97 * confidence**1.3)

        # In speech-dominated frames reduce leakage between harmonics, without
        # ducking bass, high game cues or bins that both models keep.
        hz = np.fft.rfftfreq(2048, 1 / RATE)
        band = (hz >= 250) & (hz <= 4000)
        dominance = np.sqrt(
            np.sum(speech[band] ** 2, axis=0) / (np.sum(kept[band] ** 2, axis=0) + 1e-9)
        )
        strength = gaussian_filter(np.clip((dominance - 2) / 3, 0, 1), 3)
        weight = np.interp(hz, [80, 200, 4000, 6500], [0, 1, 1, 0]).astype(np.float32)
        gain *= 1 - 0.8 * weight[:, None] * strength * np.minimum(1, confidence * 2.5)

    # Do not synthesize energy where the source has none, even in fast mode.
    ceiling = np.minimum(1, np.abs(mix) / (np.abs(inst) + 1e-10))
    result = signal.istft(inst * gain * ceiling, **kw)[1]
    return result[:, : x.shape[-1]]


def preserve_effects(x, music, voice):
    """Use the original sound where there is little evidence of voice."""
    kw = dict(nperseg=2048, noverlap=1536)
    mix = signal.stft(x, **kw)[2]
    inst = signal.stft(music, **kw)[2]
    v = signal.stft(voice, **kw)[2]

    def power(z):
        return gaussian_filter(np.mean(np.abs(z) ** 2, axis=0), (1, 1))

    # Estimate speech confidence independently using each model.
    p_inst = power(inst)
    p_removed = power(mix - inst)
    p_voice = power(v)
    p_back = power(mix - v)
    first = p_removed / (p_inst + p_removed + 1e-12)
    second = p_voice / (p_voice + p_back + 1e-12)
    evidence = np.maximum(first, second)

    # Favor the original attack where both models still see background sound.
    energy = power(mix)
    prior = np.roll(energy, 3, axis=1)
    onset = np.clip((energy - 3 * prior) / (energy + 1e-10), 0, 1)
    onset[:, :3] = 0
    evidence *= 1 - 0.35 * onset * (1 - evidence)
    amount = np.clip((evidence - 0.015) / 0.34, 0, 1)
    amount = amount**2 * (3 - 2 * amount)
    # When a voice is present, use the complex background estimate.
    # Otherwise return to the untouched stereo mix.
    out = mix + amount * (inst - mix)
    out *= 1 - 0.94 * np.clip((first - 0.50) / 0.50, 0, 1) * np.clip(second * 1.5, 0, 1)
    out *= np.minimum(1, np.abs(mix) / (np.abs(out) + 1e-10))
    # Retain spatial cues when the voice estimate is centered. For panned
    # voices, leave the filtered side channel alone.
    side = (mix[0] - mix[1]) * 0.5
    side_power = power(side[None])
    side_voice = power(((v[0] - v[1]) * 0.5)[None])
    trust = np.clip(1 - 4 * side_voice / (side_power + 1e-12), 0, 1)
    correction = trust * (side - (out[0] - out[1]) * 0.5)
    out[0] += correction
    out[1] -= correction
    return signal.istft(out, **kw)[1][:, : x.shape[-1]]


def process_window(x, quality, job=None):
    def predict(data, label, vocals=False):
        if job is not None:
            if job["cancel"]:
                raise ValueError("处理已取消")
            job["stage"] = label
        return separate(data, vocals=vocals)

    music = predict(x, "正在分离人声")
    if quality == "classic":
        # Reproduce v2's two successive instrumental passes for comparison.
        return 0.25 * music + 0.75 * predict(music, "正在进行第二次分离") / 1.022
    if quality != "fast":
        # Odd-symmetric estimate cancels the MDX bias, including its response to silence.
        music = (music - predict(-x, "正在消除模型底噪")) * 0.5
    if quality == "game":
        return preserve_effects(x, music, predict(x, "正在保留游戏音效", True))
    voice = predict(x, "正在抑制重叠人声", True) if quality == "strong" else None
    return clean(x, music, voice)


def chunks(raw, frames, quality, job=None):
    # Retain context outside each window and crossfade adjacent estimates.
    overlap = (8 if quality == "fast" else 32) * HOP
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
            y = process_window(x, quality, job)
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


def export(path, mode, fmt, quality, job):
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
    get_model(False)
    if quality in ("strong", "game"):
        job["stage"] = (
            "正在加载人声模型" if VOCAL_MODEL.exists() else "首次下载人声模型，约 67 MB"
        )
        get_model(True)
    music = path.with_name("music")
    peak = 0.0
    with music.open("wb") as target:
        for samples in chunks(raw, frames, quality, job):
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
        quality = request.args.get("quality", "game" if mode == "video" else "high")
        if quality not in ("fast", "high", "strong", "game", "classic"):
            return "不支持的分离质量", 400
        output = export(path, mode, fmt, quality, job)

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
