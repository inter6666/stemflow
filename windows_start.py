"""Start the application in a self-contained Windows Python environment."""

import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys
import urllib.request
import webbrowser
import zipfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
PIP_URL = "https://files.pythonhosted.org/packages/29/a2/d40fb2460e883eca5199c62cfc2463fd261f760556ae6290f88488c362c0/pip-25.1.1-py3-none-any.whl"
PIP_HASH = "2913a38a2abf4ea6b64ab507bd9e967f3b53dc1ede74b01b0931e1ce548751af"


def prepare():
    for dll in ("msvcp140.dll", "msvcp140_1.dll"):
        try:
            ctypes.WinDLL(dll)
        except OSError:
            print("缺少 Microsoft Visual C++ x64 运行库。请从微软官网安装后重新启动：")
            print("https://aka.ms/vs/17/release/vc_redist.x64.exe")
            raise SystemExit(1)
    requirements = ROOT / "requirements.txt"
    marker = RUNTIME / "installed.txt"
    version = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if marker.exists() and marker.read_text() == version:
        return
    print("[2/3] 安装音频处理组件…", flush=True)
    wheel = RUNTIME / "pip.whl"
    urllib.request.urlretrieve(PIP_URL, wheel)
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != PIP_HASH:
        raise ValueError("pip 校验失败，请重试")
    with zipfile.ZipFile(wheel) as package:
        package.extractall(RUNTIME)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "install",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--upgrade",
            "--target",
            str(RUNTIME / "packages"),
            "-r",
            str(requirements),
        ],
        check=True,
    )
    marker.write_text(version)
    # Restart so embedded Python can discover the newly created packages folder.
    return subprocess.call(
        [sys.executable, "-X", "utf8", str(Path(__file__).resolve())]
    )


def serve():
    import app
    from werkzeug.serving import make_server

    print("[3/3] 正在加载模型，首次需要下载约 67 MB…", flush=True)
    app.model = app.load_model()
    with make_server("127.0.0.1", 0, app.app, threaded=True) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"已启动。如浏览器未自动打开，请访问 {url}", flush=True)
        print("使用期间请保持此窗口打开。关闭窗口即可停止服务。", flush=True)
        webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    result = prepare()
    if result is not None:
        sys.exit(result)
    serve()
