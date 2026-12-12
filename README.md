# Stemflow

在中文网页选择或拖入一段视频，自动提取第一条音轨并分离伴奏。支持 WAV（44.1 kHz、16 位立体声）和 MP3（320 kbps），可试听、下载或取消处理。

## Windows 双击启动（Windows 10/11，Intel 或 AMD 64 位）

1. [下载项目 ZIP](https://github.com/inter6666/stemflow/archive/refs/heads/main.zip)，右键选择“全部解压”，建议解压到路径较短且可写的文件夹。
2. 打开解压后的文件夹，双击 **Start.cmd**（隐藏扩展名时显示为 Start）。首次会从 Python 官网、PyPI 和 GitHub 下载组件与模型，请保持联网并留出约 1 GB 空间。无需管理员权限。若提示缺少运行库，请安装[微软 Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)后重试。
3. 等浏览器自动打开，选择视频，处理完成后下载伴奏。若没有自动打开，复制黑色窗口中显示的 http://127.0.0.1 地址到浏览器。
4. 结束使用时关闭黑色窗口。下次直接双击同一个 Start.cmd。请保留整个文件夹，视频不会上传到 GitHub。

## 手动启动（已使用双击启动的用户可跳过）

建议使用 64 位 Python 3.12，在解压后的项目文件夹中运行以下命令。

```sh
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 请改用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

首次启动会从 [UVR 模型仓库](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) 下载约 67 MB 的 UVR-MDX-NET-Inst_HQ_3.onnx，校验 SHA-256 后缓存为 model.onnx。若下载失败，可手动下载同名模型并改名放在 app.py 旁边。imageio-ffmpeg 提供 FFmpeg。看到服务启动提示后，在浏览器打开 http://127.0.0.1:3000 。

## 使用边界

- 支持 MP4、MOV、M4V、WebM、MKV 和 AVI。每个文件最多 500 MiB，音轨不超过 10 分钟。一次处理一个文件，CPU 处理可能比视频时长更久。
- 视频上传到运行程序的机器。请求关闭后清理临时文件。取消时当前分段可能继续计算片刻。请在离开页面前下载结果。
- 使用 ONNX Runtime 在 CPU 上分段推理，保留片段两侧的上下文，再裁去边缘拼接。混响、和声及环境音可能残留，也可能损失部分乐器声音。
- 供个人使用。默认仅监听本机，无账户系统，源码下载端点仅打包指定项目文件。请勿将开发服务器直接暴露到公网。仅处理有权使用的素材，模型使用条件请查阅上游项目。

## 测试

运行 python -m unittest 测试上传错误和音频封装。运行服务后也可用以下命令测试实际模型。

```sh
curl -f -F video=@sample.mp4 http://127.0.0.1:3000/extract -o instrumental.wav
curl -f -F video=@sample.mp4 "http://127.0.0.1:3000/extract?format=mp3" -o instrumental.mp3
```
