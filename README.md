# Stemflow

先选模式，再选择或拖入视频。默认提取第一条音轨的全部声音。

| 模式 | 适用场景 | 下载格式 |
|---|---|---|
| 提取原声 | 保留歌声、对白和音乐，无需下载 AI 模型 | WAV、MP3、M4A |
| 提取伴奏 | 尽量去掉人声，只保存音乐 | WAV、MP3 |
| 视频去人声 | 保留画面，默认优先保留游戏音效 | MP4 |

原视频使用 AAC 时，推荐 M4A 直接复制音轨，无需再次压缩。若封装失败可改用 24 位 WAV。原声 WAV 保留原采样率，伴奏 WAV 为 44.1 kHz 立体声。MP3 使用 320 kbps。转码无法恢复原文件已丢失的细节。

## 去人声时如何选择

| 分离质量 | 用途 | 处理方式 |
|---|---|---|
| 游戏音效优先（视频默认） | 游戏录屏、带有提示音和脚步声的视频 | 两个模型共同判断哪些声音可以保留，保护瞬态和左右声道差异。多人重叠时可能多留一些对白 |
| 第二版原效果 | 对比旧版音色 | 复用第二版两次连续分离和混合比例，可能重新出现旧版底噪 |
| 高质量 · 降底噪（伴奏默认） | 兼顾音乐和音效 | 同一段音频正反相各推理一次，抵消模型产生的固定底噪 |
| 多人声强力去除 · 双模型 | 优先减少对白，接受音效损失 | 额外用 Voc_FT 估计人声，在人声占比高的时频区域加强抑制，处理更慢 |
| 快速 | 先检查大致效果 | 单次推理，保留频谱限制和片段交叉淡化 |

建议始终从原视频重新处理。视频处理完成后，点「对比原片」可在同一时间点预览原视频，再点「返回处理版」切回。下载按钮始终保存处理版。此功能需要浏览器支持播放两份视频。原片本身的底噪、混响或经过变声处理的对白仍可能保留。正反相降噪思路参考 [python-audio-separator 的 MDX 实现](https://github.com/nomadkaraoke/python-audio-separator/blob/main/audio_separator/separator/architectures/mdx_separator.py)。

视频优先复制原画面，封装失败时再转换为 H.264，音频使用 AAC。仅保留第一条视频流和处理后的音轨，字幕和其他音轨不会导出。浏览器无法播放时可下载到本地播放器打开。

## Windows 双击启动（Windows 10/11，Intel 或 AMD 64 位）

1. [下载项目 ZIP](https://github.com/inter6666/stemflow/archive/refs/heads/main.zip)，右键选择“全部解压”，建议解压到路径较短且可写的文件夹。
2. 打开解压后的文件夹，双击 **Start.cmd**（隐藏扩展名时显示为 Start）。首次会从 Python 官网、PyPI 和 GitHub 下载组件与模型，请保持联网并留出约 3 GB 空间。无需管理员权限。若提示缺少运行库，请安装[微软 Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)后重试。
3. 等浏览器自动打开，先选模式和格式，再选择视频，完成后下载音频或视频。若没有自动打开，复制黑色窗口中显示的 http://127.0.0.1 地址到浏览器。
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

首次使用去人声功能时会从 [UVR 模型仓库](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) 下载约 67 MB 的 UVR-MDX-NET-Inst_HQ_3.onnx，校验 SHA-256 后缓存为 model.onnx。首次使用游戏音效优先或多人声强力去除时，还会从同一仓库下载约 67 MB 的 UVR-MDX-NET-Voc_FT.onnx 并校验，缓存为 vocals.onnx。若自动下载失败，可手动下载相应模型并改成对应缓存文件名，放在 app.py 旁边。imageio-ffmpeg 提供 FFmpeg。看到服务启动提示后，在浏览器打开 http://127.0.0.1:3000 。

## 使用边界

- 支持 MP4、MOV、M4V、WebM、MKV 和 AVI。每个文件最多 500 MiB，音轨不超过 10 分钟。一次处理一个文件，CPU 处理可能比视频时长更久。
- 视频上传到运行程序的机器。请求关闭后清理临时文件。取消时当前分段可能继续计算片刻。请在离开页面前下载结果。
- 使用 ONNX Runtime 在 CPU 上分段推理，保留片段两侧的上下文，再裁去边缘拼接。混响、和声及环境音可能残留，也可能损失部分乐器声音。
- 供个人使用。默认仅监听本机，无账户系统，源码下载端点仅打包指定项目文件。请勿将开发服务器直接暴露到公网。仅处理有权使用的素材，模型使用条件请查阅上游项目。

## 测试

运行 python -m unittest 测试静音、极性抵消、模拟人声、分段拼接和导出。运行服务后也可用以下命令测试实际模型。

```sh
curl -f -F video=@sample.mp4 http://127.0.0.1:3000/extract -o instrumental.wav
curl -f -F video=@sample.mp4 "http://127.0.0.1:3000/extract?format=mp3" -o instrumental.mp3
curl -f -F video=@sample.mp4 "http://127.0.0.1:3000/extract?mode=video&quality=strong" -o processed.mp4
```
