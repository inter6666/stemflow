@echo off
setlocal
chcp 65001 >nul
title Stemflow
pushd "%~dp0" || exit /b 1
if not exist "app.py" goto missing
if not exist "windows_start.py" goto missing
echo Stemflow - 首次启动会联网下载组件和模型，请保持窗口打开。
if exist ".runtime\ready.txt" goto launch
echo [1/3] 下载并校验 Python 运行环境...
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile 'runtime.zip'; if ((Get-FileHash -Algorithm SHA256 -LiteralPath 'runtime.zip').Hash -ne '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3') {throw 'Python checksum mismatch'}; Expand-Archive -LiteralPath 'runtime.zip' -DestinationPath '.runtime' -Force; Set-Content -LiteralPath '.runtime\python312._pth' -Encoding Ascii -Value @('python312.zip','.','packages','..','import site'); Remove-Item -LiteralPath 'runtime.zip'; Set-Content -LiteralPath '.runtime\ready.txt' -Value '3.12.10'"
if errorlevel 1 goto fail
:launch
".runtime\python.exe" -X utf8 windows_start.py
if errorlevel 1 goto fail
popd
exit /b 0
:missing
echo 请先右键点击 ZIP 压缩包，选择“全部解压”，再从解压后的文件夹打开 Start.cmd。
pause
exit /b 1
:fail
echo 启动失败。请检查网络和文件夹写入权限，或将上方错误截图发给我。
pause
exit /b 1
