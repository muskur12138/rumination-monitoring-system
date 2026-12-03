@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  打包 音频事件判定流水线系统 为 EXE
echo ============================================

echo [1/2] 安装 PyInstaller ...
build_env\Scripts\python.exe -m pip install --no-warn-script-location pyinstaller

echo [2/2] 打包（首次可能耗时较长，含 torch/ultralytics）...
build_env\Scripts\python.exe -m PyInstaller ^
  --noconfirm --clean --windowed ^
  --name LiuShuiXian ^
  --collect-all ultralytics ^
  --collect-all torch ^
  --collect-all torchvision ^
  --collect-all librosa ^
  --hidden-import cv2 ^
  --hidden-import numpy ^
  --hidden-import scipy ^
  --hidden-import soundfile ^
  --hidden-import sounddevice ^
  main.py

echo.
echo 打包完成。输出在 dist\LiuShuiXian\LiuShuiXian.exe
pause
