@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 音频事件判定流水线系统 ...
build_env\Scripts\python.exe main.py
if errorlevel 1 pause
