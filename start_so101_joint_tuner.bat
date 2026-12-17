@echo off
setlocal
chcp 65001 >nul
title SO-101 J2-J5 Manual Joint Tuner

set "LEROBOT_PYTHON=C:\Users\ted88\miniconda3\envs\lerobotrl\python.exe"
set "PYTHONPATH=C:\lerobotrl_pi05\src"
set "PYTHONUTF8=1"

cd /d "C:\PlayBall\rebot-b601-pingpong"
"%LEROBOT_PYTHON%" "real\so101_joint_tuner_gui.py"

echo.
echo The joint tuner has exited.
pause
