@echo off
chcp 936 >nul
title Voice Changer RT (RVC v2) - local GPU
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

rem 控制台代码页 936：重定向到管道时也让 Python 用 GBK 输出（双击时无影响）
set PYTHONIOENCODING=gb18030

if "%~1"=="" goto MENU
set CHOICE=%~1
goto RUN

:MENU
echo ============================================================
echo   实时变声器 - 视频聊天变音 (RVC v2)
echo   全部在本地 GPU 上跑，不连任何云端 API
echo ============================================================
echo.
echo   [1] 启动变声器 (Voicemeeter 虚拟麦克风, 给聊天软件用)
echo   [2] 启动变声器 (系统默认麦克风 -^> 系统默认播放设备, 自己听用)
echo   [3] 启动变声器 (系统默认设备 + 低延迟: WASAPI + 150ms 块)
echo   [4] 选音色 / 变调 (存好之后 1/2/3 都用这个音色)
echo   [5] 通路自检 (Voicemeeter 接线)
echo   [6] 系统默认模式自检
echo   [7] 列出音频设备与音色模型
echo.
echo   模式 1: 聊天软件里麦克风选 "Voicemeeter Out B1"
echo   模式 2/3: 戴耳机, 外放会被麦克风拾回而啸叫
echo.
set /p CHOICE=请选择 [1-7]:

:RUN
rem 坑：set /p 读到的值可能带尾随空格（管道输入时尤其明显），
rem 直接 if "%CHOICE%"=="2" 会匹配失败 -> 必须先去掉空格
set "CHOICE=%CHOICE: =%"
if "%CHOICE%"=="1" goto RVC
if "%CHOICE%"=="2" goto RVC_DEFAULT
if "%CHOICE%"=="3" goto RVC_LOWLAT
if "%CHOICE%"=="4" goto PICKVOICE
if "%CHOICE%"=="5" goto SELFTEST
if "%CHOICE%"=="6" goto SELFTEST_DEFAULT
if "%CHOICE%"=="7" goto LISTDEV

echo 选择无效: "%CHOICE%"
pause
exit /b 1

:RVC
echo.
echo [RVC v2] 启动中... 首次加载模型约需 15~25 秒
echo.
echo   1. 等它出现「输出声道 = 8」再开始说话
echo   2. 聊天软件的麦克风选 "Voicemeeter Out B1"
echo   3. 按 Ctrl+C 停止
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --engine rvc --input "Web Camera" --output "Voicemeeter Input" --api 0 --block-ms 200 --gain 3.0
goto END

:RVC_DEFAULT
echo.
echo [RVC v2 / 默认设备模式] 启动中... 首次加载模型约需 15~25 秒
echo.
echo   输入 = 系统默认麦克风, 输出 = 系统默认播放设备
echo   1. 戴耳机 (外放会被麦克风拾回, 啸叫)
echo   2. 等它出现「输出声道 = 2」再开始说话
echo   3. 按 Ctrl+C 停止
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --engine rvc --input default --output default --block-ms 200
goto END

:RVC_LOWLAT
echo.
echo [RVC v2 / 低延迟模式] WASAPI 直出 + 150ms 块 + 0.1s 上下文
echo 启动中... 首次加载模型约需 15~25 秒
echo.
echo   端点延迟: MME 约 192ms -> WASAPI 约 7ms
echo   1. 戴耳机 (外放会被麦克风拾回, 啸叫)
echo   2. 等它出现「输出声道 = 2」再开始说话
echo   3. 按 Ctrl+C 停止
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --engine rvc --input default --output default --api 2 --block-ms 150 --ctx 0.1
goto END

:PICKVOICE
echo.
"%PY%" "%~dp0scripts\pick_voice.py"
goto END

:SELFTEST
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --selftest --api 0
goto END

:SELFTEST_DEFAULT
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --selftest --input default --output default
goto END

:LISTDEV
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --list-devices
echo.
"%PY%" "%~dp0scripts\voice_changer_rt.py" --list-models
goto END

:END
echo.
echo 运行结束。
pause
