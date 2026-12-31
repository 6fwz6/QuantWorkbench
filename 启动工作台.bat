@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title QuantWorkbench

if exist "runtime\python.exe" goto :portable

where py >nul 2>&1
if errorlevel 1 (
    set "FAILURE=未检测到 Python Launcher。请先安装 Python 3.12 x64，再重新运行本启动器。"
    goto :failed
)

py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
if errorlevel 1 (
    set "FAILURE=未检测到 Python 3.12。请先安装 Python 3.12 x64，再重新运行本启动器。"
    goto :failed
)

if not exist ".venv\Scripts\python.exe" (
    echo 正在创建本地 Python 环境...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        set "FAILURE=创建 Python 环境失败。请检查目录权限和磁盘空间。"
        goto :failed
    )
)

echo 正在检查并安装锁定的依赖，首次运行需要联网...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary=:all: --no-binary=jsonpath --require-hashes -r requirements-win-py312.lock
if errorlevel 1 (
    set "FAILURE=依赖安装失败。请检查网络、包索引和磁盘空间，然后重新运行本启动器。"
    goto :failed
)

".venv\Scripts\python.exe" -m pip check
if errorlevel 1 (
    set "FAILURE=Python 依赖检查失败。请查看上方错误信息。"
    goto :failed
)

set "PYTHON=.venv\Scripts\python.exe"
goto :launch

:portable
set "PYTHON=runtime\python.exe"

:launch
echo 正在启动 QuantWorkbench。关闭此窗口或按 Ctrl+C 可停止服务。
"%PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 (
    set "FAILURE=工作台启动失败。请查看上方错误信息。"
    goto :failed
)
exit /b 0

:failed
echo.
echo [错误] %FAILURE%
echo 请查看 README.md 中的“故障与恢复”说明。
pause
exit /b 1
