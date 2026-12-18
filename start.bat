@echo off
chcp 936 >nul
cd /d "%~dp0"

set "HOST=127.0.0.1"
set "PORT=8000"
set "URL=http://%HOST%:%PORT%"
set "CONDA_ENV=diet-planner"

echo ==================================================
echo   NutriPlan 饮食规划系统 - 本地启动脚本
echo ==================================================
echo [信息] 工作目录：%CD%
echo.

rem ---------- 1. 检测 8000 端口是否已被占用 ----------
set "BUSY="
for /f "delims=" %%L in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do set "BUSY=%%L"
if defined BUSY goto :port_busy

rem ---------- 2. 选择 Python：优先 conda 环境，其次环境内的 python.exe ----------
set "PY_CMD="
where conda >nul 2>nul
if errorlevel 1 goto :try_env_python
call conda run -n %CONDA_ENV% python -c "import sys" >nul 2>nul
if errorlevel 1 goto :try_env_python
set "PY_CMD=call conda run --no-capture-output -n %CONDA_ENV% python"
goto :launch

:try_env_python
set "ENV_PY=D:\Programfile\Anaconda3\envs\%CONDA_ENV%\python.exe"
if not exist "%ENV_PY%" set "ENV_PY=%USERPROFILE%\anaconda3\envs\%CONDA_ENV%\python.exe"
if not exist "%ENV_PY%" set "ENV_PY=%USERPROFILE%\miniconda3\envs\%CONDA_ENV%\python.exe"
if not exist "%ENV_PY%" goto :no_python
set "PY_CMD=%ENV_PY%"
goto :launch

:no_python
echo [错误] 未找到可用的 Python：conda 命令不可用，且环境 %CONDA_ENV% 内的 python.exe 不存在。
echo        请先准备环境：conda create -n %CONDA_ENV% python=3.10
echo        再安装依赖：  conda run -n %CONDA_ENV% pip install -r requirements.txt
echo.
pause
exit /b 1

:launch
echo [信息] 使用 Python：%PY_CMD%
echo [信息] 启动中，首次启动需要装载数据，请稍候几秒。
echo [信息] 访问地址：%URL%
echo [信息] 接口文档：%URL%/docs
echo [信息] 停止方式：在本窗口按 Ctrl+C，或直接关闭本窗口。
echo [信息] 提示：/health 就绪后会自动打开一次浏览器。
echo.

rem 后台等待 /health 可用（最多重试约 60 秒）后再打开浏览器。
rem 这里只写了一个 start，靠 curl 的重试完成等待，不含循环，保证浏览器只被打开一次。
start "" /b cmd /q /c "curl.exe -s -f -o NUL --retry 60 --retry-delay 1 --retry-connrefused %URL%/health && start %URL%"

rem 前台运行 uvicorn：按 Ctrl+C 或关闭窗口时随脚本一起结束，不留后台进程
%PY_CMD% -m uvicorn src.app.main:app --host %HOST% --port %PORT%

echo.
echo [信息] 服务已停止。
echo.
pause
exit /b 0

:port_busy
echo [错误] 端口 %PORT% 已被占用，服务无法启动。
echo        占用信息：%BUSY%
echo.
echo        处理办法一：结束占用该端口的进程
echo            netstat -ano ^| findstr ":%PORT%"
echo            taskkill /PID 进程号 /F
echo.
echo        处理办法二：换一个端口手动启动
echo            conda run --no-capture-output -n %CONDA_ENV% python -m uvicorn src.app.main:app --host %HOST% --port 8001
echo.
pause
exit /b 1
