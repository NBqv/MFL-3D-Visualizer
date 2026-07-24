@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ========================================
echo MFL 3D Visualizer
echo ========================================
echo.

REM 检测 Blender 路径
set BLENDER=
if exist "C:\Program Files\Blender Foundation\Blender 4.4\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 4.4\blender.exe
if exist "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 4.3\blender.exe
if exist "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 4.2\blender.exe
if exist "C:\Program Files\Blender Foundation\Blender 4.1\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 4.1\blender.exe
if exist "C:\Program Files\Blender Foundation\Blender 4.0\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 4.0\blender.exe
if exist "C:\Program Files\Blender Foundation\Blender 3.6\blender.exe" set BLENDER=C:\Program Files\Blender Foundation\Blender 3.6\blender.exe
if exist "D:\Blender\blender.exe" set BLENDER=D:\Blender\blender.exe
if exist "D:\SteamLibrary\steamapps\common\Blender\blender.exe" set BLENDER=D:\SteamLibrary\steamapps\common\Blender\blender.exe
if exist "blender" set BLENDER=blender

if "%BLENDER%"=="" (
    echo [ERROR] 找不到 Blender!
    echo 请安装 Blender 或手动指定路径。
    echo.
    pause
    exit /b 1
)

echo Blender: %BLENDER%
echo.

REM 默认参数
set FILE=1
set QUALITY=preview

REM 用户可选输入
echo 选择数据文件 (1-6, 默认1):
echo   1 = v=0.1 m/s (最慢, 信号最强)
echo   2 = v=0.5 m/s
echo   3 = v=1.0 m/s
echo   4 = v=1.5 m/s
echo   5 = v=2.0 m/s
echo   6 = v=2.3 m/s (最快)
set /p FILE="输入编号 [1]: "
if "%FILE%"=="" set FILE=1

echo.
echo 渲染质量:
echo   1 = draft   (快, 低质量)
echo   2 = preview (默认)
echo   3 = final   (高质量)
echo   4 = ultra   (4K)
set /p Q="选择 [2]: "
if "%Q%"=="1" set QUALITY=draft
if "%Q%"=="2" set QUALITY=preview
if "%Q%"=="3" set QUALITY=final
if "%Q%"=="4" set QUALITY=ultra
if "%Q%"=="" set QUALITY=preview

echo.
echo ========================================
echo 运行中... (这可能需要几分钟)
echo ========================================
echo.

"%BLENDER%" --background --python mfl_3d/mfl_visualizer.py -- --file %FILE% --quality %QUALITY%

echo.
echo ========================================
echo 完成! 查看输出: mfl_3d\output\
echo ========================================
echo.
pause
