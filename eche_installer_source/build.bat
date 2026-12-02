@echo off
setlocal EnableDelayedExpansion
title Eche Installer - Build
REM Always use:  python.exe -m PyInstaller
REM Never call pyinstaller.exe directly â€” Windows launcher stubs break when the
REM venv folder is renamed (they hardcode the old python path).

set "SCRIPT_DIR=%~dp0"
set "WORKSPACE=%SCRIPT_DIR%.."
set "OUT_EXE=%SCRIPT_DIR%dist\Eche-Installer.exe"
set "SPEC=%SCRIPT_DIR%build.spec"

echo.
echo  ========================================
echo   ECHE INSTALLER - BUILD
echo  ========================================
echo.

REM --- Find Python (prefer eche_source\.venv) ---
set "PY="
if exist "%WORKSPACE%\eche_source\.venv\Scripts\python.exe" (
  set "PY=%WORKSPACE%\eche_source\.venv\Scripts\python.exe"
  echo [INFO] Python: eche_source\.venv
) else if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
  set "PY=%SCRIPT_DIR%.venv\Scripts\python.exe"
  echo [INFO] Python: eche_installer\.venv
) else (
  where python >nul 2>&1
  if !errorlevel!==0 (
    set "PY=python"
    echo [INFO] Python: system PATH
  )
)

if not defined PY (
  echo [FATAL] No Python found.
  echo   1. Open eche_source
  echo   2. python -m venv .venv
  echo   3. .venv\Scripts\pip install -r requirements.txt
  echo   4. .venv\Scripts\pip install pyinstaller PySide6-Essentials
  pause
  exit /b 1
)

echo [INFO] Using: %PY%

REM --- Ensure PyInstaller is importable (do NOT use pyinstaller.exe) ---
"%PY%" -c "import PyInstaller" 2>nul
if errorlevel 1 (
  echo [INFO] Installing pinned PyInstaller into this Python...
  "%PY%" -m pip install -q --require-hashes -r "%WORKSPACE%\eche_source\requirements.txt"
  if errorlevel 1 (
    echo [FATAL] Could not install PyInstaller
    pause
    exit /b 1
  )
)

REM --- Ensure PySide6 for the installer GUI freeze ---
"%PY%" -c "import PySide6" 2>nul
if errorlevel 1 (
  echo [INFO] Installing pinned PySide6...
  "%PY%" -m pip install -q --require-hashes -r "%WORKSPACE%\eche_source\requirements.txt"
)

if not exist "%SPEC%" (
  echo [FATAL] Missing build.spec
  pause
  exit /b 1
)

if exist "%SCRIPT_DIR%build" (
  echo [CLEAN] old build\
  rmdir /s /q "%SCRIPT_DIR%build"
)
if exist "%SCRIPT_DIR%dist" (
  echo [CLEAN] old dist\
  rmdir /s /q "%SCRIPT_DIR%dist"
)

echo.
echo [BUILD] python -m PyInstaller ...
pushd "%SCRIPT_DIR%"
"%PY%" -m PyInstaller --noconfirm --clean build.spec
set "ERR=!errorlevel!"
popd
if not "!ERR!"=="0" (
  echo.
  echo [FAIL] PyInstaller failed with error !ERR!
  pause
  exit /b !ERR!
)

if not exist "%OUT_EXE%" (
  echo [FAIL] Expected output missing: %OUT_EXE%
  pause
  exit /b 1
)

for %%A in ("%OUT_EXE%") do set SIZE=%%~zA
set /a SIZE_MB=%SIZE% / 1024 / 1024

if not exist "%SCRIPT_DIR%final" mkdir "%SCRIPT_DIR%final"
copy /y "%OUT_EXE%" "%SCRIPT_DIR%final\Eche-Installer.exe" >nul
echo 2.2.0 > "%SCRIPT_DIR%final\VERSION"
echo Eche Installer - run Eche-Installer.exe > "%SCRIPT_DIR%final\README.txt"

echo.
echo  ========================================
echo   BUILD SUCCESS
echo  ========================================
echo   %OUT_EXE%
echo   Size: ~%SIZE_MB% MB
echo   Also: final\Eche-Installer.exe
echo.
echo   Next: double-click install.bat  (or the exe above)
echo.
pause
endlocal
