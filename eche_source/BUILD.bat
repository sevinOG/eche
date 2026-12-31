@echo off
setlocal EnableDelayedExpansion
title Eche - Build portable app
REM Source tree -> portable ../eche/ (onedir: Eche.exe + _internal)
REM Always: python -m PyInstaller  (never pyinstaller.exe)

set "SCRIPT_DIR=%~dp0"
REM If this bat was copied into portable eche\, jump to real source tree
if exist "%SCRIPT_DIR%install.json" if exist "%SCRIPT_DIR%..\eche_source\BUILD.bat" (
  if not exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
    echo [INFO] This BUILD.bat is inside portable eche\ - redirecting to eche_source\
    call "%SCRIPT_DIR%..\eche_source\BUILD.bat" %*
    exit /b !errorlevel!
  )
)
if /I "%~nx0"=="BUILD.bat" if exist "%SCRIPT_DIR%..\eche_source\BUILD.bat" (
  if not exist "%SCRIPT_DIR%.venv\Scripts\python.exe" if exist "%SCRIPT_DIR%..\eche_source\.venv\Scripts\python.exe" (
    if not exist "%SCRIPT_DIR%build_exe.spec" (
      echo [INFO] Redirecting build to sibling eche_source\
      call "%SCRIPT_DIR%..\eche_source\BUILD.bat" %*
      exit /b !errorlevel!
    )
  )
)

set "WORKSPACE=%SCRIPT_DIR%.."
set "PORTABLE=%WORKSPACE%\eche"
set "PY=%SCRIPT_DIR%.venv\Scripts\python.exe"
if not exist "%PY%" if exist "%SCRIPT_DIR%..\eche_source\.venv\Scripts\python.exe" (
  set "PY=%SCRIPT_DIR%..\eche_source\.venv\Scripts\python.exe"
)
set "BUILD_OUT=%SCRIPT_DIR%dist\Eche"
set "LOG=%SCRIPT_DIR%build_pyinstaller.log"
set "NOPAUSE=%ECHE_NO_PAUSE%"
set "PUBLISH_FAILED="

echo.
echo  ========================================
echo   ECHE SOURCE -^> PORTABLE APP
echo  ========================================
echo   From: %SCRIPT_DIR%
echo   To:   %PORTABLE%
echo   Python: %PY%
echo   Log:  %LOG%
echo.

if not exist "%SCRIPT_DIR%build_exe.spec" (
  echo [FATAL] Not a source tree - missing build_exe.spec
  echo   Run BUILD.bat from eche_source\  ^(not from portable eche\^)
  if not defined NOPAUSE pause
  exit /b 1
)
if not exist "%SCRIPT_DIR%eche_app.py" (
  echo [FATAL] Missing eche_app.py - wrong folder?
  if not defined NOPAUSE pause
  exit /b 1
)
if not exist "%SCRIPT_DIR%rthook_eche.py" (
  echo [FATAL] Missing rthook_eche.py
  if not defined NOPAUSE pause
  exit /b 1
)

if not exist "%PY%" (
  echo [FATAL] Missing virtualenv at:
  echo   %SCRIPT_DIR%.venv\Scripts\python.exe
  echo.
  echo   Run SETUP_AND_BUILD.bat first, or:
  echo     python -m venv .venv
  echo     .venv\Scripts\pip install -r requirements.txt
  echo     BUILD.bat
  if not defined NOPAUSE pause
  exit /b 1
)

echo [1/5] Dependencies...
"%PY%" -m pip install -q --require-hashes -r "%SCRIPT_DIR%requirements.txt"
if errorlevel 1 (
  echo [FATAL] Pinned dependency install failed.
  echo        requirements.txt lists exact files. A newer release is refused.
  if not defined NOPAUSE pause
  exit /b 1
)
"%PY%" -c "import PyInstaller; print('PyInstaller', PyInstaller.__version__)" 2>nul
if errorlevel 1 (
  echo [FATAL] PyInstaller still not importable after install.
  if not defined NOPAUSE pause
  exit /b 1
)
"%PY%" -c "import PySide6" 2>nul
if errorlevel 1 (
  echo [FATAL] PySide6 missing - pip install -r requirements.txt failed or incomplete.
  if not defined NOPAUSE pause
  exit /b 1
)

echo [1a/5] Optional: local speech-to-text for watch_video ^(faster-whisper^)...
REM Optional and hash-pinned like requirements.txt. A failure here never stops
REM the build: watch_video then works without audio and says so.
if /I "%ECHE_SKIP_WHISPER%"=="1" (
  echo        skipped ^(ECHE_SKIP_WHISPER=1^)
) else if exist "%SCRIPT_DIR%requirements-whisper.txt" (
  "%PY%" -m pip install -q --require-hashes -r "%SCRIPT_DIR%requirements-whisper.txt"
  if errorlevel 1 (
    echo [WARN] faster-whisper did not install. The build will continue.
    echo        watch_video will describe videos without transcribing their sound.
  )
)

echo [1a2/5] Optional: Discord voice-chat receive and TTS helpers...
if /I "%ECHE_SKIP_VOICE%"=="1" (
  echo        skipped ^(ECHE_SKIP_VOICE=1^)
) else if exist "%SCRIPT_DIR%requirements-voice.txt" (
  "%PY%" -m pip install -q --no-deps --require-hashes -r "%SCRIPT_DIR%requirements-voice.txt"
  if errorlevel 1 (
    echo [WARN] voice-chat optional packages did not install. The build will continue.
  )
)

REM Runtime folders are gitignored - create them so PyInstaller datas= do not fail
for %%D in (context cookies logs memories) do (
  if not exist "%SCRIPT_DIR%%%D" mkdir "%SCRIPT_DIR%%%D"
  if not exist "%SCRIPT_DIR%%%D\.gitkeep" type nul > "%SCRIPT_DIR%%%D\.gitkeep"
)

echo [1b/5] Staging standalone ffmpeg.exe for ?play...
pushd "%SCRIPT_DIR%"
set "PYTHONPATH=%CD%"
"%PY%" -c "import sys; from core.ffmpeg_fetch import ensure_ffmpeg; p = ensure_ffmpeg(sys.argv[1], log=print); print(p or 'FAILED'); raise SystemExit(0 if p else 1)" "%CD%"
set "FFERR=!errorlevel!"
popd
if not "!FFERR!"=="0" (
  echo [WARN] Could not stage ffmpeg.exe. The build will continue.
  echo        ?play downloads it on first use if this PC is online.
  echo        Or install https://ffmpeg.org and rebuild.
)

echo [2/5] Freezing with: python -m PyInstaller
echo        Full log: %LOG%
echo        ^(this can take several minutes - output streams below^)
pushd "%SCRIPT_DIR%"
if exist "%LOG%" del /f /q "%LOG%" >nul 2>&1
REM Stream to console + log (PowerShell Tee-Object). Fall back to log-only.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Continue'; & '%PY:\=\\%' -u -m PyInstaller --noconfirm --clean build_exe.spec 2>&1 | Tee-Object -FilePath '%LOG:\=\\%'; $code = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }; exit $code"
set "ERR=!errorlevel!"
if not exist "%LOG%" (
  echo [WARN] Tee failed - retrying PyInstaller with log only...
  "%PY%" -u -m PyInstaller --noconfirm --clean build_exe.spec > "%LOG%" 2>&1
  set "ERR=!errorlevel!"
)
popd

if not "!ERR!"=="0" (
  echo.
  echo [FATAL] PyInstaller failed ^(exit !ERR!^)
  echo -------- last 40 lines of log --------
  powershell -NoProfile -Command "Get-Content -LiteralPath '%LOG%' -Tail 40 -ErrorAction SilentlyContinue"
  echo ----------------------------------------
  echo Full log saved: %LOG%
  echo Common fixes:
  echo   - Close any running Eche.exe / antivirus lock
  echo   - Delete build\ and dist\ then re-run
  echo   - Use Python 3.11 or 3.12 ^(not store-only sandbox^)
  echo   - Set ECHE_DEBUG=1 is unrelated; re-run SETUP_AND_BUILD.bat
  if not defined NOPAUSE pause
  exit /b !ERR!
)

if not exist "%BUILD_OUT%\Eche.exe" (
  echo [FATAL] PyInstaller reported success but missing:
  echo   %BUILD_OUT%\Eche.exe
  echo -------- last 40 lines of log --------
  powershell -NoProfile -Command "Get-Content -LiteralPath '%LOG%' -Tail 40 -ErrorAction SilentlyContinue"
  echo Full log: %LOG%
  if not defined NOPAUSE pause
  exit /b 1
)
echo [OK] Freeze: %BUILD_OUT%\Eche.exe

REM Keep ffmpeg.exe beside the exe and inside _internal. find_ffmpeg checks both.
if exist "%SCRIPT_DIR%ffmpeg.exe" (
  if not exist "%BUILD_OUT%\_internal" mkdir "%BUILD_OUT%\_internal"
  copy /y "%SCRIPT_DIR%ffmpeg.exe" "%BUILD_OUT%\_internal\ffmpeg.exe" >nul
  copy /y "%SCRIPT_DIR%ffmpeg.exe" "%BUILD_OUT%\ffmpeg.exe" >nul
  echo [OK] ffmpeg.exe is in the portable app
) else (
  echo [WARN] Portable app has no ffmpeg.exe yet. ?play will download it on first use.
)

REM Stage brand icons next to onedir exe as well as under assets/
if exist "%SCRIPT_DIR%assets\icon.png" (
  if not exist "%BUILD_OUT%\assets" mkdir "%BUILD_OUT%\assets"
  copy /y "%SCRIPT_DIR%assets\icon.png" "%BUILD_OUT%\assets\icon.png" >nul
  copy /y "%SCRIPT_DIR%assets\icon.png" "%BUILD_OUT%\icon.png" >nul
  if exist "%BUILD_OUT%\_internal" (
    if not exist "%BUILD_OUT%\_internal\assets" mkdir "%BUILD_OUT%\_internal\assets"
    copy /y "%SCRIPT_DIR%assets\icon.png" "%BUILD_OUT%\_internal\assets\icon.png" >nul
  )
)
if exist "%SCRIPT_DIR%assets\icon.ico" (
  if not exist "%BUILD_OUT%\assets" mkdir "%BUILD_OUT%\assets"
  copy /y "%SCRIPT_DIR%assets\icon.ico" "%BUILD_OUT%\assets\icon.ico" >nul
  copy /y "%SCRIPT_DIR%assets\icon.ico" "%BUILD_OUT%\icon.ico" >nul
  if exist "%BUILD_OUT%\_internal" (
    if not exist "%BUILD_OUT%\_internal\assets" mkdir "%BUILD_OUT%\_internal\assets"
    copy /y "%SCRIPT_DIR%assets\icon.ico" "%BUILD_OUT%\_internal\assets\icon.ico" >nul
  )
)

echo [3/5] Scrubbing source leftovers from portable tree...
if not exist "%PORTABLE%" (
  mkdir "%PORTABLE%" 2>nul
)
if not exist "%PORTABLE%" (
  echo [WARN] Cannot create %PORTABLE% - will use dist\Eche only
  set "PORTABLE="
)

if defined PORTABLE (
  for %%N in (
    cogs core gui dist build __pycache__ .venv
    BUILD.bat package_portable.bat build_exe.spec eche_app.py
    rthook_eche.py requirements.txt README.md Uninstall.exe
    __init__.py .eche_install_manifest.json .eche_launch_path
  ) do (
    if exist "%PORTABLE%\%%N" (
      rmdir /s /q "%PORTABLE%\%%N" 2>nul
      del /f /q "%PORTABLE%\%%N" 2>nul
    )
  )

  echo [4/5] Publishing freeze -^> portable ^(Eche.exe + _internal^)...
  REM The old Eche.exe and _internal are renamed aside, not deleted, so a failed
  REM copy can put them back. Live 2026-11-30: rmdir ran first, an orphaned
  REM llama-server still had MSVCP140/VCRUNTIME140 from _internal loaded, and
  REM robocopy's default retries ^(1,000,000 x 30 s^) left a gutted install.
  REM Never rmdir the live _internal, and never use /XD here: a bare /XD config
  REM or /XD logs also skips _internal\config and _internal\logs (the packaged
  REM summarizer_prompt.txt, admin_tools.md, audit.jsonl, .gitkeep files).
  set "PUBLISH_FAILED="
  REM An earlier update that could not put the old install back left only .old.
  if not exist "%PORTABLE%\_internal" if exist "%PORTABLE%\_internal.old" ren "%PORTABLE%\_internal.old" "_internal" 2>nul
  if not exist "%PORTABLE%\Eche.exe" if exist "%PORTABLE%\Eche.exe.old" ren "%PORTABLE%\Eche.exe.old" "Eche.exe" 2>nul
  if exist "%PORTABLE%\_internal.old" rmdir /s /q "%PORTABLE%\_internal.old" 2>nul
  if exist "%PORTABLE%\Eche.exe.old" del /f /q "%PORTABLE%\Eche.exe.old" 2>nul
  if exist "%PORTABLE%\_internal" (
    REM Stops llama-servers that loaded DLLs from this _internal ^(Eche started them^).
    REM Any other program holding a file there is named and the publish refuses.
    pushd "%SCRIPT_DIR%"
    "%PY%" -m core.runtime.proc_guard "%PORTABLE%"
    set "LOCKRC=!errorlevel!"
    popd
    if not "!LOCKRC!"=="0" set "PUBLISH_FAILED=locked"
  )
  if not defined PUBLISH_FAILED if exist "%PORTABLE%\_internal.old" set "PUBLISH_FAILED=stale"
  if not defined PUBLISH_FAILED if exist "%PORTABLE%\_internal" (
    ren "%PORTABLE%\_internal" "_internal.old" 2>nul
    if exist "%PORTABLE%\_internal" set "PUBLISH_FAILED=locked"
  )
  if not defined PUBLISH_FAILED if exist "%PORTABLE%\Eche.exe" (
    ren "%PORTABLE%\Eche.exe" "Eche.exe.old" 2>nul
    if exist "%PORTABLE%\Eche.exe" set "PUBLISH_FAILED=exe"
  )
  if not defined PUBLISH_FAILED (
    robocopy "%BUILD_OUT%" "%PORTABLE%" /E /R:3 /W:2 /NFL /NDL /NJH /NJS /nc /ns /np /XF Uninstall.exe
    set "RC=!errorlevel!"
    if !RC! GEQ 8 set "PUBLISH_FAILED=copy"
  )
  if "!PUBLISH_FAILED!"=="copy" (
    REM Only the half-copied new _internal is removed, and only to put the old one back.
    if exist "%PORTABLE%\_internal.old" (
      if exist "%PORTABLE%\_internal" rmdir /s /q "%PORTABLE%\_internal" 2>nul
      if not exist "%PORTABLE%\_internal" ren "%PORTABLE%\_internal.old" "_internal" 2>nul
      if exist "%PORTABLE%\_internal.old" echo [FATAL] Could not put the previous _internal back. It is in %PORTABLE%\_internal.old; the next update restores it.
    )
    if exist "%PORTABLE%\Eche.exe.old" (
      if exist "%PORTABLE%\Eche.exe" del /f /q "%PORTABLE%\Eche.exe" 2>nul
      if not exist "%PORTABLE%\Eche.exe" ren "%PORTABLE%\Eche.exe.old" "Eche.exe" 2>nul
    )
  )
  if "!PUBLISH_FAILED!"=="exe" (
    if exist "%PORTABLE%\_internal.old" if not exist "%PORTABLE%\_internal" ren "%PORTABLE%\_internal.old" "_internal" 2>nul
  )
  if defined PUBLISH_FAILED (
    if "!PUBLISH_FAILED!"=="locked" echo [FATAL] Files in %PORTABLE%\_internal are in use. The current install was not changed.
    if "!PUBLISH_FAILED!"=="stale" echo [FATAL] Could not remove %PORTABLE%\_internal.old from an earlier update. Close Eche and any llama-server, then retry.
    if "!PUBLISH_FAILED!"=="exe" echo [FATAL] Could not move the old Eche.exe aside - is it running? The current install was put back.
    if "!PUBLISH_FAILED!"=="copy" echo [FATAL] robocopy exit !RC! - the new build was not published. The previous install was put back.
    echo        The new build is still at: %BUILD_OUT%\Eche.exe
  ) else (
    REM Packaged files under _internal\config and _internal\logs must arrive too.
    for %%F in (config\summarizer_prompt.txt config\admin_tools.md) do (
      if exist "%BUILD_OUT%\_internal\%%F" if not exist "%PORTABLE%\_internal\%%F" echo [WARN] Packaged file missing after publish: _internal\%%F
    )
    if exist "%PORTABLE%\_internal.old" rmdir /s /q "%PORTABLE%\_internal.old" 2>nul
    if exist "%PORTABLE%\_internal.old" echo [WARN] Could not remove _internal.old yet. The next update removes it.
    if exist "%PORTABLE%\Eche.exe.old" del /f /q "%PORTABLE%\Eche.exe.old" 2>nul
    for %%D in (assets config cookies logs context memories) do (
      if not exist "%PORTABLE%\%%D" mkdir "%PORTABLE%\%%D"
    )
    if exist "%SCRIPT_DIR%assets\icon.png" (
      copy /y "%SCRIPT_DIR%assets\icon.png" "%PORTABLE%\assets\icon.png" >nul
      copy /y "%SCRIPT_DIR%assets\icon.png" "%PORTABLE%\icon.png" >nul
    )
    if exist "%SCRIPT_DIR%assets\icon.ico" (
      copy /y "%SCRIPT_DIR%assets\icon.ico" "%PORTABLE%\assets\icon.ico" >nul
      copy /y "%SCRIPT_DIR%assets\icon.ico" "%PORTABLE%\icon.ico" >nul
    )
    if exist "%SCRIPT_DIR%VERSION" copy /y "%SCRIPT_DIR%VERSION" "%PORTABLE%\VERSION" >nul
    > "%PORTABLE%\install.json" (
      echo {
      echo   "kind": "portable_app",
      echo   "version": "2.1.0",
      echo   "built_from": "eche_source"
      echo }
    )
    > "%PORTABLE%\README.txt" (
      echo ECHE portable app - no Python source here.
      echo Double-click Eche.exe. Copy this whole folder to USB.
      echo Source lives in sibling eche_source\. Built by BUILD.bat.
    )
  )
) else (
  echo [4/5] Skipping sibling portable publish ^(folder not creatable^)
)

echo [5/5] Done.
echo.
if exist "%BUILD_OUT%\Eche.exe" (
  echo   Freeze OK:  %BUILD_OUT%\Eche.exe
)
if defined PORTABLE if exist "%PORTABLE%\Eche.exe" (
  echo   Portable:   %PORTABLE%\Eche.exe
  if exist "%PORTABLE%\assets\icon.png" echo   Icons:      OK
) else (
  echo   Portable sibling missing - use dist\Eche\ above
)
echo   Log:        %LOG%
echo.

REM A publish that was tried and rolled back is a failure: the old app is still in place.
if defined PUBLISH_FAILED (
  echo [FATAL] Portable publish failed ^(!PUBLISH_FAILED!^). See the message above.
  if not defined NOPAUSE pause
  exit /b 1
)

REM Success if freeze exists (portable publish is best-effort when the folder cannot be created)
if not exist "%BUILD_OUT%\Eche.exe" (
  echo [FATAL] No Eche.exe produced
  if not defined NOPAUSE pause
  exit /b 1
)

if not defined NOPAUSE pause
endlocal
exit /b 0
