@echo off
title Options Bot installer
cd /d "%~dp0"
echo.
echo  Installing Options Bot from: %CD%
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo  Python was not found. Install it from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH" on the first screen, then run this again.
  pause
  exit /b 1
)

echo  Installing the Python packages the bot needs (a few minutes the first time)...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo  Something went wrong installing packages. Send the messages above to Claude.
  pause
  exit /b 1
)

python -c "import tkinter" 2>nul
if errorlevel 1 (
  echo  Your Python is missing Tkinter. Re-run the python.org installer, choose Modify,
  echo  and tick "tcl/tk and IDLE".
  pause
  exit /b 1
)

for /f "delims=" %%i in ('python -c "import sys,os;print(os.path.join(os.path.dirname(sys.executable),'pythonw.exe'))"') do set PYW=%%i

echo  Creating shortcuts on the Desktop and in the Start menu...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$s=New-Object -ComObject WScript.Shell;" ^
 "foreach($d in @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) '')) ){" ^
 " $l=$s.CreateShortcut((Join-Path $d 'Options Bot.lnk'));" ^
 " $l.TargetPath='%PYW%'; $l.Arguments='\"%CD%\app.py\"'; $l.WorkingDirectory='%CD%';" ^
 " $l.IconLocation='%CD%\app.ico'; $l.Description='Options Bot'; $l.Save() }"

echo.
echo  Done. Open "Options Bot" from your Desktop or the Start menu.
echo  Keep this folder where it is: the shortcut runs the bot from here.
echo.
pause
