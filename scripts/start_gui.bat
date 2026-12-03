@echo off
REM Mo giao dien quan tri Club Face ID (bam dup). Khong hien cua so den.
REM Neu khong len: chay  python gui.py  trong thu muc goc de xem loi, hoac mo data\gui.log
cd /d "%~dp0.."
if exist .venv\Scripts\pythonw.exe (
  start "" .venv\Scripts\pythonw.exe gui.py %*
) else (
  start "" pythonw gui.py %*
)
