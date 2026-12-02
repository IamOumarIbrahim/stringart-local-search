@echo off
rem Double-click to open the menu that reproduces the paper (the programs are in windows\).
rem Options are passed on, e.g.  StringArt-Windows.bat --images quick --method A108
"%~dp0windows\StringArt.exe" %*
if errorlevel 1 pause
