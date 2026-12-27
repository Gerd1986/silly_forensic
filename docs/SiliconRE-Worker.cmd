@echo off
setlocal
title SiliconRE - Hintergrundauftraege
echo Projektordner hierher ziehen oder Pfad eingeben. Leer lassen fuer das letzte MCP-Projekt.
if "%~1"=="" (
  "%~dp0SiliconRE-MCP.exe" --watch-project
) else (
  "%~dp0SiliconRE-MCP.exe" --watch-project "%~1"
)
if errorlevel 1 pause
