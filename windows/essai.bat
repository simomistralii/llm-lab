@echo off
rem Essai de llm-lab : tout se passe dans "llm-lab trial". On peut aussi deposer un fichier GGUF sur ce fichier.
rem SHORT sert aux tests automatiques.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
llm-lab.exe trial %1 %SHORT%
echo.
if not defined SHORT pause
