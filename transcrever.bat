@echo off
rem Arraste arquivos ou pastas de audio/video sobre este arquivo.
rem Tambem funciona no terminal:  transcrever.bat reuniao.m4a -f txt,srt,json
setlocal
set "EXE=%~dp0.venv\Scripts\transcrever.exe"

if not exist "%EXE%" (
    echo A ferramenta ainda nao foi instalada. Rode "instalar.bat" primeiro.
    pause
    exit /b 1
)

if "%~1"=="" (
    "%EXE%" --help
    echo.
    echo Dica: arraste arquivos de audio/video ou pastas sobre "transcrever.bat".
    pause
    exit /b 0
)

"%EXE%" %*
set "CODE=%ERRORLEVEL%"
echo.
pause
exit /b %CODE%
