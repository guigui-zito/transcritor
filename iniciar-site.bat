@echo off
rem Inicia o site do transcritor em http://127.0.0.1:8000 e abre o navegador.
rem Para aceitar acessos de outros computadores:  iniciar-site.bat --host 0.0.0.0
rem Outras opcoes:  iniciar-site.bat --help
setlocal
set "EXE=%~dp0.venv\Scripts\transcrever-web.exe"

if not exist "%EXE%" (
    echo A ferramenta ainda nao foi instalada. Rode "instalar.bat" primeiro.
    pause
    exit /b 1
)

"%EXE%" --abrir %*
pause
