@echo off
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo [erro] O gerenciador "uv" nao foi encontrado.
    echo        Instale com:  winget install astral-sh.uv
    echo        Depois feche e abra o terminal e rode este arquivo de novo.
    pause
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [aviso] ffmpeg nao encontrado. Ele e opcional, mas recomendado:
    echo         winget install Gyan.FFmpeg
    echo.
)

where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo Nenhuma GPU NVIDIA detectada: instalando a versao para CPU...
    uv sync
) else (
    echo GPU NVIDIA detectada: instalando com suporte a CUDA...
    uv sync --extra gpu
)
if errorlevel 1 (
    echo [erro] Falha na instalacao das dependencias.
    pause
    exit /b 1
)

echo.
echo Baixando o modelo de transcricao (apenas na primeira vez, ~3 GB)...
".venv\Scripts\transcrever.exe" --baixar-modelo
if errorlevel 1 (
    pause
    exit /b 1
)

echo.
".venv\Scripts\transcrever.exe" --diagnostico
echo.
echo Pronto!
echo   - Arraste arquivos de audio/video sobre "transcrever.bat" para transcrever.
echo   - Ou abra "iniciar-site.bat" para usar pelo navegador.
pause
