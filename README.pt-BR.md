# transcritor

[English](README.md) · **Português**

[![Testes](https://github.com/guigui-zito/transcritor/actions/workflows/tests.yml/badge.svg)](https://github.com/guigui-zito/transcritor/actions/workflows/tests.yml)
[![Licença: MIT](https://img.shields.io/github/license/guigui-zito/transcritor)](LICENSE)

Transcrição de áudio e vídeo **100% local** em **português do Brasil** e **inglês**, com
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3 via CTranslate2).

![Transcrição do arquivo de exemplo, seguida do texto e da legenda gerados](docs/demo.gif)

<sub>Execução real numa RTX 5060 com o exemplo em domínio público abaixo. O carregamento do modelo
(~7 s) foi encurtado no GIF; o resto está na velocidade real.</sub>

## O problema

Reuniões, aulas, entrevistas e áudios de WhatsApp viram horas de gravação que ninguém tem tempo de
ouvir de novo. Os serviços de transcrição na nuvem exigem enviar conversas privadas para terceiros, e a
maioria das ferramentas é pensada para o inglês. Em português do Brasil, o Whisper puro costuma
confundir o idioma com espanhol, gerar trechos inteiros em minúsculas, sem pontuação nem acentos, e
traduzir a parte em inglês de uma reunião mista em vez de transcrevê-la.

## A solução

Uma ferramenta de linha de comando e um site simples que rodam inteiramente no seu computador:

- **Idioma detectado trecho a trecho**, limitado a português e inglês, para que reuniões mistas
  mantenham cada parte no seu idioma.
- **Controle de qualidade em cada trecho**: loops, baixa confiança, falta de pontuação e fala perdida
  são detectados, e o trecho é transcrito de novo com outra estratégia.
- **Detecção de voz antes do modelo**, para que silêncio e ruído não virem frases inventadas.
- **Processamento de pastas inteiras**, retomável, com saída em texto, legendas (SRT/VTT), JSON com
  cada palavra e TSV.

## O resultado

- **Nenhum áudio sai do computador**: a internet só é usada para baixar o modelo na primeira vez.
- **Cerca de 25x o tempo real** numa RTX 5060: um audiolivro de 18 min 35 s em português em 44 s (veja
  [desempenho medido](#desempenho-medido)), com fallback automático para a CPU quando não há GPU.
- **Português com pontuação e acentos**: os trechos sem pontuação num audiolivro em português caíram
  de 14 em 46 para 0 nos testes.
- **Fácil para quem não é técnico**: basta arrastar os arquivos sobre um `.bat` ou soltá-los no site.

## Exemplo

[`exemplos/brascubas-pt-en.mp3`](exemplos/brascubas-pt-en.mp3) tem 25 s de leitura em português
seguidos de um trecho em inglês. As saídas estão ao lado:
[`.txt`](exemplos/brascubas-pt-en.txt) e [`.srt`](exemplos/brascubas-pt-en.srt).

![Transcrição no terminal](docs/terminal.png)

![Mesmo arquivo pelo site](docs/site.png)

A grafia antiga ("diffusa", "connubio") é a do texto original de 1881: o Whisper conhece a obra e
reproduz a ortografia da época. Nomes de autores estrangeiros saem errados ("um ster", "um lamb"); com
`--termos "Sterne, Xavier de Maistre"` o mesmo trecho sai "de um Sterne, de um Lamb ou de um Maistre".

O trecho em português vem do capítulo 1 de *Memórias Póstumas de Brás Cubas*, de Machado de Assis,
na gravação do [LibriVox](https://archive.org/details/memoriaspostumas_debrascubas_1912_librivox)
(domínio público). O trecho em inglês foi gerado com a síntese de voz do Windows.

## Recursos

- **Qualquer formato** que o FFmpeg lê: mp3, wav, m4a, ogg/opus (WhatsApp), flac, mp4, mkv, webm…
- **PT-BR, inglês e áudios mistos**: o idioma é detectado *trecho a trecho*, restrito a PT/EN.
  Isso evita confundir português com espanhol/galego e evita que o Whisper *traduza* a parte em
  inglês de uma reunião em português.
- **GPU NVIDIA com fallback automático para CPU** (inclusive se a GPU falhar no meio do arquivo);
  se faltar memória de vídeo, o tamanho do lote é reduzido sozinho.
- **Saídas** `txt` (parágrafos), `srt`/`vtt` (legendas de até 2 linhas, cortadas nas pausas),
  `json` (compatível com o JSON do Whisper, com tempo e confiança de cada palavra) e `tsv`.
- **Lotes de arquivos/pastas**, retomável: arquivos já transcritos são pulados, um arquivo com erro
  não interrompe os outros e as saídas são gravadas de forma atômica (nunca ficam pela metade).
- **Vocabulário personalizado** (`--termos`) para nomes próprios, siglas e jargão.
- **Site próprio** (`transcrever-web`): envie o arquivo pelo navegador e leia o texto na página.

## Instalação (Windows)

Pré-requisitos: [uv](https://docs.astral.sh/uv/) e, recomendado, o FFmpeg.

```bash
winget install astral-sh.uv
```

```bash
winget install Gyan.FFmpeg
```

Depois, dê dois cliques em **`instalar.bat`**. Ele detecta a GPU, instala as dependências
(incluindo o cuBLAS, sem precisar do CUDA Toolkit), baixa o modelo (~3 GB) e roda o diagnóstico.

Instalação manual equivalente:

```bash
uv sync --extra gpu
```

(sem GPU NVIDIA: `uv sync`). Em Linux/macOS os mesmos comandos funcionam.

## Uso

**Arrastar e soltar:** arraste arquivos ou pastas sobre `transcrever.bat`. As transcrições são
salvas ao lado de cada áudio.

**Terminal:**

```bash
uv run transcrever reuniao.m4a
```

```bash
uv run transcrever gravacoes/ -r -f txt,srt,json -o transcricoes/
```

```bash
uv run transcrever entrevista.mp3 -i pt --termos "Kubernetes, Itaú, OKR, Ana Luíza"
```

### Opções principais

| Opção | Padrão | Descrição |
|---|---|---|
| `-i, --idioma` | `auto` | `auto` detecta por trecho entre `--candidatos`; `pt`/`en` fixa o idioma (um pouco mais rápido). Outros códigos do Whisper também funcionam. |
| `--candidatos` | `pt,en` | Idiomas possíveis no modo `auto`. |
| `-f, --formatos` | `txt,srt` | Qualquer combinação de `txt,srt,vtt,json,tsv`, ou `todos`. |
| `-o, --saida` | pasta do áudio | Pasta de saída. |
| `-r, --recursivo` | — | Inclui subpastas. |
| `--sobrescrever` | — | Refaz arquivos já transcritos. |
| `-m, --modelo` | `auto` | `large-v3` na GPU, `large-v3-turbo` na CPU. Aceita `medium`, `small`, uma pasta com modelo CTranslate2 ou um repositório do Hugging Face. |
| `--modo` | `lote` | `lote` decodifica vários trechos em paralelo e refaz só os suspeitos; `sequencial` usa fallback de temperatura em todos (~2x mais lento). |
| `--termos` | — | Nomes e termos que o modelo deve reconhecer. |
| `--contexto` | — | Texto de contexto/estilo para orientar o modelo. |
| `--dispositivo` | `auto` | `cuda` ou `cpu` para forçar. |
| `--sem-vad` / `--vad-limiar` | `0.5` | Desliga ou ajusta o detector de voz (menor capta fala mais baixa). |
| `--normalizar` | — | Normaliza o volume antes (gravações muito baixas). |
| `--offline` | — | Nunca acessa a internet (o modelo precisa estar baixado). |
| `--diagnostico` | — | Mostra GPU, bibliotecas, ffmpeg e modelos em cache. |

Lista completa: `uv run transcrever --help`.

## Site (navegador)

Dê dois cliques em **`iniciar-site.bat`**, ou:

```bash
uv run transcrever-web
```

Abra http://127.0.0.1:8000, solte um arquivo de áudio ou vídeo e o texto aparece na própria página,
em parágrafos com o tempo de início. A página mostra o progresso real (envio, fila, transcrição),
tem botão para copiar o texto e o link (`/#id`) continua valendo se a página for recarregada.

O servidor usa o mesmo motor da linha de comando (detecção de idioma por trecho, reparo de trechos,
filtros de alucinação), atende um arquivo por vez na GPU e coloca os demais numa fila.

- O arquivo enviado é apagado assim que a transcrição termina.
- O texto fica só na memória do servidor e some depois de `--retencao` minutos (padrão: 60).
- Nada é salvo em disco e nenhum serviço externo é chamado.

| Opção | Padrão | Descrição |
|---|---|---|
| `--host` | `127.0.0.1` | Só este computador. Use `0.0.0.0` para aceitar conexões da rede ou de um proxy. |
| `--porta` | `8000` | Porta HTTP. |
| `--max-mb` | `2048` | Tamanho máximo por arquivo. |
| `--max-fila` | `20` | Arquivos aguardando, no máximo (acima disso o site pede para tentar mais tarde). |
| `--retencao` | `60` | Minutos que o texto fica disponível depois de pronto. |
| `--abrir` | — | Abre o navegador ao iniciar. |

As opções de modelo (`-m`, `--modo`, `--dispositivo`, `--contexto`, `--sem-vad`…) também valem
para o servidor. Idioma e termos são escolhidos por quem envia, na própria página.

### Publicando em um site

O jeito recomendado é deixar o servidor ouvindo só localmente e colocar um proxy reverso com HTTPS
na frente (Caddy, nginx, Cloudflare Tunnel…). Exemplo com Caddy:

```
transcrever.seudominio.com {
    reverse_proxy 127.0.0.1:8000
}
```

Com nginx, aumente o limite de upload (`client_max_body_size 2g;`) e o tempo de leitura
(`proxy_read_timeout 300s;`). A página usa endereços relativos, então também funciona num
subcaminho (ex.: `seudominio.com/transcrever/`, com a barra final) e dentro de um `<iframe>`.

> **Atenção:** o servidor não tem login. Se ele ficar público, qualquer pessoa com o endereço pode
> usar a sua GPU. Para uso restrito, proteja a rota no proxy (por exemplo `basic_auth` no Caddy ou
> Cloudflare Access).

## Como funciona

1. **Decodificação**: o FFmpeg converte qualquer entrada para mono 16 kHz (com o decodificador
   PyAV embutido como alternativa se o FFmpeg não estiver instalado).
2. **Detecção de voz (Silero VAD)**: encontra os trechos com fala e os silêncios reais, e agrupa a
   fala em janelas de até 30 s sem cortar palavras. Silêncio e ruído nunca chegam ao modelo, que é a
   principal causa de "alucinações".
3. **Idioma por trecho**: cada janela vota entre PT e EN; ela só sai do idioma principal com
   evidência forte (≥ 85% e ≥ 2 s), para não alternar em trechos curtos como "ok".
4. **Transcrição em lote** na GPU, com alinhamento por palavra.
5. **Controle de qualidade**: trechos com texto repetitivo (loop) ou baixa confiança são refeitos
   com o decodificador sequencial e fallback de temperatura; trechos que saem sem pontuação são
   refeitos pelo outro decodificador; janelas longas que voltam com quase nenhum texto (sintoma de
   janela com dois idiomas, em que o Whisper descarta um deles) também são refeitas. Frases típicas
   de alucinação ("Legendas pela comunidade Amara.org", "Thank you." em silêncio…) são removidas
   quando o modelo estava inseguro.
6. **Pós-processamento**: corrige palavras "esticadas" sobre pausas usando os silêncios do VAD,
   re-segmenta em frases, legendas e parágrafos.

Um detalhe que faz diferença: no modo em lote, o Whisper frequentemente gera texto todo em
minúsculas e sem pontuação nem acentos (14 de 46 trechos num audiolivro em PT, 7 de 8 em outro).
Um prompt neutro e bem pontuado no idioma do trecho resolve isso (0 trechos afetados nos testes) e
não vaza para a transcrição.

## Desempenho medido

RTX 5060 8 GB, modelo large-v3 em float16:

| Arquivo | Modo lote | Modo sequencial |
|---|---|---|
| Audiolivro PT-BR, 18 min 35 s | 44 s (25x) | 1 min 49 s (10x) |
| PT + EN misturados, 1 min 45 s | 6 s (17x) | 8 s (13x) |

Na CPU (large-v3 int8) a velocidade fica perto do tempo real; `-m large-v3-turbo` (padrão na CPU)
ou `-m small` são bem mais rápidos.

## Solução de problemas

- **Rode `uv run transcrever --diagnostico`** primeiro: ele mostra se a GPU e o cuBLAS foram
  encontrados e quais modelos estão no cache.
- **Está usando a CPU apesar de ter GPU NVIDIA**: instale com `uv sync --extra gpu` e atualize o
  driver da NVIDIA (CUDA 12.8+ é necessário para placas RTX série 50).
- **Nomes próprios errados**: use `--termos "Nome Sobrenome, Empresa"`.
- **Trechos de fala baixa ignorados**: tente `--vad-limiar 0.3` ou `--normalizar`; em último caso,
  `--sem-vad`.
- **Áudio em outro idioma**: aparece um aviso; use `--idioma es` (ou o código correspondente).
- **Fala que troca de idioma no meio da mesma frase**: a menor unidade de idioma é a janela de até
  30 s; a parte minoritária dentro da janela pode sair no idioma predominante ou ficar de fora
  (no exemplo acima, a primeira frase em inglês, "Now a short part in English", não aparece).
- **Erro em um arquivo**: os demais continuam; o resumo final lista os que falharam e o código de
  saída é 1. `-v` mostra detalhes.

## Uso como biblioteca

```python
from transcritor.engine import Options, Transcriber

transcriber = Transcriber(Options(language="auto", hotwords="Kubernetes, OKR"))
result = transcriber.transcribe_file("reuniao.m4a")
print(result.language, result.text)
for seg in result.segments:
    print(f"{seg.start:7.2f}  {seg.text}")
```

## Testes

```bash
uv run pytest
```

Os testes da API web usam um transcritor falso, sem carregar o modelo. Testes ponta a ponta com o
modelo real (usam a síntese de voz do Windows):

```bash
TRANSCRITOR_INTEGRACAO=1 uv run pytest tests/test_integracao.py
```

## Licença

Código sob a licença [MIT](LICENSE). O áudio de exemplo pode ser usado livremente: a leitura em
português é do LibriVox, em domínio público, e o trecho em inglês foi gerado para este projeto com a
síntese de voz do Windows.
