@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set LOG=resultat.txt
echo llm-lab : essai sur ce PC> "%LOG%"

echo.
echo  1. Verification de la carte graphique (quelques secondes)
llm-lab.exe check tiny.llm 2>&1 >nul | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%' -Append"
findstr /C:"the GPU works" "%LOG%" >nul
if errorlevel 1 (
  echo.
  echo  La carte graphique ne marche pas avec llm-lab. Envoie le fichier %LOG%.
  pause
  exit /b 1
)

echo.
echo  2. Quel modele essayer ?
echo     1 = Qwen3 30B       : 19 Go a telecharger, 38 Go libres necessaires. Tient en entier sur la carte.
echo     2 = gpt-oss 120B    : 63 Go a telecharger, 130 Go libres necessaires. Partage entre carte, RAM et SSD.
choice /C 12 /N /M "    Tape 1 ou 2 : "
if errorlevel 2 (
  set NAME=gpt-oss-120b-MXFP4
  set URL=https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/resolve/main/gpt-oss-120b-MXFP4.gguf
  set RAM=18000
) else (
  set NAME=Qwen3-30B-A3B-Q4_K_M
  set URL=https://huggingface.co/ggml-org/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf
  set RAM=8000
)

if exist "%NAME%.llm" goto run
echo.
echo  3. Telechargement (reprend la ou il s'est arrete si tu relances l'essai)
curl.exe -L --fail --retry 10 -C - -o "%NAME%.gguf" "%URL%"
if errorlevel 1 (
  echo  Le telechargement n'est pas fini. Relance l'essai pour le reprendre.
  pause
  exit /b 1
)
echo.
echo  4. Preparation du modele
llm-lab.exe pack "%NAME%.gguf" "%NAME%.llm"
if errorlevel 1 (
  echo  La preparation a echoue. Envoie une photo de cette fenetre.
  pause
  exit /b 1
)

:run
echo.
echo  5. Essai
echo --- %NAME%>> "%LOG%"
llm-lab.exe run "%NAME%.llm" --gpu --ram %RAM% --warm --times -n 300 -p "Explique en quelques phrases pourquoi le ciel est bleu." 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%' -Append"
echo.
echo  Fini. Envoie le fichier %LOG% : la ligne "reply" donne la vitesse.
echo  Tu peux supprimer %NAME%.gguf, seul %NAME%.llm sert encore.
pause
