@echo off
rem Essai de llm-lab. Avec NAME et RAM deja definis, le choix et le telechargement sont sautes (pour les tests).
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set LOG=resultat.txt
echo Essai de llm-lab> "%LOG%"

echo.
echo  1. Verification de la carte graphique (quelques secondes)
llm-lab.exe check tiny.llm 2> etape.txt
set CODE=%errorlevel%
type etape.txt
type etape.txt >> "%LOG%"
if not "%CODE%"=="0" (
  echo.
  echo  La carte graphique ne marche pas avec llm-lab. Envoie le fichier %LOG%.
  pause
  exit /b 1
)
if defined NAME goto run

echo.
echo  2. Quel modele essayer ?
echo     1 = Qwen3 30B       : 19 Go a telecharger, 38 Go libres necessaires. Tient en entier sur la carte.
echo     2 = gpt-oss 120B    : 63 Go a telecharger, 130 Go libres necessaires. Partage entre carte, RAM et SSD.
choice /C 12 /N /M "    Tape 1 ou 2 : "
if errorlevel 2 goto big
set NAME=Qwen3-30B-A3B-Q4_K_M
set URL=https://huggingface.co/ggml-org/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf
set RAM=8000
goto get
:big
set NAME=gpt-oss-120b-MXFP4
set URL=https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/resolve/main/gpt-oss-120b-MXFP4.gguf
set RAM=18000

:get
if exist "%NAME%.llm" goto run
echo.
echo  3. Telechargement (il reprend ou il s'est arrete si tu relances l'essai)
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
llm-lab.exe run "%NAME%.llm" --gpu --ram %RAM% --warm --times -n 300 -p "Explique en quelques phrases pourquoi le ciel est bleu." 2> etape.txt
echo.
type etape.txt
type etape.txt >> "%LOG%"
del etape.txt
echo.
echo  Fini. Envoie le fichier %LOG% : la ligne "reply" donne la vitesse.
echo  Tu peux supprimer %NAME%.gguf, seul %NAME%.llm sert encore.
pause
