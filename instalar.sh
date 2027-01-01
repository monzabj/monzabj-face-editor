#!/usr/bin/env bash
# Instala o actualiza Monzabj Face Editor a la ultima version. Sirve para cualquier Linux de 64 bits, sin sudo:
#
#   curl -fsSL https://raw.githubusercontent.com/monzabj/monzabj-face-editor/main/instalar.sh | bash
#
# Todo queda en ~/.local/share/monzabj-face-editor (trae su propio Python). Opciones:
#   --actualizar     igual, pero no hace nada si ya esta la ultima
#   --desinstalar    saca el programa y deja tus personas y respaldos
#   --ayuda
set -euo pipefail

REPO="monzabj/monzabj-face-editor"
UV_VERSION="0.14.0"; UV_SHA="faea6f7a44be208b108a0356a889cad02491e558920276c8622cf8c9d2caca08"; PY="3.13"
CASA="${MFE_DATOS:-${XDG_DATA_HOME:-$HOME/.local/share}/monzabj-face-editor}"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"; ICONOS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"; BIN="$HOME/.local/bin"

decir() { printf '%s\n' "$*"; }
falla() { printf 'Error: %s\n' "$*" >&2; exit 1; }
bajar() {      # bajar url archivo
  if command -v curl >/dev/null; then curl -fsSL --retry 3 --connect-timeout 15 -o "$2" "$1"
  elif command -v wget >/dev/null; then wget -q --tries=3 -O "$2" "$1"
  else falla "hace falta curl o wget."; fi || falla "no pude bajar $1 (¿hay internet?)"
}
revisar() { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] || falla "$(basename "$1") llegó dañado o no es el original. Probá de nuevo."; }
ultima() {
  local u
  if command -v curl >/dev/null; then u="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest")"
  else u="$(wget -q --server-response --max-redirect=0 -O /dev/null "https://github.com/$REPO/releases/latest" 2>&1 | sed -n 's/^ *Location: *//p' | tail -1)"; fi || true
  u="${u##*/tag/v}"; [[ "$u" =~ ^[0-9]+(\.[0-9]+)*$ ]] || falla "no pude averiguar cuál es la última versión."; printf '%s' "$u"
}

desinstalar() {
  rm -f "$APPS/monzabj-face-editor.desktop" "$ICONOS/monzabj-face-editor.png" "$BIN/monzabj-face-editor" "${CASA:?}/abrir"
  rm -rf "${CASA:?}/programa" "${CASA:?}/entornos" "${CASA:?}/python" "${CASA:?}/herramientas" "${CASA:?}/compilado" "${CASA:?}/del-juego" "${CASA:?}/motor-de-detalle"
  decir "Listo, se sacó el programa. Tus personas y respaldos siguen en $CASA"; decir "(si no los querés más, borrá esa carpeta)."
}

entorno() {      # arma el Python con lo que pide esta version, si todavia no esta. Deja la ruta en ENTORNO
  local d="$1" h uv="$CASA/herramientas/uv-$UV_VERSION" req=(-r "$1/requisitos.txt")
  command -v ffmpeg >/dev/null || req+=(-r "$d/requisitos-video.txt")
  h="$(cat "$d"/requisitos*.txt <(printf '%s %s' "$PY" "${#req[@]}") | sha256sum | cut -c1-12)"; ENTORNO="$CASA/entornos/$h"; [ -f "$ENTORNO/listo" ] && return
  if [ ! -x "$uv" ]; then
    mkdir -p "$CASA/herramientas"; bajar "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz" "$TMP/uv.tgz"; revisar "$TMP/uv.tgz" "$UV_SHA"; tar -xzf "$TMP/uv.tgz" -C "$TMP"; mv "$TMP/uv-x86_64-unknown-linux-musl/uv" "$uv"; chmod +x "$uv"
  fi
  decir "Bajando Python y las librerías (unos 60 MB, solo la primera vez)"
  export UV_PYTHON_INSTALL_DIR="$CASA/python" UV_CACHE_DIR="$TMP/cache" UV_NO_CONFIG=1 UV_PYTHON_INSTALL_BIN=0; rm -rf "${ENTORNO:?}"
  "$uv" venv -q --managed-python --python "$PY" "$ENTORNO" || falla "no pude preparar Python."
  "$uv" pip install -q --require-hashes --only-binary :all: --python "$ENTORNO/bin/python" "${req[@]}" || falla "no pude bajar las librerías."
  touch "$ENTORNO/listo"
}

terceros() {      # librerias de otros autores para leer los archivos del juego: se bajan de su lugar original
  local d="$1/terceros" f h u
  while read -r h f u; do
    [ -n "$h" ] || continue; mkdir -p "$(dirname "$d/$f")"; [ -f "$d/$f" ] && [ "$(sha256sum "$d/$f" | cut -d' ' -f1)" = "$h" ] && continue; bajar "$u" "$d/$f"; revisar "$d/$f" "$h"
  done < "$1/terceros.txt"
}

instalar() {
  local v p d actual=""
  [ "$(uname -s)" = Linux ] || falla "este instalador es para Linux."
  [ "$(uname -m)" = x86_64 ] || falla "por ahora solo hay versión para procesadores Intel y AMD de 64 bits."
  for p in tar sha256sum sed; do command -v "$p" >/dev/null || falla "falta $p."; done
  mkdir -p "$CASA/programa"; TMP="$(mktemp -d "$CASA/.bajando.XXXXXX")"; trap 'rm -rf "${TMP:?}"' EXIT
  [ -f "$CASA/programa/actual/VERSION" ] && actual="$(cat "$CASA/programa/actual/VERSION")"
  if [ -n "${MFE_PAQUETE:-}" ]; then cp "$MFE_PAQUETE" "$TMP/app.tgz"; decir "Instalando $MFE_PAQUETE"      # para probar un paquete propio
  else
    decir "Buscando la última versión"; v="$(ultima)"
    if [ "${1:-}" = --actualizar ] && [ "$v" = "$actual" ]; then decir "Ya tenés la última versión ($v)."; return; fi
    decir "Bajando la versión $v"; bajar "https://github.com/$REPO/releases/download/v$v/monzabj-face-editor-$v-linux.tar.gz" "$TMP/app.tgz"; bajar "https://github.com/$REPO/releases/download/v$v/SHA256SUMS" "$TMP/sumas"; revisar "$TMP/app.tgz" "$(sed -n "s/^\([0-9a-f]\{64\}\) .*-linux\.tar\.gz$/\1/p" "$TMP/sumas")"
  fi
  mkdir "$TMP/app"; tar -xzf "$TMP/app.tgz" -C "$TMP/app" --strip-components=1; d="$TMP/app"; v="$(cat "$d/VERSION")"; [ -n "$v" ] || falla "el paquete no tiene versión."
  entorno "$d"; decir "Terminando de instalar"; terceros "$d"; printf '%s' "$ENTORNO" > "$d/.entorno"
  "$ENTORNO/bin/python" -c "import sys; sys.path.insert(0, sys.argv[1]); import tkinter; from motor import rapido, modelo, detector" "$d" || falla "la versión $v no anda en este sistema. No se cambió nada."
  rm -rf "${CASA:?}/programa/${v:?}"; mv "$d" "$CASA/programa/$v"; ln -sfn "$v" "$CASA/programa/.actual"; mv -Tf "$CASA/programa/.actual" "$CASA/programa/actual"
  printf '#!/usr/bin/env bash\n# Abre Monzabj Face Editor\nc="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; export MFE_DATOS="$c"\nexec "$(cat "$c/programa/actual/.entorno")/bin/python" "$c/programa/actual/ventana.py" "$@"\n' > "$CASA/abrir"; chmod +x "$CASA/abrir"
  mkdir -p "$APPS" "$ICONOS" "$BIN"; cp "$CASA/programa/$v/icono.png" "$ICONOS/monzabj-face-editor.png"; ln -sfn "$CASA/abrir" "$BIN/monzabj-face-editor"
  printf '[Desktop Entry]\nType=Application\nName=Monzabj Face Editor\nComment=Caras para PES 2021 y Football Life con fotos o un video\nExec="%s"\nIcon=monzabj-face-editor\nCategories=Game;Graphics;\nStartupWMClass=Monzabj-face-editor\n' "$CASA/abrir" > "$APPS/monzabj-face-editor.desktop"; command -v update-desktop-database >/dev/null && update-desktop-database -q "$APPS" 2>/dev/null || true
  for p in "$CASA"/programa/*/; do p="$(basename "$p")"; [ "$p" = actual ] || [ "$p" = "$v" ] || [ "$p" = "$actual" ] || rm -rf "${CASA:?}/programa/${p:?}"; done      # queda esta version y la anterior
  for p in "$CASA"/entornos/*/; do p="$(basename "$p")"; grep -qs "/$p\$" "$CASA"/programa/*/.entorno || rm -rf "${CASA:?}/entornos/${p:?}"; done
  decir "Listo: versión $v instalada."; [ "${1:-}" = --actualizar ] || decir "Buscala en el menú como “Monzabj Face Editor”, o abrila con: $CASA/abrir"
}

main() {
  case "${1:-}" in
    --desinstalar) desinstalar ;;
    --ayuda|-h|--help) sed -n '2,10p' "$0" 2>/dev/null || true ;;
    ""|--actualizar) instalar "${1:-}" ;;
    *) falla "no conozco la opción $1 (probá --ayuda)." ;;
  esac
}
main "$@"
