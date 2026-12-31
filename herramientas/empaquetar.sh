#!/bin/bash
# Arma dist/ con el paquete de la version que dice VERSION, a partir de lo que esta en git.
set -euo pipefail
cd "$(dirname "$0")/.."; v="$(cat VERSION)"; n="monzabj-face-editor-$v"; mkdir -p dist; rm -f dist/*
git archive --format=tar --prefix="$n/" HEAD -- . ':!herramientas' ':!pruebas' ':!imagenes' ':!.gitignore' | gzip -9n > "dist/$n-linux.tar.gz"
cd dist; sha256sum *.tar.gz > SHA256SUMS; ls -la
