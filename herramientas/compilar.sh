#!/bin/bash
# Compila motor/rapido.c para cualquier Linux de 64 bits (glibc 2.28 o mas nueva), en un contenedor viejo.
# Salen dos: rapido-v3 (procesadores con AVX2) y rapido-v2 (los demas). OpenMP (libgomp) va al lado.
set -e
cd "$(dirname "$0")/.."; mkdir -p motor/bin
C="$(command -v podman || command -v docker)"
"$C" run --rm --security-opt label=disable -v "$PWD/motor:/m" quay.io/pypa/manylinux_2_28_x86_64 bash -ec '
for v in v2 v3; do gcc -O3 -march=x86-64-$v -mtune=generic -ffast-math -fopenmp -shared -fPIC -static-libgcc /m/rapido.c -o /m/bin/rapido-$v.so -Wl,-rpath,\$ORIGIN -lm; strip /m/bin/rapido-$v.so; done
cp -L "$(gcc -print-file-name=libgomp.so.1 | xargs -I{} sh -c "[ -f {} ] && echo {} || ls /usr/lib64/libgomp.so.1")" /m/bin/libgomp.so.1
for f in /m/bin/*; do echo "$f: $(objdump -T $f | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1)  $(objdump -p $f | grep -E "NEEDED|RUNPATH|RPATH" | tr -s " " | tr "\n" " ")"; done'
ls -la motor/bin
