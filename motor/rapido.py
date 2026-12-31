"""Enlace con rapido.c, la parte pesada."""
import ctypes, os, re, shutil, subprocess
import numpy as np
from . import ajustes

AQUI = os.path.dirname(os.path.abspath(__file__)); FUENTE = os.path.join(AQUI, "rapido.c")


def _compilar(destino):
    tmp = f"{destino}.{os.getpid()}"; os.makedirs(os.path.dirname(destino), exist_ok=True)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", FUENTE, "-o", tmp, "-lm"], check=True); os.replace(tmp, destino); return destino


def _moderno():
    """¿El procesador tiene AVX2? (casi todos desde 2013)"""
    try:
        with open("/proc/cpuinfo") as f: t = f.read()
        return all(re.search(rf"\b{x}\b", t) for x in ("avx2", "fma", "bmi2", "f16c", "movbe"))
    except OSError: return False


def _libreria():
    """La que viene hecha para este procesador; si no hay o no anda, se compila (necesita gcc)."""
    if not os.environ.get("MFE_COMPILAR"):
        for n in (["rapido-v3"] if _moderno() else []) + ["rapido-v2"]:
            f = os.path.join(AQUI, "bin", n + (".dll" if os.name == "nt" else ".so"))
            try:
                if os.path.exists(f): return ctypes.CDLL(f)
            except OSError: pass
    f = os.path.join(ajustes.CASA, "compilado", "rapido.so")
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(FUENTE):
        if not shutil.which("gcc"): raise RuntimeError("Falta la parte rápida de la app para este sistema. Reinstalala, o instalá gcc.")
        _compilar(f)
    return ctypes.CDLL(f)


# que los hilos no giren en falso mientras esperan: si el juego esta abierto se pelean por el procesador
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
os.environ.setdefault("OMP_NUM_THREADS", str(max(2, (os.cpu_count() or 4) // 2)))
_c = _libreria()


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _f(a, tipo):
    return np.ascontiguousarray(a, dtype=tipo)


def triangulos(xy, z, F, h, w):
    """Devuelve (triangulo por pixel o -1, baricentricas, profundidad)."""
    xy, z, F = _f(xy, "f8"), _f(z, "f8"), _f(F, "i4")
    I = np.empty((h, w), "i4"); B = np.zeros((h, w, 3), "f4"); Z = np.empty((h, w), "f4")
    _c.triangulos(_p(xy), _p(z), _p(F), len(F), h, w, _p(I), _p(B), _p(Z))
    return I, B, Z


def muestras(im, x, y):
    """Lee la imagen (h,w,c) en posiciones con decimales."""
    im = _f(im, "f4"); forma = np.shape(x); x, y = _f(np.ravel(x), "f4"), _f(np.ravel(y), "f4")
    h, w = im.shape[:2]; c = 1 if im.ndim == 2 else im.shape[2]
    out = np.empty((x.size, c), "f4")
    _c.muestras(_p(im), h, w, c, _p(x), _p(y), ctypes.c_long(x.size), _p(out))
    return out.reshape(forma if im.ndim == 2 else forma + (c,))


def pelo(im, Z, xy, z, uv, F, tex):
    orden = np.argsort(-z[F].mean(1)); F = _f(F[orden], "i4")
    im = np.array(im, "f4", order="C"); tex = _f(tex, "f4")
    _c.pelo(_p(_f(xy, "f8")), _p(_f(z, "f8")), _p(_f(uv, "f4")), _p(F), len(F), _p(tex), tex.shape[0], tex.shape[1], im.shape[0], im.shape[1], _p(im), _p(_f(Z, "f4")))
    return im


def caja(a, r, veces=3):
    a = np.array(a, "f4", order="C")
    _c.caja(_p(a), a.shape[0], a.shape[1], 1 if a.ndim == 2 else a.shape[2], int(r), veces)
    return a


def convolucion(x, k, bias, paso):
    ih, iw, ci = x.shape; co, kh, kw, _ = k.shape
    oh, ow = (ih - kh) // paso[0] + 1, (iw - kw) // paso[1] + 1; out = np.empty((oh, ow, co), "f4")
    _c.convolucion(_p(_f(x, "f4")), ih, iw, ci, _p(_f(k, "f4")), _p(_f(bias, "f4")), kh, kw, co, paso[0], paso[1], oh, ow, _p(out))
    return out


def convolucion_canal(x, k, bias, paso):
    ih, iw, c = x.shape; kh, kw = k.shape[:2]
    oh, ow = (ih - kh) // paso[0] + 1, (iw - kw) // paso[1] + 1; out = np.empty((oh, ow, c), "f4")
    _c.convolucion_canal(_p(_f(x, "f4")), ih, iw, c, _p(_f(k, "f4")), _p(_f(bias, "f4")), kh, kw, paso[0], paso[1], oh, ow, _p(out))
    return out


def parecido(A, peso, qx, qy, im, d):
    """A (n,m) normalizado; devuelve (n, len(d), len(d))."""
    n, m = A.shape; S = np.empty((n, len(d), len(d)), "f4"); im = _f(im, "f4")
    _c.parecido(_p(_f(A, "f4")), _p(_f(peso, "f4")), n, m, _p(_f(qx, "f4")), _p(_f(qy, "f4")), _p(im), im.shape[0], im.shape[1], _p(_f(d, "f4")), len(d), _p(S))
    return S


def comprimir(a, tipo, mips):
    """a: (h, w, 4) u1. Devuelve los bytes de todos los niveles."""
    a = np.ascontiguousarray(a, "u1"); h, w = a.shape[:2]; n = 0; hh, ww = h, w
    for _ in range(mips): n += ((hh + 3) // 4) * ((ww + 3) // 4) * (8 if tipo == 1 else 16); hh, ww = max(1, hh // 2), max(1, ww // 2)
    s = np.empty(n, "u1"); _c.comprimir.restype = ctypes.c_long; r = _c.comprimir(_p(a), h, w, tipo, mips, _p(s)); assert r == n; return s.tobytes()
