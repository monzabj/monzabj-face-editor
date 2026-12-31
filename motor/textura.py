"""Caracter del pelo (lacio, ondulado, enrulado, con mechones marcados) a partir de como se ve, sin importar la luz ni el color."""
import os
import numpy as np
from . import ajustes
from .imagen import borroso

TAM = 8         # cuantos numeros quedan de cada zona
PXMM = 1.2      # resolucion a la que se mide: pixeles por milimetro
_w = []


def medidas(L, m):
    """25 numeros que describen la textura de una zona. L: brillo, m: donde hay pelo. None si se ve demasiado poco."""
    if m.sum() < 220: return None
    y, x = np.where(m.any(1))[0], np.where(m.any(0))[0]; q = slice(max(y[0] - 14, 0), y[-1] + 15), slice(max(x[0] - 14, 0), x[-1] + 15); L, m = np.ascontiguousarray(L[q], "f4"), m[q]; f = m.astype("f4"); n = np.maximum(borroso(f, 6 * PXMM), .05); med = borroso(L * f, 6 * PXMM) / n; r = np.where(m, L / np.maximum(med, .015) - 1, 0).astype("f4"); d = borroso(f, 2 * PXMM) > .9
    if d.sum() < 120: return None
    ant = r; b, e = [], []      # contraste a cuatro escalas
    for s in (1., 2., 4., 8.): c = borroso(r, s * PXMM); b.append(c); e.append(np.log(np.sqrt(((ant - c)[d] ** 2).mean()) + .004)); ant = c
    o = [*np.diff(e), .5 * e[1]]
    for c, vs in ((b[0], (3., 7., 14.)), (b[1], (5., 12.))):      # cuanto manda una direccion, en ventanas cada vez mas grandes
        gy, gx = np.gradient(c); xx, yy, xy = gx * gx, gy * gy, gx * gy; w = (xx + yy) * d; t = w[d].sum() + 1e-9
        for v in vs: A, B, C = (borroso((k * d).astype("f4"), v * PXMM) for k in (xx, yy, xy)); co = np.sqrt((A - B) ** 2 + 4 * C * C) / np.maximum(A + B, 1e-9); o += [3 * float((co * w)[d].sum() / t)]
        a = np.arctan2(2 * xy, xx - yy); u, z = np.cos(a), np.sin(a); g = np.sqrt(sum(k ** 2 for k in (*np.gradient(borroso((u * w).astype("f4"), 1.5 * PXMM)), *np.gradient(borroso((z * w).astype("f4"), 1.5 * PXMM))))) / np.maximum(borroso(w.astype("f4"), 1.5 * PXMM), 1e-9); o += [np.log(float((np.minimum(g, 2) * w)[d].sum() / t) + .02)]      # que tan rapido cambia de direccion: los rulos doblan
        o += [2 * float(np.hypot((u * w)[d].sum(), (z * w)[d].sum()) / t)]      # direccion general
        o += [float(np.arctan2((z * w)[d].sum(), (u * w)[d].sum()) / np.pi) * o[-1] * .5]
    for k in (0, 1, 2): v = (b[k] - b[min(k + 1, 3)])[d]; s = v.std() + 1e-6; h = (v - v.mean()) / s; o += [float(np.clip((h ** 3).mean(), -3, 3)), float(np.clip((h ** 4).mean() - 3, -2, 8)) * .5]
    return np.array(o, "f4")


def _aprendido():
    if not _w: z = np.load(os.path.join(ajustes.DATOS, "textura.npz")); _w.append((z["media"], z["W"]))
    return _w[0]


def rasgo(L, m):
    """Las medidas llevadas a un espacio donde dos vistas del mismo corte quedan a distancia ~1 y cortes distintos, lejos."""
    v = medidas(L, m)
    if v is None: return None
    a, W = _aprendido(); return (v - a) @ W


def distancia(a, b, escala=1.): return np.minimum(((a - b) ** 2).mean(-1) / 2 / escala, 9.)      # 1 = parecido como dos fotos del mismo pelo
