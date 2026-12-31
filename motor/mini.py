"""Miniface: la fotito de 160x160 del jugador, con fondo transparente."""
import numpy as np
from . import dds, detector, rapido
from .imagen import borroso
from .paquete import u8


def _encuadre(P, n):
    """Mismo encuadre que las del juego: cara centrada, del pelo al cuello."""
    ojos = (P[468, :2] + P[473, :2]) / 2; menton = P[152, :2]; a = detector.angulo(P); alto = np.linalg.norm(menton - ojos); lado = alto * 2.62; g = (np.arange(n) + .5) / n
    X, Y = np.meshgrid(g - .5, g - .495); X, Y = X * lado, Y * lado; return ojos[0] + X * np.cos(a) - Y * np.sin(a), ojos[1] + X * np.sin(a) + Y * np.cos(a)


def de_foto(im, P):
    """Recorta a la persona de su foto. Devuelve (160,160,4)."""
    n = 640; z = detector.zonas(im, P); x, y = _encuadre(P, n); c = rapido.muestras(im, x, y); cu = rapido.muestras(z[..., 2], x, y); g = (np.arange(n) + .5) / n - .5; cuello = (abs(g)[None] < .19) & (g[:, None] > .15); a = rapido.muestras(z[..., 1] + z[..., 3], x, y) + cu * cuello      # pelo, cara y cuello; ni remera ni manos
    fuera = (x < 0) | (y < 0) | (x > im.shape[1] - 1) | (y > im.shape[0] - 1); a[fuera] = 0
    a = np.clip((borroso(a.astype("f4"), 2.5) - .42) / .30, 0, 1); med = np.median(c[(a > .9)], 0) if (a > .9).any() else np.full(3, .5); lum = np.clip(.52 / max(med.mean(), .05), .8, 1.7); c = np.clip(c * lum, 0, 1); return _final(c, a)


def de_modelo(escena_rgba):
    return _final(escena_rgba[..., :3], escena_rgba[..., 3])


def _final(c, a):
    n = c.shape[0]; k = n // 160; m = lambda q: q.reshape(160, k, 160, k, *q.shape[2:]).mean((1, 3)); al = m(a); col = m(c * a[..., None]) / np.maximum(al, 1e-3)[..., None]; return np.concatenate([np.clip(col, 0, 1), al[..., None]], -1).astype("f4")


def a_dds(im):
    """DXT5 sin mipmaps, igual que las originales."""
    return dds.crear(u8(im), 3, 1)
