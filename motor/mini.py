"""Miniface: la fotito de 160x160 del jugador, con fondo transparente."""
import numpy as np
from PIL import Image, ImageOps
from . import dds, detector, rapido
from .imagen import borroso, leer
from .paquete import u8

LADO = 160
AJUSTE = dict(zoom=1., x=0., y=0., luz=0., ropa=True)      # lo que se mueve a mano: tamaño, corrimiento (en partes del cuadro) y luz


class Recorte:
    """Una foto o imagen ya separada del fondo, con el encuadre que le toca. Se prepara una vez y despues se mueve rapido."""
    def __init__(s, im, P, alfa=None):
        s.im = im; s.P = P; s.alfa = alfa; s.z = None if alfa is not None else detector.zonas(im, P); h, w = im.shape[:2]
        if P is None: s.ang = 0.; s.lado = float(max(h, w)); s.cx, s.cy = w / 2, h - s.lado / 2; return      # sin cara a la vista: entra entera, apoyada abajo
        a = alfa if alfa is not None else 1 - s.z[..., 0]; s.ang = detector.angulo(P) if alfa is None else 0.; ab = np.array([-np.sin(s.ang), np.cos(s.ang)]); al = np.array([np.cos(s.ang), np.sin(s.ang)]); ojos = (P[468, :2] + P[473, :2]) / 2; menton = P[152, :2]; alto = max(float((menton - ojos) @ ab), 1.)
        Y, X = np.mgrid[0:h:max(1, h // 400), 0:w:max(1, w // 400)]; q = np.stack([X - ojos[0], Y - ojos[1]], -1); u, v = q @ al, q @ ab; m = (a[Y, X] > .5) & (abs(u) < alto * .9) & (v < 0) & (v > -2.2 * alto); arriba = float(np.clip(-np.percentile(v[m], .3) / alto if m.any() else 1., .75, 1.9))
        # como las del juego: el pelo casi toca arriba y la pera queda a un 84 %, con el cuello y el borde de la ropa abajo
        s.lado = (arriba + 1) * alto / .825; borde = (h - 1 - ojos[1]) / alto if abs(s.ang) < .3 else 9.; s.lado = max(min(s.lado, (arriba + borde) * alto / .988), (arriba + 1) * alto / .95); c = ojos + ab * (-arriba * alto + s.lado * (.5 - .012)); s.cx, s.cy = float(c[0]), float(c[1])
        caras = P[:468, :2] @ al; s.cx += float(al[0] * ((caras.max() + caras.min()) / 2 - ojos @ al)) * .5

    def ver(s, ajuste=None):
        """(160, 160, 4)"""
        d = dict(AJUSTE, **(ajuste or {})); n = LADO * 4; g = (np.arange(n) + .5) / n - .5; X, Y = np.meshgrid(g, g); l = s.lado / max(float(d["zoom"]), .2); X, Y = X * l - d["x"] * s.lado, Y * l - d["y"] * s.lado; x, y = s.cx + X * np.cos(s.ang) - Y * np.sin(s.ang), s.cy + X * np.sin(s.ang) + Y * np.cos(s.ang); x, y = x.astype("f4"), y.astype("f4"); k = l / n
        im = s.im if k < 1.5 else rapido.caja(s.im, max(1, int(round(k * .5)))); c = rapido.muestras(im, x, y); fuera = (x < 0) | (y < 0) | (x > s.im.shape[1] - 1) | (y > s.im.shape[0] - 1)
        if s.alfa is not None: a = rapido.muestras(s.alfa if k < 1.5 else rapido.caja(s.alfa, max(1, int(round(k * .5)))), x, y); a = np.array(a); a[fuera] = 0; lum = 1.
        else:
            z = rapido.muestras(s.z, x, y); persona = 1 - z[..., 0]
            if not d["ropa"]: persona = persona - z[..., 4] - z[..., 5]
            persona = np.array(persona); persona[fuera] = 0; a = np.clip((borroso(persona.astype("f4"), 2.5) - .42) / .30, 0, 1); a = _pegado(a); piel = z[..., 3] > .8; med = float(np.median(c[piel])) if piel.any() else .5; lum = float(np.clip(.56 / max(med, .05), .8, 1.7))
        return _final(np.clip(_luz(c * lum, d["luz"]), 0, 1), a)


def _pegado(a):
    """Deja solo el pedazo mas grande: nada de manos ni cosas sueltas."""
    c = a[::4, ::4] > .5; k = np.zeros_like(c); f, q = np.where(c)
    if not len(f): return a
    m = np.argmin((f - c.shape[0] * .5) ** 2 + (q - c.shape[1] * .5) ** 2); k[f[m], q[m]] = True
    while True:
        n = k.copy(); n[1:] |= k[:-1]; n[:-1] |= k[1:]; n[:, 1:] |= k[:, :-1]; n[:, :-1] |= k[:, 1:]; n &= c
        if (n == k).all(): break
        k = n
    k = np.repeat(np.repeat(k, 4, 0), 4, 1).astype("f4"); return a * np.clip(borroso(k, 5) * 4, 0, 1)


def _luz(c, v):
    """v de -100 a 100: mas oscura o mas clara, sin quemar los claros."""
    return c if not v else np.clip(c, 0, 1) ** (2 ** (-v / 100))


def abrir(archivo, P=None, im=None, espejada=False):
    """Prepara una foto o una imagen. Si ya viene recortada (fondo transparente) se respeta ese recorte. P, im: la cara y la foto, si ya se leyeron."""
    alfa = _recortada(archivo)
    if alfa is not None: v = alfa[:, ::-1] if espejada else alfa; alfa = v[..., 3].copy(); im = _sin_hueco(v[..., :3], alfa); P = None
    elif im is None: im = leer(archivo, 1600); im = im[:, ::-1].copy() if espejada else im
    if P is None: P, _ = detector.buscar(im if alfa is None else np.ascontiguousarray(im * alfa[..., None] + .5 * (1 - alfa[..., None])))
    if P is None and alfa is None: raise ValueError("No encuentro la cara en esa foto.")
    return Recorte(np.ascontiguousarray(im), P, alfa)


def _recortada(archivo):
    """La imagen con su transparencia, si tiene el fondo sacado. Si no, None."""
    try:
        with Image.open(str(archivo)) as q:
            if q.mode not in ("RGBA", "LA", "PA") and "transparency" not in q.info: return None
            q = ImageOps.exif_transpose(q).convert("RGBA"); q.thumbnail((1600, 1600), Image.LANCZOS); v = np.asarray(q, "f4") / 255; return v if (v[..., 3] < .1).mean() > .03 else None
    except OSError as e: raise ValueError(f"no pude leer {archivo}") from e


def de_modelo(escena_rgba, ajuste=None): return _final(_luz(escena_rgba[..., :3], (ajuste or {}).get("luz", 0)), escena_rgba[..., 3])


def _sin_hueco(c, a):
    """Donde no hay persona repite el color del borde: si no, al achicar y comprimir aparece un halo."""
    m = np.clip(a, 0, 1).astype("f4") ** 2; o = c * m[..., None]; p = m.copy()
    for r in (1, 3, 8, 24): falta = np.clip(1 - p * 4, 0, 1); b, q = rapido.caja((c * m[..., None]).astype("f4"), r), rapido.caja(m, r); k = falta * np.clip(q * 50, 0, 1); o += b / np.maximum(q, 1e-5)[..., None] * k[..., None]; p += k
    return np.clip(o / np.maximum(p, 1e-4)[..., None], 0, 1).astype("f4")


def _final(c, a):
    n = c.shape[0]; k = n // LADO; m = lambda q: q.reshape(LADO, k, LADO, k, *q.shape[2:]).mean((1, 3)); al = m(a); col = m(c * a[..., None]) / np.maximum(al, 1e-3)[..., None]; al = np.where(al < .02, 0, al); return np.concatenate([_sin_hueco(np.clip(col, 0, 1).astype("f4"), al.astype("f4")), al[..., None]], -1).astype("f4")


def a_dds(im):
    """DXT5 sin mipmaps, igual que las originales."""
    return dds.crear(u8(im), 3, 1)
