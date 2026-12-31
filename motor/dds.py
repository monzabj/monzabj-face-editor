"""Texturas .dds del juego: abrir (BC1, BC3, BC5, BC7) y comprimir (BC1, BC3, BC5), sin programas externos."""
import struct
import numpy as np
from PIL import Image
from . import rapido

TIPOS = {b"DXT1": 1, b"DXT3": 2, b"DXT5": 3, b"ATI1": 4, b"BC4U": 4, b"ATI2": 5, b"BC5U": 5}
DXGI = {71: 1, 72: 1, 74: 2, 75: 2, 77: 3, 78: 3, 80: 4, 83: 5, 98: 7, 99: 7}


def cabecera(d):
    """(alto, ancho, niveles, tipo BC, donde empiezan los datos)"""
    h, w = struct.unpack_from("<2I", d, 12); mips = max(1, struct.unpack_from("<I", d, 28)[0]); cc = bytes(d[84:88])
    if cc == b"DX10": return h, w, mips, DXGI.get(struct.unpack_from("<I", d, 128)[0]), 148
    return h, w, mips, TIPOS.get(cc), 128


def abrir(d, lado=None):
    """Imagen (h, w, 4) en 0..1. lado: usar el nivel reducido que ya trae el archivo, de hasta ese tamaño."""
    d = bytes(d); h, w, mips, t, o = cabecera(d); k = 0
    if t is None: import io; return np.asarray(Image.open(io.BytesIO(d)).convert("RGBA"), "f4") / 255
    b = 8 if t in (1, 4) else 16; tam = lambda: max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * b
    while lado and max(w, h) > lado and k < mips - 1 and min(w, h) > 4: o += tam(); w, h, k = max(1, w // 2), max(1, h // 2), k + 1
    q = d[o:o + tam()]; modo = {4: "L", 5: "RGB"}.get(t, "RGBA"); a = np.asarray(Image.frombytes(modo, (w, h), q, "bcn", t, {1: "DXT1", 2: "DXT3", 3: "DXT5", 4: "BC4", 5: "BC5", 7: "BC7"}[t]), "f4") / 255
    if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
    if a.shape[2] == 3: a = np.concatenate([a, np.ones((h, w, 1), "f4")], 2)
    if t == 5: a[..., 2] = 0
    return a


def crear(im, tipo, mips=None):
    """im: (h, w, 3 o 4) en 0..1. tipo: 1 (sin transparencia), 3 (con) o 5 (solo rojo y verde, para relieve)."""
    a = im if im.dtype == np.uint8 else (np.clip(im, 0, 1) * 255 + .5).astype("u1"); h, w = a.shape[:2]
    if a.shape[2] == 3: a = np.concatenate([a, np.full((h, w, 1), 255, "u1")], 2)
    n = int(np.log2(max(h, w))) + 1 if mips is None else max(1, mips); cuerpo = rapido.comprimir(a, tipo, n); cc = {1: b"DXT1", 3: b"DXT5", 5: b"DX10"}[tipo]
    cab = struct.pack("<4s7I44x", b"DDS ", 124, 0x81007 | (0x20000 if n > 1 else 0), h, w, max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if tipo == 1 else 16), 0, n) + struct.pack("<2I4s5I", 32, 4, cc, 0, 0, 0, 0, 0) + struct.pack("<5I", 0x1000 | (0x400008 if n > 1 else 0), 0, 0, 0, 0)
    return cab + (struct.pack("<5I", 83, 3, 0, 1, 0) if tipo == 5 else b"") + cuerpo
