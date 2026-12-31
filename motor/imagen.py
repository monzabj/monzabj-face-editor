"""Leer, guardar y desenfocar imagenes. Todo en float 0..1, (alto, ancho, 3)."""
import numpy as np
from PIL import Image, ImageOps
from . import rapido
try: import pillow_heif; pillow_heif.register_heif_opener()      # fotos de iPhone
except ImportError: pass

muestras = rapido.muestras
Image.MAX_IMAGE_PIXELS = 400_000_000


def leer(archivo, lado_max=None, canales="rgb"):
    """Foto derecha (respeta la orientacion de la camara) y, si se pide, achicada para que el lado mayor no pase de lado_max."""
    try:
        with Image.open(str(archivo)) as im:
            if lado_max and im.format == "JPEG": im.draft("RGB", (lado_max, lado_max))      # abrir ya achicada: mucho mas rapido
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I;16", "I", "F"): im = im.point(lambda v: v / 256).convert("L")
            if canales == "rgb" and im.mode in ("RGBA", "LA", "PA", "P"): im = im.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
            im = im.convert(canales.upper())
            if lado_max and max(im.size) > lado_max: k = lado_max / max(im.size); im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
            return np.asarray(im, "f4") / 255
    except OSError as e: raise ValueError(f"no pude leer {archivo}") from e


def guardar(im, archivo, calidad=93):
    Image.fromarray((np.clip(np.nan_to_num(im), 0, 1) * 255 + .5).astype("u1")).save(str(archivo), quality=calidad)


def borroso(a, s):
    """Desenfoque gaussiano aproximado (tres cajas)."""
    return rapido.caja(a, max(1, int(round(s * .98))))


def borroso_mascara(a, m, s):
    """Desenfoque que ignora lo que esta fuera de la mascara."""
    m = m.astype("f4")
    return borroso(a * m[..., None], s) / (borroso(m, s)[..., None] + 1e-4)


def brillo(a):
    return a @ np.array([.3, .55, .15], "f4")


def escalon(a, b, x):
    """0 antes de a, 1 despues de b, suave en el medio."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
