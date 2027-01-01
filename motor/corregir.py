"""Compara la cara terminada con cada foto (mismo detector en las dos, misma camara) y corrige la diferencia en 3D."""
import numpy as np
from . import detector, forma, rapido
from .camara import ubicar
from .dibujo import Escena
from .forma import CONTORNO, F, FRENTE, IRIS, MU

_dib = None


def _una(x):
    f, escena = x; P = f["P"]; lo, hi = P[:, :2].min(0), P[:, :2].max(0); c = (lo + hi) / 2; e = 520 / max(hi - lo); w, h = 760, 820
    im = escena.ver(f["cam"].recorte(*c, e, w, h), w, h, luz=(-.25, .45, .85), amb=.60, dif=.48, esp=.04); Q, conf = detector.puntos(im, w / 2, h / 2, 820, detector.angulo(P), 3)
    return (Q[:, :2] - [w / 2, h / 2]) / e + c, conf


def escena(cab, rgb, pelo=None):
    b = cab.base; return Escena(np.vstack([cab.P, b.hP]), np.vstack([b.U, b.hU]), np.vstack([b.F, b.hF + len(b.P)]), cab.ojos, rgb, pelo=pelo)


def medir(cab, rgb, fotos, mapa=map, pelo=None):
    """Diferencia foto - modelo por punto, en mm (sin contar el corrimiento general de camara). Devuelve lista de (r, conf)."""
    esc = escena(cab, rgb, pelo); out = []
    for f, (Q, conf) in zip(fotos, mapa(_una, [(f, esc) for f in fotos])):
        P = f["P"][:, :2]; k = np.ones(478, bool); k[CONTORNO] = False; k[FRENTE] = False; a = Q[k] - Q[k].mean(0); b = P[k] - P[k].mean(0); d, o = (a * b).sum(), (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(); g = np.arctan2(o, d); s = np.hypot(d, o) / (a ** 2).sum(); c, n = np.cos(g), np.sin(g)
        q = (Q - Q[k].mean(0)) @ np.array([[c, n], [-n, c]]) * s + P[k].mean(0); mm = f["cam"].f / -f["cam"].T[2] / 1000; out.append(((P - q) / mm, conf))
    return out


def cejas(p, res, antes=(0., 0.)):
    """Cuanto hay que bajar y girar las cejas pintadas para que caigan donde estan en las fotos (ver luz.cejas)."""
    ce = np.array([[107, 66, 105, 63, 70, 55, 65, 52, 53, 46], [336, 296, 334, 293, 300, 285, 295, 282, 283, 276]]); r = [q for q, c in res if c > 5]
    if not r: return antes
    dy = np.median([q[:, 1] for q in r], 0)[ce].mean(0); t, b, _ = forma.puntos_en_malla(0.); u = abs((p[F[t]] * b[..., None]).sum(1)[ce][..., 0]).mean(0) * 1e3 - 30; A = np.stack([np.ones(10), u], 1); a, g = np.linalg.solve(A.T @ A + np.diag([.3, 80.]), A.T @ dy)
    return float(np.clip(antes[0] + a, -4, 4)), float(np.clip(antes[1] + g, -.14, .14))


def error(res, fotos=None):
    """Resumen en mm: mediana de los puntos que no son frente ni contorno."""
    k = np.ones(478, bool); k[CONTORNO] = False; k[FRENTE] = False; k[IRIS] = False; return float(np.mean([np.median(np.linalg.norm(r[k], axis=1)) for r, c in res if c > 5]))


def paso(p, fotos, res, fuerza=.8, simetria=.6, sigma=.0085):
    """Junta lo que piden todas las fotos en un corrimiento 3D por punto y lo reparte suave por la piel."""
    A = np.zeros((478, 3, 3)); b = np.zeros((478, 3))
    for f, (r, conf) in zip(fotos, res):
        if conf < 5: continue
        R = f["cam"].R; J = np.stack([R[0], -R[1]]); t, ba, cov = forma.puntos_en_malla(f["cam"].angulos()[0]); w = np.minimum(1, 4 / (np.linalg.norm(r, axis=1) + 1e-6)); w[(cov[:, 0, 0] + cov[:, 1, 1]) > 60] *= .3
        if not f.get("frente_libre"): w[FRENTE] *= .1
        A += w[:, None, None] * (J.T @ J)[None]; b += w[:, None] * (r @ J)
    A += np.eye(3) * (.35 + .06 * len(fotos)); d = np.linalg.solve(A, b[..., None])[..., 0]; d[IRIS] = 0
    esp = _espejo(); d = (1 - simetria / 2) * d + simetria / 2 * d[esp] * [-1, 1, 1]; n = np.linalg.norm(d, axis=1); d *= np.minimum(1, 4.5 / np.maximum(n, 1e-6))[:, None]
    t, ba, _ = forma.puntos_en_malla(0.); X = (p[F[t]] * ba[..., None]).sum(1); k = np.ones(478, bool); k[IRIS] = False; w = np.exp(-((p[:, None] - X[None, k]) ** 2).sum(2) / (2 * sigma ** 2)); campo = (w @ d[k]) / (w.sum(1, keepdims=True) + .35)
    # nada de mover la nuca ni las orejas; en el costado, de a poco
    lat = np.clip((abs(MU[:, 0]) - .030) / .020, 0, 1); z = MU[:, 2]; m = (1 - lat) * np.clip((z - .095) / .025, 0, 1) + lat * np.clip((z - .048) / .037, 0, 1); return p + campo * m[:, None] * fuerza * 1e-3


_e = None


def _espejo():
    global _e
    if _e is None: _e = ((forma.LM3[:, None] * [-1, 1, 1] - forma.LM3[None]) ** 2).sum(2).argmin(1)
    return _e


def acomodar_camaras(p, fotos):
    for f in fotos:
        t, b, cov = forma.puntos_en_malla(f["cam"].angulos()[0]); w = np.trace(forma._pesos_tabla(dict(f, peso=1.), cov), axis1=1, axis2=2) / 2; f["cam"], _ = ubicar((p[F[t]] * b[..., None]).sum(1), f["P"][:, :2], w, f["cam"], 12, 1.5)
    return fotos
