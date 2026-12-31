"""Sliders de forma y tirones a mano. Todo en milimetros (salvo donde dice otra cosa)."""
import sys
import numpy as np
from . import ajustes, forma
from .imagen import escalon

sys.path.insert(0, ajustes.RAIZ)
from motor_sliders import LISTA, PIEL

M = forma.MU; X, Y, Z = M.T; AX = abs(X); SG = np.sign(X) * np.clip(AX / .006, 0, 1); L = forma.LM3
PUNTA, NASION, BASE, STOM, PERA, ALA, COM = L[1], L[168], L[2], (L[13] + L[14]) / 2, L[152], abs(L[129]), abs(L[61])
_g = lambda v, c, r: np.exp(-((v - c) / r) ** 2)
_e = escalon


def _campos():
    """Desplazamiento de cada punto por 1 mm de slider."""
    o = {}; cero = np.zeros_like(X)

    def pone(k, dx=cero, dy=cero, dz=cero): o[k] = np.stack([dx + cero, dy + cero, dz + cero], 1)
    abajo = _e(0, 1, (OJ - Y) / (OJ - PERA[1])); costado = _e(.030, .058, AX) * _e(.02, .06, Z)
    pone("ancho_cara", dx=SG * costado * _e(1.590, 1.612, Y) * (1 - _e(1.728, 1.752, Y)))
    pone("pomulos", dx=SG * _e(.026, .050, AX) * _g(Y, 1.682, .020) * _e(.03, .07, Z), dz=.35 * _g(AX, .046, .016) * _g(Y, 1.680, .017) * _e(.10, .13, Z))
    pone("mandibula", dx=SG * _e(.022, .050, AX) * _g(Y, 1.622, .026) * _e(.01, .05, Z))
    pone("largo_cara", dy=-np.clip((OJ - .008 - Y) / (OJ - .008 - PERA[1]), 0, 1.1) * _e(.02, .06, Z))
    pone("cachetes", dx=.6 * SG * _g(AX, .044, .014) * _g(Y, 1.645, .018), dz=.8 * _g(AX, .040, .015) * _g(Y, 1.646, .018) * _e(.08, .12, Z))
    pone("pera_adelante", dz=_e(STOM[1] - .003, PERA[1] + .012, Y) * (1 - _e(.018, .055, AX)) * _e(.06, .11, Z) * _e(PERA[1] - .030, PERA[1] - .012, Y))
    pone("pera_alto", dy=_e(STOM[1] - .006, PERA[1] + .006, Y) * (1 - _e(.022, .062, AX)) * _e(.05, .10, Z) * _e(PERA[1] - .035, PERA[1] - .015, Y))
    pone("pera_ancho", dx=SG * _g(AX, .020, .016) * _g(Y, PERA[1] + .006, .016) * _e(.10, .13, Z))
    nariz = _e(.128, .145, Z) * (1 - _e(.024, .040, AX))
    pone("nariz_ancho", dx=np.sign(X) * np.clip(AX / ALA[0], 0, 1) * (1 - _e(ALA[0] + .002, ALA[0] + .018, AX)) * _g(Y, ALA[1], .013) * _e(.125, .14, Z))
    pone("nariz_punta", dz=_g(Y, PUNTA[1], .012) * (1 - _e(.006, .022, AX)) * nariz)
    pone("nariz_punta_alto", dy=_g(Y, PUNTA[1] - .002, .010) * (1 - _e(.007, .022, AX)) * nariz)
    pone("nariz_largo", dy=-_e(NASION[1], BASE[1] + .004, Y) * _e(BASE[1] - .010, BASE[1] - .002, Y) * nariz)
    pone("nariz_tabique", dz=_g(Y, (NASION[1] + PUNTA[1]) / 2 + .003, .010) * (1 - _e(.005, .016, AX)) * nariz)
    boca = _e(.12, .14, Z) * (1 - _e(.034, .052, AX)); al = _g(Y, STOM[1], .013)
    pone("boca_ancho", dx=np.sign(X) * np.clip(AX / COM[0], 0, 1) * (1 - _e(COM[0] + .003, COM[0] + .020, AX)) * _g(Y, STOM[1], .012) * _e(.11, .13, Z))
    pone("boca_alto", dy=al * boca); pone("boca_adelante", dz=al * boca)
    pone("labio_sup", dy=_g(Y, L[0][1], .0032) * (1 - _e(.012, .026, AX)) * boca, dz=.35 * _g(Y, (L[0][1] + STOM[1]) / 2, .004) * (1 - _e(.012, .026, AX)) * boca)
    pone("labio_inf", dy=-_g(Y, L[17][1], .0035) * (1 - _e(.012, .026, AX)) * boca, dz=.35 * _g(Y, (L[17][1] + STOM[1]) / 2, .004) * (1 - _e(.012, .026, AX)) * boca)
    ojo = _g(AX, forma.OJOS[0][0], .021) * _g(Y, OJ, .015) * _e(.11, .13, Z); aro = np.max([np.exp(-(np.maximum(np.linalg.norm(M - c, axis=1) - .0155, 0) / .007) ** 2) for c in forma.OJOS], 0); ojo = np.maximum(ojo, aro)
    pone("ojos_separacion", dx=.5 * np.sign(X) * ojo * _e(.002, .010, AX)); pone("ojos_alto", dy=ojo); pone("ojos_hundidos", dz=ojo)
    pone("frente", dz=_g(Y, 1.738, .016) * (1 - _e(.030, .062, AX)) * _e(.09, .12, Z)); pone("sien", dx=SG * _e(.034, .055, AX) * _g(Y, 1.722, .014) * _e(.05, .09, Z))
    # parte estadistica: como cambia en promedio toda la zona cuando esa medida crece 1 mm en caras reales
    ejes = dict(ancho_cara=0, mandibula=0, pomulos=0, pera_adelante=2, pera_ancho=0, nariz_ancho=0, nariz_punta=2, nariz_largo=1, largo_cara=1, boca_ancho=0, boca_adelante=2)
    for k, e in ejes.items():
        c = o[k]; w = c[:, e]; g = (forma.BB[:, :, e] * w).sum(1) / (w ** 2).sum(); est = np.tensordot(g, forma.BB, 1) / (g @ g + 1e-12); est = .5 * (est + est[_espejo()] * [-1, 1, 1])
        cerca = np.clip(_cerca(np.linalg.norm(c, axis=1)), 0, 1)[:, None]; mez = .55 * c + .45 * est * cerca; o[k] = mez * ((w ** 2).sum() / max((mez[:, e] * w).sum(), 1e-9))
    return o


def _cerca(w, r=.018):
    d = np.linalg.norm(M[:, None] - M[None, w > .5], axis=2).min(1); return np.exp(-(d / r) ** 2)


_esp = None


def _espejo():
    global _esp
    if _esp is None: _esp = ((M[:, None] * [-1, 1, 1] - M[None]) ** 2).sum(2).argmin(1)
    return _esp


OJ = float(forma.OJOS[:, 1].mean())
CAMPOS = _campos()


def aplicar(p, v):
    """Sliders de forma sobre la malla estadistica."""
    q = p.copy()
    for k, c in CAMPOS.items():
        if v.get(k): q = q + c * v[k] * 1e-3
    g = np.radians(v.get("inclinacion", 0))
    if g:
        C = forma.ojos_de(q).mean(0); A = np.array([[1, 0, 0], [0, np.cos(g), np.sin(g)], [0, -np.sin(g), np.cos(g)]]); q = (q - C) @ A.T + C
    return q


def orejas(canon, vs, v):
    o = np.zeros_like(vs); x, y, z = vs.T; k = escalon(.069, .075, abs(x)) * (1 - escalon(.074, .084, z)) * escalon(1.625, 1.640, y) * (1 - escalon(1.728, 1.742, y))
    a, t, h = v.get("oreja_afuera", 0) * 1e-3, v.get("oreja_tamano", 0) / 100, v.get("oreja_alto", 0) * 1e-3
    if not (a or t or h): return o
    atras = np.clip((.072 - z) / .030, 0, 1); o[:, 0] += np.sign(x) * a * atras * k; o[:, 1] += h * k * np.clip(atras * 2, 0, 1)
    for s in (-1, 1):
        w = k * (np.sign(x) == s)
        if w.sum() > 0: c = np.average(vs, 0, w + 1e-9); c[2] = .068; o += (vs - c) * t * (w * np.clip(atras * 2, 0, 1))[:, None]
    return o


def tirones(nv, canon, lista):
    """Correcciones hechas con el mouse: cada una es un punto (en la cara promedio), un vector en mm y un radio."""
    o = np.zeros_like(nv)
    for t in lista:
        c, d, r = np.array(t["punto"], float), np.array(t["mm"], float) * 1e-3, t.get("radio", 12) * 1e-3
        o += np.exp(-((canon - c) ** 2).sum(1) / (2 * r * r))[:, None] * d
        if t.get("espejo", True) and abs(c[0]) > .004: o += np.exp(-((canon - c * [-1, 1, 1]) ** 2).sum(1) / (2 * r * r))[:, None] * (d * [-1, 1, 1])
    return o
