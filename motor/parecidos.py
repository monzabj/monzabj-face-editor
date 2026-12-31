"""Busca los cortes del juego mas parecidos a los de las fotos, por zona. Primero un colador con mapas ya medidos (datos/cortes.npz)
y despues se dibuja cada candidato sobre la cabeza, desde las mismas camaras que las fotos, y se compara imagen contra imagen."""
import os
import numpy as np
from . import ajustes, juego, pelo, rapido
from .camara import Camara
from .imagen import borroso, brillo, leer
from .pelo import CENTRO, EL0, NAZ, NEL, ZONAS, pesos_zona

PXMM, LADO = 1.2, 340                                   # resolucion y tamaño de los recortes
MIRAR = (0, 40, -40, 90, -90, 140, -140, 180)           # desde donde se compara
ELIPSE = np.array([.085, .118, .105])
PIEL = .55                                              # brillo de la piel al dibujar los candidatos
_tabla = []


def tabla():
    if not _tabla: z = np.load(os.path.join(ajustes.DATOS, "cortes.npz")); _tabla.append({k: z[k] for k in z.files})
    return _tabla[0]


# ---------- colador ----------
def _mapa_zonas():
    az = np.radians((np.arange(NAZ) + .5) / NAZ * 360 - 180); el = np.radians(EL0 + 8 * (np.arange(NEL) + .5)); E, A = np.meshgrid(el, az, indexing="ij"); D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1); return pesos_zona((CENTRO + D * .11).reshape(-1, 3)).reshape(NEL, NAZ, 3), np.cos(E)


def colar_mapas(O):
    """Que tan distinto es cada corte de lo observado, por zona: (n, 3), y cuanto se vio de cada zona. O: lo que da vuelta.observar."""
    t = tabla(); W, area = _mapa_zonas(); cu, lj = t["cuero"].astype("f4"), t["lejos"].astype("f4"); V = np.maximum(t["tapa"], t["pintado"]).astype("f4") / 255; R = np.maximum(lj, cu); p = O["peso"] * area; o = np.clip((O["hay"] - .15) / .5, 0, 1); b = p * O["borde"] * (O["lejos"] > 0) * (O["hay"] > .5); w = b[None] * (R > 0)
    d = R - O["lejos"]; d = np.minimum(abs(d - ((d * w).sum((1, 2)) / np.maximum(w.sum((1, 2)), 1e-6))[:, None, None]), 15); e = np.zeros((len(cu), 3)); visto = np.zeros(3)
    for k in range(3):
        n = (p * W[..., k]).sum(); visto[k] = n / max((area * W[..., k]).sum(), 1e-6); x = ((V - o) ** 2 * p * W[..., k]).sum((1, 2)) / max(n, 1e-6); y = (d * w * W[..., k]).sum((1, 2)) / np.maximum((w * W[..., k]).sum((1, 2)), 1e-6); e[:, k] = x / max(np.percentile(x, 10), 1e-3) + y / max(np.percentile(y, 10), .5)
    return e, visto


def catalogo():
    """Todos los cortes ya dibujados en chico desde 8 lados sobre un craneo promedio, y el caracter de su textura. Lo arma catalogar()."""
    if len(_tabla) < 2: tabla(); z = np.load(os.path.join(ajustes.DATOS, "vistas_cortes.npz")); _tabla.append({k: z[k] for k in z.files})
    return _tabla[1]


def colar(vs):
    """Diferencia de cada corte del catalogo con las fotos, por zona: (n, 3), y si se vio cada zona. vs: lo que da vistas()."""
    t = catalogo(); n = len(t["ids"]); e, a, x, nx = np.zeros((n, 3)), np.zeros(3), np.zeros((n, 3)), np.zeros(3)
    P, U, F, q, cU, cF = _cabeza_comun(); E = Escenario(vs, P, U, F, q, cU, cF, True); G = Escenario(vs, P, U, F, q, cU, cF); med = lambda m: m.reshape(34, 5, 34, 5, *m.shape[2:]).mean((1, 3))
    for v, g in zip(E.v, G.v):
        k = MIRAR.index(v["giro"]); H = t["ve"][:, k].astype("f4") / 255; C = t["tapa"][:, k].astype("f4") / 255; w, h, l = med(v["w"]), med(v["h"]), med(v["lleno"]); d = abs(H - h) * (1 - .5 * v["fe"]) + .5 * v["fe"] * abs(C - l); ok = v["ve"] > 50; e += np.einsum("nij,ijk->nk", d, w) * 25 * ok; a += v["area"] * ok
        for z in range(3):
            if g["rasgo"][z] is None or v["visto"][z] < 50: continue
            f = t["rasgo"][:, k, z]; y = np.minimum((((f - g["rasgo"][z]) / [.25, .25, .30]) ** 2).mean(1), 4.); x[:, z] += np.where(np.isfinite(y), y, 2.) * v["visto"][z]; nx[z] += v["visto"][z]
    return e / np.maximum(a, 1) + TEXTURA * np.where(nx > 0, x / np.maximum(nx, 1e-6), 2.), a > 0


TEXTURA = .12


def _cabeza_comun():
    """Cabeza neutra con el craneo promedio, para el catalogo."""
    if not _comun: from . import forma; k = np.load(os.path.join(ajustes.DATOS, "cuero.npz")); _comun.append((forma.MU, forma.UV, forma.F, k["P"].astype(float), k["U"].astype(float), k["F"]))
    return _comun[0]


_comun, _esc_cat = [], []


def catalogar(id_):
    """Dibuja un corte para el catalogo: (cuanto pelo se ve, cuanto tapa) en 8 vistas de 34x34, y la textura por vista y zona."""
    from .camara import vista
    if not _esc_cat:
        vs = []
        for g in MIRAR: c = vista(g, 3, 900, 1600, 1600, .95, (0, 1.70, .03)); xy = c.proyectar(CENTRO[None])[0][0]; vs.append(dict(giro=g, cam=c.a_dic(), r=(float(xy[0]), float(xy[1]), PXMM / (c.f / -c.T[2] / 1000), LADO, LADO), pelo=np.zeros((LADO, LADO), "u1"), ok=np.ones((LADO, LADO), bool), im=np.zeros((LADO, LADO, 3), "u1"), nitida=False))
        _esc_cat.extend([Escenario(vs, *_cabeza_comun(), True), Escenario(vs, *_cabeza_comun())])
    E, G = _esc_cat; med = lambda m: (np.clip(m, 0, 1).reshape(34, 5, 34, 5).mean((1, 3)) * 255 + .5).astype("u1"); a = E.armar(id_); ve, tapa = zip(*[(med(H), med(im[..., 0])) for im, H in (E._pelo(v, *a) for v in E.v)]); R = np.full((len(MIRAR), 3, 3), np.nan, "f4"); a = G.armar(id_)
    for k, v in enumerate(G.v):
        if MIRAR[k] in (0, 90, -90, 180):
            im, _ = G._pelo(v, *a)
            for z in range(3): f = caracter(im[..., 1], (im[..., 0] > .7) & (v["w"][..., z] > .6)); R[k, z] = np.nan if f is None else f
    for k, o in enumerate((None, 0, 0, None, None, 7, 7, None)):      # en las vistas de 3/4 se usa la mas cercana
        if o is not None: R[k] = np.where(np.isfinite(R[k]), R[k], R[o])
    return np.stack(ve), np.stack(tapa), R


# ---------- vistas de las fotos ----------
def _direcciones(cam, r, lado):
    """Punto de la cabeza (tomada como una esfera achatada) que mira cada pixel; afuera, el mas cercano."""
    cx, cy, e = r[:3]; X, Y = np.meshgrid(((np.arange(lado) + .5) - lado / 2) / e + cx - cam.wh[0] / 2, ((np.arange(lado) + .5) - lado / 2) / e + cy - cam.wh[1] / 2); d = np.stack([X / cam.f, -Y / cam.f, -np.ones_like(X)], -1) @ cam.R; o = (cam.ojo() - CENTRO) / ELIPSE; d = d / ELIPSE; a, b, c = (d * d).sum(-1), (d * o).sum(-1), (o * o).sum() - 1; D = b * b - a * c; t = (-b - np.sqrt(np.maximum(D, 0))) / a; return (o + d * t[..., None]) * ELIPSE + CENTRO


def vistas(cuadros, original=1600):
    """Recortes de los cuadros que mejor muestran cada lado: pelo, cabeza y textura."""
    o = []; ya = set()
    for g in MIRAR:
        c = [(abs((q.cam.angulos()[0] - g + 180) % 360 - 180), i, q) for i, q in enumerate(cuadros) if q.cam is not None and q.masc is not None and not getattr(q, "dudoso", False)]
        if not c or min(c)[0] > 16 or min(c)[1] in ya: continue
        _, i, q = min(c); ya.add(i); im = leer(q.ruta, original); im = im[:, ::-1].copy() if q.espejada else im; k = im.shape[1] / q.cam.wh[0]; cam = Camara(q.cam.R, q.cam.T, q.cam.f * k, im.shape[1::-1]); e = PXMM / (cam.f / -cam.T[2] / 1000); cx, cy = cam.proyectar(CENTRO[None])[0][0]; r = (float(cx), float(cy), float(e), LADO, LADO)
        X, Y = np.meshgrid(((np.arange(LADO) + .5) - LADO / 2) / e + cx - .5, ((np.arange(LADO) + .5) - LADO / 2) / e + cy - .5); a = rapido.muestras(borroso(im, .4 / e) if e < .8 else im, X, Y); m = q.masc.astype("f4") / 255; f = m.shape[1] / im.shape[1]; m = rapido.muestras(m, X * f - .25, Y * f - .25)
        ok = (X > 1) & (Y > 1) & (X < im.shape[1] - 2) & (Y < im.shape[0] - 2); o.append(dict(giro=g, cam=cam.a_dic(), r=r, pelo=(m[..., 0] * 255).astype("u1"), ok=ok, im=(np.clip(a, 0, 1) * 255).astype("u1"), nitida=e < 1.25))
    return o


def caracter(L, m):
    """Caracter de la textura del pelo: como baja el contraste con la escala, y cuanto manda una direccion (lacio) o ninguna (enrulado)."""
    if m.sum() < 150: return None
    y, x = np.where(m.any(1))[0], np.where(m.any(0))[0]; q = slice(max(y[0] - 14, 0), y[-1] + 15), slice(max(x[0] - 14, 0), x[-1] + 15); L, m = np.ascontiguousarray(L[q]), m[q]      # solo el pedazo que importa
    f = m.astype("f4"); med = borroso(L * f, 5 * PXMM) / np.maximum(borroso(f, 5 * PXMM), .05); r = np.where(m, L / np.maximum(med, .015) - 1, 0).astype("f4"); d = borroso(f, 2 * PXMM) > .9
    if d.sum() < 80: return None
    o = []; ant = r
    for e in (1., 2., 4.): b = borroso(r, e * PXMM); o.append(np.log(np.sqrt(((ant - b)[d] ** 2).mean()) + .01)); ant = b
    g = borroso(r, .8 * PXMM); gy, gx = np.gradient(g); a, b, c = (borroso(x.astype("f4"), 3 * PXMM) for x in (gx * gx, gy * gy, gx * gy)); coh = np.sqrt((a - b) ** 2 + 4 * c * c) / np.maximum(a + b, 1e-9); return np.array([o[1] - o[0], o[2] - o[1], 3 * float(np.average(coh[d], weights=(a + b)[d] + 1e-9))])


def _lleno(L, h, piel):
    """Que tan tupido es el pelo en cada pixel (0 piel, 1 lleno), segun lo oscuro que es al lado de la piel; y cuanto se le puede creer.
    En los rubios casi no hay diferencia con la piel y no sirve."""
    c, p = h > .8, piel & (h < .1)
    if c.sum() < 150 or p.sum() < 150: return h, 0.
    lp, lo = float(np.median(L[p])), float(np.percentile(L[c], 30)); return np.clip((.92 * lp - L) / max(.92 * lp - lo, .03), 0, 1) * np.clip(h * 1.5, 0, 1), float(np.clip((lp - lo) / lp * 2.5 - .5, 0, 1))


class Escenario:
    """La cabeza donde se prueban los cortes, ya proyectada en cada vista. Todo lo que no depende del corte.
    chico: a la mitad de tamaño y sin mirar la textura, para la primera pasada."""
    def __init__(s, vs, P, U, F, cuero, cU, cF, chico=False):
        s.cuero = cuero; s.v = []; Q = np.vstack([P, cuero]); T = np.vstack([F, np.asarray(cF) + len(P)]); V = np.vstack([U, cU]); L = s.L = LADO // 2 if chico else LADO; med = (lambda a: a.reshape(L, 2, L, 2, *a.shape[2:]).mean((1, 3))) if chico else (lambda a: a)
        for v in vs:
            r = v["r"]; r = (r[0], r[1], r[2] * L / LADO, L, L); c = Camara.de_dic(v["cam"]); w = pesos_zona(_direcciones(c, r, L).reshape(-1, 3)).reshape(L, L, 3); X = _direcciones(c, r, L)[..., 1]; c = c.recorte(*r); xy, z = c.proyectar(Q); I, B, Z = rapido.triangulos(xy, z, T, L, L); m = I >= 0; uv = (V[T[I[m]]] * B[m][..., None]).sum(1)
            lum = brillo(v["im"].astype("f4") / 255); h = med(v["pelo"].astype("f4") / 255); lleno, fe = _lleno(med(lum), h, m & (I < len(F))); w = w * (med(v["ok"].astype("f4")) * (X > 1.63))[..., None]; s.v.append(dict(giro=v["giro"], lleno=lleno, fe=fe, cam=c, Z=Z, m=m, uv=uv, w=w, h=h, ve=(w * m[..., None]).sum((0, 1)) / (L * L / 1e5), area=np.maximum(np.maximum((w * h[..., None]).sum((0, 1)), .3 * (w * m[..., None]).sum((0, 1))), 1.), visto=(w * (h > .5)[..., None]).sum((0, 1)) / (L * L / 1e5), rasgo=[None if chico or not v["nitida"] else caracter(lum, (h > .7) & (w[..., k] > .6)) for k in range(3)]))
        s.chico = chico

    def armar(s, id_):
        """Un corte puesto en esta cabeza: puntos, coordenadas, triangulos, su textura y la del cuero."""
        c = pelo._corte(id_, 1 if s.chico else 2); P, U, F, o = [], [], [], 0
        for m in c.mallas:
            if m["propia"] and m["tipo"] != "fox_head_shell_mat" and not c.es_barba(m): P.append(pelo.acomodar(m["P"], c.cP, s.cuero)); U.append(m["U"]); F.append(m["F"] + o); o += len(m["P"])
        cu = c.rapado(); T = cu.shape[0]; a = cu[..., 3]; cu = np.stack([a, brillo(cu[..., :3]) * a + PIEL * (1 - a), a], -1); t = c.textura("bsm_alp") if P else None
        if P: P, U, F = np.vstack(P), np.vstack(U), np.vstack(F); t = np.stack([np.ones(t.shape[:2], "f4"), brillo(t[..., :3]), np.zeros(t.shape[:2], "f4"), t[..., 3]], -1)
        return P, U, F, t, cu, T

    def nota(s, id_, flequillos=(0.,)):
        """(diferencia de forma por zona, diferencia de textura por zona) de un corte puesto en esta cabeza."""
        P, U, F, t, cu, T = s.armar(id_); e, n, x, nx = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3); L = s.L; mejor = None
        if len(flequillos) > 1:      # primero, cuanto hay que bajar o subir el flequillo para que calce de frente
            fr = [v for v in s.v if abs(v["giro"]) <= 40]; pr = [(sum((abs(s._pelo(v, pelo.retocar(P, s.cuero, x), U, F, t, cu, T)[1] - v["h"]) * v["w"][..., 0]).sum() for v in fr) * (1 + .004 * abs(x)), x) for x in flequillos] if fr and len(P) else [(0, 0.)]; mejor = min(pr)[1]; P = pelo.retocar(P, s.cuero, mejor) if len(P) else P
        for v in s.v:
            im, H = s._pelo(v, P, U, F, t, cu, T); d = abs(H - v["h"]) * (1 - .5 * v["fe"]) + .5 * v["fe"] * abs(np.clip(im[..., 0], 0, 1) - v["lleno"]); k = v["ve"] > 50; e += (d[..., None] * v["w"]).sum((0, 1)) * k; n += v["area"] * k
            for k in range(3):
                if v["rasgo"][k] is None: continue
                r = caracter(im[..., 1], (im[..., 0] > .7) & (v["w"][..., k] > .6))
                if r is not None: x[k] += min(np.mean(((r - v["rasgo"][k]) / [.25, .25, .30]) ** 2), 4.) * v["visto"][k]; nx[k] += v["visto"][k]
        return e / np.maximum(n, 1), np.where(nx > 0, x / np.maximum(nx, 1e-6), 2.), mejor or 0.

    def _pelo(s, v, P, U, F, t, cu, T):
        """Dibuja un corte en una vista: (imagen: cuanto tapa y brillo, cuanto pelo se ve)."""
        im = np.zeros((s.L, s.L, 3), "f4"); m = v["m"]; im[m] = rapido.muestras(cu, v["uv"][:, 0] * T - .5, v["uv"][:, 1] * T - .5)
        if len(P): xy, z = v["cam"].proyectar(P); im = rapido.pelo(im, v["Z"], xy, z, U, F, t)
        im = borroso(im, 1.); return im, np.clip((im[..., 0] - .15) / .5, 0, 1)


_esc = [None, None]
FLEQUILLOS = (0., -8., 8., 16., 24.)


def _probar(x):
    """En cada proceso el escenario se arma una sola vez."""
    marca, datos, ids, pide = x
    if _esc[0] != marca: _esc[:] = [marca, Escenario(*datos)]
    o = []
    for i in ids:
        try: o.append((i, *_esc[1].nota(i, FLEQUILLOS if _esc[1].chico else (0., pide.get(i, 0.)) if pide.get(i) else (0.,))))
        except Exception: pass
    return o


def buscar(O, vs, cabeza, cuantos=100, dar=12, mapa=map, tandas=1, textura=TEXTURA, juntos=.25, aviso=lambda x: None):
    """Mejores cortes por zona: {zona: [(id, nota)]} y cuanto se vio de cada una. cabeza: (P, U, F, cuero, cU, cF)."""
    em, visto = colar_mapas(O); e = colar(vs)[0] if vs else em; ids = (catalogo() if vs else tabla())["ids"].astype(str); hay = juego.ids_con_cara(); e = np.where(np.array([i in hay for i in ids])[:, None], e, 1e6); f = np.clip(visto / .35, 0, 1); p = np.maximum(f, .02); todo = (e * p).sum(1); pasan = set(np.argsort(todo)[:cuantos].tolist())
    for k in range(3):
        if f[k] > .3: pasan |= set(np.argsort(e[:, k])[:cuantos].tolist())
    v_ = dict(zip(ZONAS, visto.round(2).tolist())); pasan = [str(ids[i]) for i in sorted(pasan)]
    if not vs: r = [(str(ids[i]), float(todo[i])) for i in np.argsort(todo)[:dar]]; return {z: r for z in ZONAS}, v_, {}, r

    def tanda(lista, chico, pide={}):
        m = os.urandom(8); return {x[0]: x[1:] for l in mapa(_probar, [(m, (vs, *cabeza, chico), lista[i::tandas], pide) for i in range(tandas)]) for x in l}

    def ordenar(N):
        """N: {id: nota por zona}. Mezcla la nota de la zona con la del corte entero."""
        I = list(N); M = np.array([N[i] for i in I]); g = (M * p).sum(1) / p.sum(); return {z: sorted(((i, float(x)) for i, x in zip(I, f[k] * ((1 - juntos) * M[:, k] + juntos * g) + (1 - f[k]) * g)), key=lambda q: q[1]) for k, z in enumerate(ZONAS)}
    A = tanda(pasan, True); aviso(.6); a = ordenar({i: x[0] for i, x in A.items()}); final = sorted({i for l in a.values() for i, _ in l[:2 * dar]} | {i for i, _ in _enteros({i: x[0] for i, x in A.items()}, p)[:30]}); B = tanda(final, False, {i: A[i][2] for i in final}); return {z: [(i, round(x, 4)) for i, x in l[:dar]] for z, l in ordenar({i: x[0] + textura * x[1] for i, x in B.items()}).items()}, v_, {i: A[i][2] for i in final}, _enteros({i: x[0] + textura * x[1] for i, x in B.items()}, p)


def _enteros(N, p):
    """Cortes completos de un solo jugador, del mas parecido al menos."""
    return sorted(((i, round(float((x * p).sum() / p.sum()), 4)) for i, x in N.items()), key=lambda q: q[1])


def _firma():
    """Un vector por corte para comparar cortes entre si: como se ve de cada lado y la textura."""
    t = catalogo()
    if "firma" not in t:
        n = len(t["ids"]); f = lambda a: a[:, :, :34, :34].reshape(n, 8, 17, 2, 17, 2).mean((3, 5)).reshape(n, -1).astype("f4") / 255; r = np.nan_to_num(t["rasgo"].astype("f4"), nan=0.).reshape(n, -1); t["firma"] = np.concatenate([f(t["ve"]), f(t["tapa"]) * .7, (r - r.mean(0)) / (r.std(0) + 1e-3) * .45], 1); t["donde"] = {str(i): k for k, i in enumerate(t["ids"])}
    return t["firma"], t["donde"], t["ids"].astype(str)


def similares(id_, n=40, hay=None):
    """Los cortes del juego mas parecidos a uno dado."""
    F, d, ids = _firma()
    if str(id_) not in d: return []
    e = np.linalg.norm(F - F[d[str(id_)]], axis=1); return [str(ids[k]) for k in np.argsort(e) if hay is None or str(ids[k]) in hay][:n]


def variados(ids, n, distancia=2.6, ya=()):
    """De una lista ordenada, los primeros n que sean distintos entre si: el mismo corte esta repetido en muchos jugadores."""
    F, d, _ = _firma(); o, v = [], [F[d[i]] for i in ya if i in d]
    for i in ids:
        if i not in d or i in ya: continue
        if all(np.linalg.norm(F[d[i]] - q) > distancia for q in v): o.append(i); v.append(F[d[i]])
        if len(o) == n: break
    return o


# ---------- craneo ----------
def craneo(O, cP, cF, cuantos=60):
    """Mueve el cuero de la cabeza base para que, con pelo encima, llegue hasta donde llega en las fotos. Devuelve (cuero nuevo, cambio medio en mm).
    Cuanto pelo hay entre el contorno y el craneo no se ve: se toma de los cortes que mas se parecen."""
    t = tabla(); R0 = pelo.radio_cuero(cP, cF); e, visto = colar_mapas(O)
    if (np.clip(visto / .35, 0, 1) > .9).sum() < 2: return cP, 0.
    todo = (np.argsort(np.argsort(e, 0), 0)).sum(1); k = np.argsort(todo)[:cuantos]; cu, lj = t["cuero"][k].astype(float), t["lejos"][k].astype(float); G = np.where(cu > 0, np.maximum(lj, cu) - cu, np.nan)
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); grosor = np.nanmedian(G, 0)
    ok = (O["borde"] > .5) & (O["lejos"] > 0) & (O["hay"] > .6) & (R0 > 0) & np.isfinite(grosor)
    if ok.sum() < 60: return cP, 0.
    d = np.where(ok, O["lejos"] - np.nan_to_num(grosor) * PELO_VISTO - R0, 0); m = float(np.median(d[ok])); w = ok.astype("f4"); g = lambda x: _suave(x.astype("f4")); mapa = m + (g((d - m) * w) / (g(w) + .15)) * .7; mapa = np.clip(mapa, -20, 12)
    B = pelo.pes.borde(cP, cF); r = np.linalg.norm(cP - CENTRO, axis=1); az, el = pelo.direccion(cP); x, y = (az + 180) / 360 * NAZ - .5, (el - EL0) / 8 - .5; M = np.concatenate([mapa[:, -2:], mapa, mapa[:, :2]], 1).astype("f4"); mm = rapido.muestras(np.ascontiguousarray(np.repeat(M[..., None], 3, 2)), x + 2, y)[:, 0]
    q = np.clip(pelo.pes.distancia(cP, cP[B]) / .035, 0, 1); q = q * q * (3 - 2 * q); return cP + (cP - CENTRO) / r[:, None] * (mm * q)[:, None] * 1e-3, m


PELO_VISTO = .9      # parte del grosor de los mechones que llega a verse en el recorte


def _suave(x):
    """Desenfoque sobre el mapa de direcciones (da la vuelta en el giro)."""
    k = 6; return borroso(np.pad(np.concatenate([x[:, -k:], x, x[:, :k]], 1), ((k, k), (0, 0)), mode="edge"), 2)[k:-k, k:-k]
