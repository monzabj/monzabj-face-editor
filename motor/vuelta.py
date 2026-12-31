"""Video dando la vuelta a la cabeza (o la persona girando). La cara dice desde donde se saco cada cuadro mientras se ve;
de atras se siguen pedacitos de pelo, orejas y nuca de un cuadro al siguiente, desde los dos perfiles hacia el medio."""
import copy, os
import numpy as np
from . import ajustes, detector, forma, pes, rapido
from .camara import Camara, giro, ubicar
from .imagen import borroso, brillo, leer
from .pelo import CENTRO, CUERO, direccion

LADO = 960      # tamaño de trabajo de los cuadros
BORDE = .7      # cuanto manda el contorno frente a los puntos seguidos


class Bulto:
    """Forma aproximada de la cabeza con pelo: la cara encontrada y, atras, el craneo promedio inflado."""
    def __init__(s, p, cuero, F_cuero, grosor=14.):
        d = cuero - CENTRO; d /= np.linalg.norm(d, axis=1, keepdims=True); az, el = direccion(cuero); g = grosor * np.clip((el + 35) / 30, .1, 1) * (1 - .8 * (abs(az) < 60) * (el < 25)); s.P = np.vstack([p, cuero + d * g[:, None] * 1e-3]); s.F = np.vstack([forma.F, F_cuero + len(p)]); s.n_cara = len(p); s._norm()

    def _norm(s):
        s.N = pes.normales(s.P, s.F, np.r_[forma.SOLD, np.arange(len(s.P) - s.n_cara) + s.n_cara]); q = ((s.P - CENTRO) * s.N).sum(1); s.N = np.where(((q < 0) & (np.arange(len(s.P)) >= s.n_cara))[:, None], -s.N, s.N)

    def mirar(s, cam):
        """Punto y orientacion de la superficie en cada pixel."""
        xy, z = cam.proyectar(s.P); return rapido.triangulos(xy, np.where(z > .05, z, 1e9), s.F, cam.wh[1], cam.wh[0])


def recortar(pedidos, mapa=map, tandas=1, aviso=lambda x: None):
    """Recortes de todos los cuadros de un video: [(ruta, espejada, guia)]. guia: donde se supone que esta la cabeza (o None).
    Los que salen dudosos se rehacen con los colores aprendidos en todo el video."""
    n = len(pedidos); partes = [k for k in np.array_split(np.arange(n), max(1, min(n // 4, tandas))) if len(k)]; o = [None] * n; todos = Colores()
    for i, (k, (r, si, no)) in enumerate(zip(partes, mapa(_tanda, [[pedidos[j] for j in k] for k in partes]))):
        for j, m in zip(k, r): o[j] = m
        todos.si += si; todos.no += no; aviso(.85 * (i + 1) / len(partes))
    flojos = [i for i in range(n) if o[i] is None or o[i][2] < .85]
    if flojos and todos.revisar():
        for i, m in zip(flojos, mapa(_rehacer, [(pedidos[i], next((o[k][1] for d in (0, 1, -1, 2, -2) if 0 <= (k := i + d) < n and o[k]), pedidos[i][2]), todos) for i in flojos])): o[i] = m or o[i]
    aviso(1.); return o


def _tanda(pedidos):
    """Cuadros seguidos: el lugar de la cabeza en uno sirve para arrancar en el que sigue."""
    o = []; antes = None; colores = Colores()
    for ruta, espejada, guia in pedidos:
        c = antes or guia
        if antes and guia and np.hypot(antes[0] + antes[2] - guia[0] - guia[2], antes[1] + antes[3] - guia[1] - guia[3]) / 2 > .8 * (guia[3] - guia[1]): c = guia
        r = mascara(ruta, espejada, c, colores); o.append(r); antes = r[1] if r else None
    return o, colores.si, colores.no


def _rehacer(x): (ruta, espejada, guia), caja, colores = x; return mascara(ruta, espejada, caja or guia, colores)


class Colores:
    """Colores de la cabeza y del fondo, aprendidos de los cuadros donde el recorte sale seguro."""
    N = 14

    def __init__(s): s.si, s.no, s.listo = np.zeros(s.N ** 3), np.zeros(s.N ** 3), False

    def _casillero(s, im): q = np.clip((im * s.N).astype(int), 0, s.N - 1); return (q[..., 0] * s.N + q[..., 1]) * s.N + q[..., 2]

    def aprender(s, im, p, zona):
        k = s._casillero(borroso(im, 2)); s.si = s.si * .8 + np.bincount(k[zona & (p > .9)], minlength=s.N ** 3); s.no = s.no * .8 + np.bincount(k[zona & (p < .1)], minlength=s.N ** 3); s.revisar()

    def revisar(s): s.listo = s.si.sum() > 2000 and s.no.sum() > 2000; return s.listo

    def cabeza(s, im):
        a, b = s.si / s.si.sum() + 2e-6, s.no / s.no.sum() + 2e-6; return borroso((a / (a + b))[s._casillero(borroso(im, 2))].astype("f4"), 3)


def mascara(ruta, espejada=False, caja=None, colores=None):
    """Pelo, piel de la cara y resto de la persona en un cuadro (a mitad de tamaño, 0 a 255), la caja de la cabeza (x0, y0, x1, y1)
    y que tan seguro es (0 a 1). Si no se sabe donde esta la cabeza se mira dos veces: entero y de cerca."""
    im = leer(ruta, LADO); im = im[:, ::-1].copy() if espejada else im; h, w = im.shape[:2]; cx, cy, lado = w / 2, h / 2, max(h, w) * 1.02; Y, X = np.mgrid[:h, :w]; seguro = 1.
    for k in range(1 if caja else 2):
        if caja: x0, y0, x1, y1 = caja; alto = max(y1 - y0, (x1 - x0) * 1.1); cx, cy, lado = (x0 + x1) / 2, (y0 + y1) / 2 + .08 * alto, alto * 1.95
        z = detector.zonas_en(im, cx, cy, lado); b = z[..., 1] + z[..., 3] > .5; area = .6 * (caja[2] - caja[0]) * (caja[3] - caja[1]) if caja else 0; persona = 1 - z[..., 0]
        if caja:      # adentro de una cabeza no puede haber fondo: si lo hay, el recorte se confundio
            zona = (abs(X - cx) < .62 * alto) & (abs(Y - (y0 + y1) / 2) < .62 * alto); d = ((X - cx) / (.36 * alto)) ** 2 + ((Y - (y0 + y1) / 2) / (.42 * alto)) ** 2 < 1; seguro = float((persona[d] > .5).mean()) if d.any() else 1.
            if seguro > .93 and colores is not None: colores.aprender(im, persona, zona)
            elif seguro < .9 and colores is not None and colores.listo: c = colores.cabeza(im) * zona; persona = np.where(zona, np.maximum(persona, c), persona); seguro = float((persona[d] > .5).mean())
        if b.sum() > max(150, .45 * area): y, x = np.where(b); x0, x1 = np.percentile(x, [1.5, 98.5]); y0, y1 = np.percentile(y, [1, 99])
        elif caja:      # de atras, un pelado o rapado es todo piel: la cabeza es lo de mas arriba
            b = (persona > .5) & (abs(X - cx) < .75 * alto)
            if b.sum() < 150: return None
            filas = np.where(b.sum(1) > .12 * alto)[0]
            if not len(filas): return None
            y0 = float(filas[0]); y1 = y0 + (caja[3] - caja[1]); c = b & (Y < y0 + .55 * alto); x = X[c]
            if len(x) < 50: return None
            x0, x1 = np.percentile(x, [1.5, 98.5])
        else: return None
        caja = (x0, y0, x1, y1)
    m = np.stack([z[..., 1], z[..., 3], np.clip(persona - z[..., 1] - z[..., 3], 0, 1)], -1)      # lo que no es fondo cuenta como persona: una pelada a veces la toma por ropa
    m = m[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)); return np.round(np.clip(m, 0, 1) * 255).astype("u1"), tuple(float(v) for v in caja), seguro


def _guias(c):
    """Caja aproximada de la cabeza en cada cuadro: donde hay cara sale de ella, y en el medio se interpola."""
    v = {}
    for i, x in enumerate(c):
        if "P" not in x or x["conf"] < 7: continue
        k = min(LADO / max(x["wh"]), 1.); P = x["P"][:, :2] * k; alto = 1.38 * np.linalg.norm(P[10] - P[152]); m = P[:468].mean(0) + (P[10] - P[152]) * .14; v[i] = (m[0] - .4 * alto, m[1] - alto / 2, m[0] + .4 * alto, m[1] + alto / 2)
    if not v: return [None] * len(c)
    k = sorted(v); V = np.array([v[i] for i in k]); return [tuple(float(np.interp(i, k, V[:, j])) for j in range(4)) for i in range(len(c))]


class Cuadro:
    """Un cuadro del video, reducido."""
    def __init__(s, ruta, k, espejada=False):
        s.k = k; s.ruta = ruta; s.espejada = espejada; s._im = None; s._wh = None; s.cam = None; s.firme = False; s.g = None; s.masc = None

    @property
    def im(s):
        if s._im is None: im = leer(s.ruta, LADO); s._im = im[:, ::-1].copy() if s.espejada else im; s._wh = s._im.shape[1::-1]
        return s._im

    @property
    def wh(s): return s._wh or s.im.shape[1::-1]

    def __getstate__(s): return {k: v for k, v in s.__dict__.items() if k not in ("rasgos", "_cab")} | dict(_im=None, g=None)      # para mandarlo a otro proceso sin la imagen

    def soltar(s): s._im = s.g = None; s.__dict__.pop("rasgos", None); s.__dict__.pop("_cab", None)

    def en_cabeza(s, xy, con_cuello=True):
        """Que tan seguro es que esos pixeles sean de la cabeza (0 a 1)."""
        if s.masc is None: return np.ones(np.shape(xy)[:-1], "f4")
        if not hasattr(s, "_cab"): m = s.masc.astype("f4") / 255; s._cab = np.ascontiguousarray(np.minimum(m[..., 0] + m[..., 1] + m[..., 2], 1)), np.ascontiguousarray(np.minimum(m[..., 0] + m[..., 1], 1))
        return rapido.muestras(s._cab[0 if con_cuello else 1], xy[..., 0] / 2 - .25, xy[..., 1] / 2 - .25)

    def contraste(s, tam):
        if s.g is None: L = np.log(brillo(s.im) + .04); e = tam / 420; g = borroso(L, .9 * e) if e > .8 else L; s.g = (g - borroso(L, 22 * e)).astype("f4")
        return s.g


def _rasgos(q, bulto, cuantos=520):
    """Lugares con textura para seguir, repartidos en toda la cabeza visible."""
    I, Bz, _ = bulto.mirar(q.cam); h, w = I.shape; tam = q.cam.f / -q.cam.T[2] * .24; g = q.contraste(tam); m = I >= 0; m &= np.roll(m, 6, 0) & np.roll(m, -6, 0) & np.roll(m, 6, 1) & np.roll(m, -6, 1)
    gy, gx = np.gradient(g); r = max(2., tam / 90); a, b, c = borroso((gx * gx).astype("f4"), r), borroso((gy * gy).astype("f4"), r), borroso((gx * gy).astype("f4"), r); e = (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c * c); e[~m] = 0; X_, Y_ = np.meshgrid(np.arange(w), np.arange(h)); e = e * (q.en_cabeza(np.stack([X_, Y_], -1).astype("f4")) > .8) if q.masc is not None else e; e[:14] = e[-14:] = 0; e[:, :14] = e[:, -14:] = 0
    paso = max(4, int(tam / 26)); H, W = h // paso, w // paso; E = e[:H * paso, :W * paso].reshape(H, paso, W, paso).transpose(0, 2, 1, 3).reshape(H, W, -1); k = E.argmax(2); v = np.take_along_axis(E, k[..., None], 2)[..., 0]; i, j = np.where(v > 1e-6)
    y, x = i * paso + k[i, j] // paso, j * paso + k[i, j] % paso; o = np.argsort(-v[i, j])[:cuantos]; y, x = y[o], x[o]; t = bulto.F[I[y, x]]; bz = Bz[y, x][..., None]; X = (bulto.P[t] * bz).sum(1); N = (bulto.N[t] * bz).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; d = q.cam.ojo() - X; c = (N * d).sum(1) / np.linalg.norm(d, axis=1); ok = c > .30; return X[ok], N[ok], np.c_[x, y][ok].astype(float)


def _seguir(a, b, cam_b, X, N, radio=6.5e-3, alcance=5., pasos=11):
    """Busca en el cuadro b los pedacitos del cuadro a. Devuelve (indices, posicion en b, parecido)."""
    d = cam_b.ojo() - X; c = (N * d).sum(1) / np.linalg.norm(d, axis=1); xy, _ = cam_b.proyectar(X); w, h = cam_b.wh; ix = np.where((c > .25) & (xy > 14).all(1) & (xy < [w - 15, h - 15]).all(1))[0]
    if len(ix) < 25: return ix[:0], np.zeros((0, 2)), np.zeros(0)
    P, n = X[ix], N[ix]; u = np.cross(n, [0, 1., .02]); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9; v = np.cross(n, u); g = np.linspace(-radio, radio, 11); U, V = np.meshgrid(g, g); Q = P[:, None] + u[:, None] * U.ravel()[None, :, None] + v[:, None] * V.ravel()[None, :, None]; p = np.exp(-(U ** 2 + V ** 2).ravel() / (2 * (.6 * radio) ** 2)); p = (p / p.sum()).astype("f4")
    tam = b.cam_tam; q = a.cam.proyectar(Q)[0]; A = rapido.muestras(a.contraste(tam), q[..., 0], q[..., 1]); A = A - (A * p).sum(1, keepdims=True); sa = np.sqrt((A * A * p).sum(1)); q = cam_b.proyectar(Q)[0]; px = cam_b.f / -cam_b.T[2] / 1000; ds = np.linspace(-alcance, alcance, pasos) * px
    S = rapido.parecido(A / (sa[:, None] + 1e-5), p, q[..., 0], q[..., 1], b.contraste(tam), ds); m = S.reshape(len(P), -1).argmax(1); i, j = np.unravel_index(m, (pasos, pasos)); r = np.arange(len(P)); c = S[r, i, j]; ok = (i > 0) & (j > 0) & (i < pasos - 1) & (j < pasos - 1) & (c > .66) & (sa > .012); i, j = np.clip(i, 1, pasos - 2), np.clip(j, 1, pasos - 2)
    gx, gy = (S[r, i, j + 1] - S[r, i, j - 1]) / 2, (S[r, i + 1, j] - S[r, i - 1, j]) / 2; hx, hy = 2 * c - S[r, i, j + 1] - S[r, i, j - 1], 2 * c - S[r, i + 1, j] - S[r, i - 1, j]; ok &= (hx > .004) & (hy > .004); fino = np.stack([np.clip(gx / np.maximum(hx, 1e-4), -.6, .6), np.clip(gy / np.maximum(hy, 1e-4), -.6, .6)], 1) * (ds[1] - ds[0]); x = xy[ix] + np.stack([ds[j], ds[i]], 1) + fino; ok &= b.en_cabeza(x) > .5; return ix[ok], x[ok], c[ok]


def _contorno(q, cam, bulto, alcance=30., n=90):
    """Puntos del borde del modelo y donde deberian caer segun el recorte de la foto. El grosor del pelo no se conoce: se descuenta."""
    e = 160 / (cam.f / -cam.T[2] * .24) if cam.T[2] < 0 else 1; e = min(e, 1.); w, h = int(cam.wh[0] * e), int(cam.wh[1] * e); c = Camara(cam.R, cam.T, cam.f * w / cam.wh[0], (w, h)); I, Bz, _ = bulto.mirar(c); m = (I >= 0).astype("f4"); k = cam.wh[0] / w
    if m.sum() < 400: return None
    b = borroso(m, 2.5); gy, gx = np.gradient(b); borde = (m > 0) & ((np.roll(m, 1, 0) + np.roll(m, -1, 0) + np.roll(m, 1, 1) + np.roll(m, -1, 1)) < 4); borde[:3] = borde[-3:] = 0; borde[:, :3] = borde[:, -3:] = 0; y, x = np.where(borde); X = (bulto.P[bulto.F[I[y, x]]] * Bz[y, x][..., None]).sum(1); ok = X[:, 1] > 1.655; y, x, X = y[ok], x[ok], X[ok]
    if len(y) < 30: return None
    o = np.linspace(0, len(y) - 1, min(n, len(y))).astype(int); y, x, X = y[o], x[o], X[o]; g = -np.stack([gx[y, x], gy[y, x]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9; px = cam.f / -cam.T[2] / 1000; d = np.linspace(-alcance, alcance, 61); xy = cam.proyectar(X)[0]; v = q.en_cabeza((xy[:, None] + g[:, None] * (d * px)[None, :, None]).astype("f4"))
    cruce = (v[:, :-1] >= .5) & (v[:, 1:] < .5); hay = cruce.any(1); j = np.where(cruce, abs(d[:-1])[None], 1e9).argmin(1); r = np.arange(len(y)); a, b_ = v[r, j], v[r, j + 1]; D = d[j] + (a - .5) / np.maximum(a - b_, 1e-3) * (d[1] - d[0]); hay |= False
    adentro, afuera = v.min(1) > .5, v.max(1) < .5; D = np.where(adentro, alcance, np.where(afuera, -alcance, D)); ok = hay | adentro | afuera
    if ok.sum() < 25: return None
    D = D[ok]; g, X, xy = g[ok], X[ok], xy[ok]; D = np.clip(D - np.median(D), -alcance, alcance); return X, xy + g * (D * px)[:, None], D


def _tramo(cuadros, bulto, previos, aviso=None):
    """Va ubicando cuadros de a uno. previos: cuadros ya ubicados, del mas viejo al mas nuevo. Devuelve cuantos pudo.
    Se apoya en tres cosas: pedacitos de pelo y piel seguidos, el contorno de la cabeza, y la velocidad que traia."""
    hechos = list(previos); sueltos = 0; ancla = bulto.P[np.linspace(0, len(bulto.P) - 1, 60).astype(int)]
    for n, q in enumerate(cuadros):
        u = hechos[-1]; R = np.eye(3); dT = np.zeros(3); f = u.cam.f; v = next((h for h in hechos[-6:-1] if h.k != u.k), None)
        if v is not None: r = abs(q.k - u.k) / abs(u.k - v.k); R = _potencia(u.cam.R @ v.cam.R.T, r); dT = (u.cam.T - v.cam.T) * r * .7
        pred = cam = Camara(R @ u.cam.R, u.cam.T + dT, f, q.wh); q.cam_tam = f / -cam.T[2] * .24; bien = False
        for vuelta, (alc, pasos) in enumerate(((7., 15), (2.6, 11))):
            XX, xx, ww = [], [], []
            for r in {id(h): h for h in (hechos[-1], hechos[-min(3, len(hechos))], hechos[-min(7, len(hechos))])}.values():
                if not hasattr(r, "rasgos"): r.rasgos = _rasgos(r, bulto)
                X, N, _ = r.rasgos; X, N = (X[:220], N[:220]) if vuelta == 0 else (X, N); ix, x, c = _seguir(r, q, cam, X, N, alcance=alc, pasos=pasos); XX.append(X[ix]); xx.append(x); ww.append(c)
            X, x, w = np.vstack(XX), np.vstack(xx), np.concatenate(ww); px = q.cam_tam / 240; nueva = _acomodar_cuadro(q, cam, pred, bulto, ancla, X, x, w, px)
            e = np.linalg.norm(nueva.proyectar(X)[0] - x, axis=1) / px if len(X) else np.zeros(0); bien = len(X) >= 30 and np.median(e) < 6 and (e < 3).sum() >= 25
            if not bien: nueva = _acomodar_cuadro(q, pred, pred, bulto, ancla, X[:0], x[:0], w[:0], px)
            cam = nueva
        sueltos = 0 if bien or q.masc is not None else sueltos + 1
        if sueltos > 4 or (not bien and q.masc is not None and not _encima(q, cam, bulto)): return n
        q.cam = cam; q.apoyo = int((e < 3).sum()) if bien else 0; hechos.append(q)
        if len(hechos) > 9: hechos[-9].soltar()      # ya no hace falta: que no junte memoria
        if aviso: aviso(n + 1, len(cuadros))
    return len(cuadros)


def _acomodar_cuadro(q, cam, pred, bulto, ancla, X, x, w, px):
    """Camara que mejor explica los puntos seguidos y el contorno, sin alejarse porque si de la prevista."""
    xa = pred.proyectar(ancla)[0]; wa = np.full(len(ancla), 1 / (6. * px)); fuerza = max(w.sum(), 25.)
    for _ in range(3 if q.masc is not None else 1):
        b = _contorno(q, cam, bulto) if q.masc is not None else None
        if b is None: return ubicar(np.vstack([X, ancla]), np.vstack([x, xa]), np.r_[w / (1.2 * px), wa], cam, 20, 1.3)[0]
        n = len(b[0]); wb = np.full(n, np.sqrt(BORDE * fuerza / n) / (3.5 * px)); cam = ubicar(np.vstack([X, b[0], ancla]), np.vstack([x, b[1], xa]), np.r_[w / (1.2 * px), wb, wa], cam, 12, 1.3)[0]
    return cam


def _encima(q, cam, bulto):
    """¿El modelo cae sobre la cabeza?"""
    p = bulto.P[bulto.P[:, 1] > 1.67]; return q.en_cabeza(cam.proyectar(p)[0].astype("f4")).mean() > .6


def _potencia(R, r):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if a < 1e-7: return np.eye(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a)); return giro(v * a * r)


def _entre(a, b, t):
    """Camara intermedia."""
    return Camara(_potencia(b.R @ a.R.T, t) @ a.R, a.T * (1 - t) + b.T * t, np.exp(np.log(a.f) * (1 - t) + np.log(b.f) * t), a.wh)


def _cerrar(cam, falta, t):
    """Corrige una camara sabiendo cuanto le erro el recorrido entero al llegar a la otra punta (falta), en proporcion t."""
    R, dT, e = falta; return Camara(cam.R @ _potencia(R, t), cam.T * np.exp(e * t) + dT * t, cam.f, cam.wh)


def _recorrer(x):
    """Camaras de h partiendo de una punta (previos); si llega a la otra (meta), reparte por el camino lo que le erro."""
    h, previos, meta, bulto = x; fin = copy.copy(meta) if meta is not None else None
    if fin: fin.cam = None; fin.__dict__.pop("rasgos", None)
    todos = [copy.copy(q) for q in h] + ([fin] if fin else []); k = _tramo(todos, bulto, previos); cs = [q.cam for q in todos[:k]]; ap = [q.apoyo for q in todos[:k]]
    if fin is None or k < len(todos) or not cs: return dict(enumerate(cs[:len(h)])), None, ap
    p = np.r_[0, np.cumsum([_grados(b.R @ a.R.T) + .05 for a, b in zip([previos[-1].cam] + cs, cs)])]; p = p[1:] / p[-1]; c = cs[-1]; e = float(np.log(meta.cam.T[2] / c.T[2])); falta = (c.R.T @ meta.cam.R, meta.cam.T - c.T * np.exp(e), e); g = _grados(falta[0])
    return ({x: _cerrar(cs[x], falta, p[x]) for x in range(len(h))} if g < 60 else dict(enumerate(cs[:len(h)]))), (g, e), ap


def _huecos(cuadros):
    n = len(cuadros); o = []; i = 0
    while i < n:
        if cuadros[i].firme: i += 1; continue
        j = i
        while j < n and not cuadros[j].firme: j += 1
        o.append((i, j)); i = j
    return o


def _pedidos(cuadros, bulto):
    """Recorridos que hay que hacer: cada hueco entre caras, en los dos sentidos."""
    o = []
    for i, j in _huecos(cuadros):
        h = cuadros[i:j]; izq = [q for q in cuadros[max(0, i - 8):i] if q.firme]; der = [q for q in cuadros[j:j + 8] if q.firme][::-1]
        if izq: o.append(((i, j, 1), (h, izq, der[-1] if der else None, bulto)))
        if der: o.append(((i, j, -1), (h[::-1], der, izq[-1] if izq else None, bulto)))
    return o


def _juntar(cuadros, pedidos, R):
    """Une los dos sentidos de cada hueco. Devuelve por hueco (cuadros, error de cierre de cada sentido, desacuerdo entre los dos)."""
    por = {}
    for (k, _), (c, cierre, ap) in zip(pedidos, R): por.setdefault(k[:2], {})[k[2]] = ({(x if k[2] > 0 else k[1] - k[0] - 1 - x): v for x, v in c.items()}, cierre)
    o = []
    for (i, j), d in por.items():
        ida, c1 = d.get(1, ({}, None)); vuelta, c2 = d.get(-1, ({}, None)); n = j - i; dif = []
        for x in range(n):
            q = cuadros[i + x]; a, b = ida.get(x), vuelta.get(x); t = (x + 1) / (n + 1); g = _grados(a.R @ b.R.T) if a is not None and b is not None else 180.; dif.append(g); q.dudoso = g > 25
            q.cam = _entre(a, b, t * t * (3 - 2 * t)) if g <= 25 else a if b is None or (a is not None and t < .5) else b
        o.append((n, c1, c2, float(np.median(dif)) if dif else 180.))
    return o


def ubicar_caras(cuadros, caras, p, f):
    """Camaras de los cuadros donde se ve la cara, con la misma distancia focal para todos."""
    for q in cuadros: q.cam = None; q.firme = False
    for x in caras:
        a = x["cam"].angulos()[0]; tb, bb, cov = forma.puntos_en_malla(a); w = np.trace(forma._pesos_tabla(dict(x, peso=1.), cov), axis1=1, axis2=2) / 2; c0 = Camara(x["cam"].R, x["cam"].T * f / x["cam"].f, f, x["cam"].wh); c0.T[:2] = x["cam"].T[:2]; c, _ = ubicar((p[forma.F[tb]] * bb[..., None]).sum(1), x["P"][:, :2], w, c0, 20, 1.5); q = cuadros[x["k"]]
        if abs(c.angulos()[0]) < 52: q.cam, q.firme = c, True
    n = len(cuadros)      # una cara suelta entre cuadros sin cara suele ser una confusion
    for i, q in enumerate(cuadros):
        if q.firme and not any(cuadros[j].firme for j in range(max(0, i - 2), min(n, i + 3)) if j != i): q.firme = False; q.cam = None


def _nota(J):
    """Que tan mal cierra la vuelta (grados): desacuerdo entre sentidos y error al llegar a la otra punta."""
    g = [j for j in J if j[0] >= 6]; n = sum(j[0] for j in g)
    if not n: return 0.
    return sum(j[0] * (j[3] + .5 * np.mean([c[0] + 60 * abs(c[1]) if c else 90 for c in j[1:3] if c or j[3] == 180.] or [90])) for j in g) / n


def resolver(cuadros, caras, p, f, bulto, mapa=None, focos=(1.,), aviso=lambda x: None):
    """Ubica todos los cuadros. focos: factores de distancia focal a probar; gana la que mejor cierra la vuelta. Devuelve (foco, cierres, notas)."""
    mapa = mapa or (lambda f_, x: list(map(f_, x))); casos = []
    for k in focos: qs = [copy.copy(q) for q in cuadros]; ubicar_caras(qs, caras, p, f * k); casos.append((k, qs, _pedidos(qs, bulto)))
    R = mapa(_recorrer, [x for _, _, P in casos for _, x in P]); o = []; i = 0
    for k, qs, P in casos: J = _juntar(qs, P, R[i:i + len(P)]); i += len(P); o.append((_nota(J), k, qs, J))
    n, k, qs, J = min(o, key=lambda x: x[0])
    for a, b in zip(cuadros, qs): a.cam, a.firme, a.dudoso = b.cam, b.firme, getattr(b, "dudoso", False)
    return f * k, J, [(round(x[1], 3), round(x[0], 1)) for x in o]


def _grados(R): return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def afinar(cuadros, bulto, vueltas=5, aviso=lambda x: None):
    """Ajuste conjunto: cada pedacito seguido entre dos cuadros tiene su propia profundidad; se corrigen de a turnos."""
    q = [c for c in cuadros if c.cam is not None]; pares = []
    for i, a in enumerate(q):
        for s in (1, 3, 7):
            if i + s < len(q) and not (a.firme and q[i + s].firme): pares.append((i, i + s))
    M = []
    for n, (i, j) in enumerate(pares):
        a, b = q[i], q[j]; b.cam_tam = b.cam.f / -b.cam.T[2] * .24
        if not hasattr(a, "rasgos"): a.rasgos = _rasgos(a, bulto)
        X, N, x = a.rasgos; ix, xb, c = _seguir(a, b, b.cam, X, N, alcance=3.2, pasos=13); M.append((i, j, a.cam, X[ix], a.cam.proyectar(X[ix])[0], xb, c)) if len(ix) > 20 else None; aviso(.7 * n / len(pares))
    for v in range(vueltas):
        for t in range(len(M)):
            i, j, _, X, xa, xb, c = M[t]; A, B = q[i].cam, q[j].cam      # profundidad que mejor explica las dos vistas, sin alejarse mucho de la superficie
            r = np.c_[(xa - np.array(A.wh) / 2) / A.f * [1, -1], -np.ones(len(xa))] @ A.R; o = A.ojo(); z0 = ((X - o) @ (A.R.T @ [0, 0, -1.])); mejor = None
            for dz in np.linspace(-.016, .016, 13):
                Y = o + r * (z0 + dz)[:, None]; e = (np.linalg.norm(B.proyectar(Y)[0] - xb, axis=1) / (b.cam_tam / 240)) ** 2 + (dz / .008) ** 2
                if mejor is None: mejor, D = e, np.full(len(e), dz)
                else: k = e < mejor; mejor = np.where(k, e, mejor); D = np.where(k, dz, D)
            M[t] = (i, j, A, o + r * (z0 + D)[:, None], xa, xb, c)
        por = [[] for _ in q]
        for i, j, _, X, xa, xb, c in M: por[j].append((X, xb, c)); por[i].append((X, xa, c * .6))
        for n, c in enumerate(q):
            if c.firme or not por[n]: continue
            X = np.vstack([p[0] for p in por[n]]); x = np.vstack([p[1] for p in por[n]]); w = np.concatenate([p[2] for p in por[n]]); c.cam, _ = ubicar(X, x, w / (1.2 * c.cam.f / -c.cam.T[2] / 1000), c.cam, 8, 1.3)
        aviso(.7 + .3 * (v + 1) / vueltas)


# ---------- que pelo tiene ----------
def observar(cuadros, bulto, piel_cam=None):
    """Mapa por direccion de lo que muestran los cuadros: hasta donde llega la cabeza con pelo (mm), cuanto pelo hay y cuanto se vio."""
    from .pelo import NAZ, NEL, EL0
    az = np.radians((np.arange(NAZ) + .5) / NAZ * 360 - 180); el = np.radians(EL0 + 8 * (np.arange(NEL) + .5)); E, A = np.meshgrid(el, az, indexing="ij"); D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3); qs = [q for q in cuadros if q.cam is not None and q.masc is not None and not getattr(q, "dudoso", False)]
    r = np.arange(66, 166, 2.) / 1000; X = CENTRO + D[:, None] * r[None, :, None]; dentro = np.zeros(X.shape[:2]); 
    for q in qs: dentro += q.en_cabeza(q.cam.proyectar(X)[0].astype("f4")) > .5
    dentro /= max(1, len(qs)); ok = dentro >= .93; lejos = np.where(ok.any(1), r[::-1][ok[:, ::-1].argmax(1)], 0)      # el mas lejano que esta adentro del contorno en casi todas las vistas
    lados = _hueco_de_vistas(qs, D); Y = CENTRO + D * np.maximum(lejos, .07)[:, None]; hay, peso, tono = np.zeros(len(D)), np.zeros(len(D)), np.zeros((len(D), 3)); L = lejos.reshape(NEL, NAZ); N = _normales_mapa(Y.reshape(NEL, NAZ, 3))
    for q in qs:
        d = q.cam.ojo() - Y; c = (N * d).sum(1) / np.linalg.norm(d, axis=1); xy = q.cam.proyectar(Y)[0].astype("f4"); h, w = q.masc.shape[:2]; m = rapido.muestras(q.masc.astype("f4") / 255, xy[:, 0] / 2 - .25, xy[:, 1] / 2 - .25); s = m.sum(1); w_ = np.clip((c - .3) / .5, 0, 1) ** 2 * (s > .5); hay += w_ * m[:, 0] / np.maximum(s, .2); peso += w_
        if piel_cam is not None: tono += (w_ * (m[:, 0] > .8))[:, None] * rapido.muestras(q.im, xy[:, 0], xy[:, 1])
    f = lambda x: x.reshape(NEL, NAZ); return dict(lejos=L * 1000, hay=f(np.where(peso > 0, hay / np.maximum(peso, 1e-6), 0)), peso=f(np.clip(peso / 1.5, 0, 1)), borde=f(lados))


def _hueco_de_vistas(qs, D):
    """Cuanto se puede confiar en el contorno en cada direccion: tiene que haber vistas donde esa direccion este justo en el borde."""
    o = np.zeros(len(D))
    for q in qs: d = q.cam.ojo() - CENTRO; d /= np.linalg.norm(d); o = np.maximum(o, 1 - abs(D @ d))
    return np.clip((o - .75) / .2, 0, 1)


def _normales_mapa(Y):
    a = np.roll(Y, -1, 1) - np.roll(Y, 1, 1); b = np.gradient(Y, axis=0); n = np.cross(b, a).reshape(-1, 3); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; d = Y.reshape(-1, 3) - CENTRO; return np.where(((n * d).sum(1) < 0)[:, None], -n, n)


# ---------- para el armado ----------
def _escalar(x, k):
    """Deteccion hecha a un tamaño, pasada a otro."""
    P = x["P"].copy(); P[:, :2] *= k; c = x["cam"]; return dict(x, P=P, cam=Camara(c.R, c.T, c.f * k, (round(c.wh[0] * k), round(c.wh[1] * k))))


def da_la_vuelta(cuadros):
    """¿El video pasa por atras de la cabeza? Busca un tramo largo sin cara (o de perfil) entre partes donde si se ve."""
    v = ["P" in x and abs(x.get("giro", 0)) < 66 for x in cuadros]; m = n = 0
    for i, b in enumerate(v): n = 0 if b else n + 1; m = max(m, n)
    return sum(v) >= 6 and m >= max(8, .12 * len(v))


def de_video(cuadros, p, f0, pool, focos=(1.,), tope=90, decir=lambda t, x: None):
    """cuadros: detecciones del video en orden (con o sin cara). p: malla de la cara, f0: foco (para el tamaño original / lado mayor).
    Devuelve dict con los cuadros ubicados y los datos de la vuelta."""
    n = len(cuadros); ix = np.unique(np.linspace(0, n - 1, min(n, tope)).round().astype(int)); c = [cuadros[i] for i in ix]; caras = []
    t = "Recortando la cabeza en toda la vuelta"; decir(t, .03); G = _guias(c); M = recortar([(x["ruta"], x["espejada"], g) for x, g in zip(c, G)], pool.imap, 2 * pool._processes, lambda x: decir(t, .03 + .47 * x))
    Q = [Cuadro(x["ruta"], i, x["espejada"]) for i, x in enumerate(c)]
    for q, m in zip(Q, M): q.masc = m[0] if m else None
    for i, x in enumerate(c):
        if "P" in x and abs(x["giro"]) < 62 and x["conf"] > 7: e = LADO / max(x["wh"]); caras.append(dict(_escalar(x, min(e, 1.)), k=i))
    if len(caras) < 4: return None
    k = np.load(os.path.join(ajustes.DATOS, "cuero.npz")); B = Bulto(p, k["P"].astype(float), k["F"]); decir("Siguiendo la cabeza por atrás", .55); f, J, notas = resolver(Q, caras, p, f0 * max(caras[0]["cam"].wh), B, lambda g, x: pool.map(g, x, chunksize=1), focos)
    color = pelo_por_color(Q); return dict(color=color, cuadros=Q, foco=f, cierres=J, notas=notas, nota=min(x[1] for x in notas), ubicados=sum(q.cam is not None and not getattr(q, "dudoso", False) for q in Q), de=len(Q))


def de_fotos(F, pool, tope=24):
    """Lo mismo con fotos sueltas: ya se sabe desde donde se saco cada una."""
    F = sorted(F, key=lambda f: -f["nitidez"]); g = {}
    for f in F: g.setdefault(int(f["cam"].angulos()[0] // 15), []).append(f)
    e = []
    while len(e) < tope and any(g.values()): e += [g[k].pop(0) for k in list(g) if g[k]]
    M = pool.map(mascara_, [(f["ruta"], f["espejada"]) for f in e[:tope]]); Q = []
    for i, (f, m) in enumerate(zip(e, M)):
        if m is None: continue
        q = Cuadro(f["ruta"], i, f["espejada"]); k = min(LADO / max(f["cam"].wh), 1.); c = f["cam"]; q.cam = Camara(c.R, c.T, c.f * k, (round(c.wh[0] * k), round(c.wh[1] * k))); q.masc = m[0]; Q.append(q)
    pelo_por_color(Q); return coherentes(Q)


def mascara_(x): return mascara(*x)


BANDA = (1.668, 1.700)      # altura de las orejas


def media_cabeza(P):
    """Ancho (de un lado, en mm) de la cabeza a la altura de las orejas, promedio de los dos lados."""
    P = P[(P[:, 1] > BANDA[0]) & (P[:, 1] < BANDA[1]) & (P[:, 2] < .075) & (P[:, 2] > .0)]; return float((P[:, 0].max() - P[:, 0].min()) / 2 * 1000)


def orejas(cuadros):
    """Lo mismo, medido en los cuadros de frente y de atras. None si las tapa el pelo o no hay cuadros que sirvan."""
    o = []
    for q in cuadros:
        if q.cam is None or q.masc is None or getattr(q, "dudoso", False): continue
        a = q.cam.angulos()[0]
        if not (abs(a) < 12 or abs(a) > 170): continue
        n = []
        for y in np.linspace(*BANDA, 9):
            x = np.linspace(-.125, .125, 251); xy = q.cam.proyectar(np.c_[x, np.full(251, y), np.full(251, .045)])[0].astype("f4"); h, w = q.masc.shape[:2]
            if (xy < 2).any() or (xy[:, 0] > 2 * w - 3).any() or (xy[:, 1] > 2 * h - 3).any(): break
            m = rapido.muestras(q.masc.astype("f4") / 255, xy[:, 0] / 2 - .25, xy[:, 1] / 2 - .25); s = m.sum(1) > .5; k = np.where(s)[0]
            if len(k) < 20: continue
            piel = [m[k[0]:k[0] + 5, 1:].sum(1).mean(), m[k[-1] - 4:k[-1] + 1, 1:].sum(1).mean()]; n.append(((x[k[-1]] - x[k[0]]) / 2 * 1000 / np.cos(np.radians(a)), min(piel)))
        if len(n) >= 6: n = np.array(n); j = n[:, 0].argmax(); n[j, 1] > .45 and o.append(n[j, 0])
    o = [x for x in o if 76 < x < 104]; return float(np.median(o)) if len(o) >= 3 else None      # fuera de eso no es una oreja, es un error


# ---------- el pelo, visto de atras ----------
def _rasgos_color(im):
    im = borroso(im, 2); s = im.sum(-1) + .06; L = np.log(s); r, g = im[..., 0] / s * 6, im[..., 1] / s * 6; return np.stack([np.ones_like(L), L, r, g, L * L, r * r, g * g, L * r, L * g], -1)


def pelo_por_color(cuadros):
    """El recorte se entreno con selfies: de atras confunde el pelo. Aca se aprende de que color son el pelo y la piel en los cuadros
    de frente y de perfil, y con eso se rehace en los de atras. Devuelve que tan distinguibles son (0 a 1)."""
    qs = [q for q in cuadros if q.cam is not None and q.masc is not None]; buenos = [q for q in qs if abs(q.cam.angulos()[0]) < 100]; r = np.random.default_rng(0); X, Y, F = [], [], []
    for n, q in enumerate(buenos[::max(1, len(buenos) // 24)]):
        im = q.im[::2, ::2][:q.masc.shape[0], :q.masc.shape[1]]; m = q.masc[:im.shape[0], :im.shape[1]] / 255.; f = _rasgos_color(im); y = np.arange(im.shape[0])[:, None] < q.cam.proyectar(np.array([[0, 1.60, .05]]))[0][0, 1] / 2      # hasta el cuello, sin la ropa
        for v, k in ((1, m[..., 0] > .82), (0, (m[..., 1] > .82) & y)):
            a, b = np.where(k)
            if len(a) > 200: j = r.integers(0, len(a), 500); X.append(f[a[j], b[j]]); Y.append(np.full(500, v)); F.append(np.full(500, n))
    if len(X) < 6 or len({int(y[0]) for y in Y}) < 2: return 0.
    X, Y, F = np.vstack(X), np.concatenate(Y), np.concatenate(F); med, esc_ = X.mean(0), X.std(0) + 1e-6; med[0], esc_[0] = 0, 1; X = (X - med) / esc_

    def ajustar(X, Y):
        w = np.zeros(X.shape[1])
        for _ in range(12): p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); H = (X * (p * (1 - p) + 1e-4)[:, None]).T @ X + np.eye(len(w)) * 5.; w = w + np.linalg.solve(H, X.T @ (Y - p) - 5. * w)
        return w
    prueba = F % 3 == 0; w = ajustar(X[~prueba], Y[~prueba]); s = X[prueba] @ w; a, b = np.sort(s[Y[prueba] == 1]), s[Y[prueba] == 0]; distingue = float(np.clip(2 * np.searchsorted(a, b).mean() / max(len(a), 1), 0, 1)) if len(a) and len(b) else .5; distingue = 1 - distingue      # 1: nunca se confunden
    if distingue < .5: return distingue
    w = ajustar(X, Y)
    for q in qs:
        g = abs(q.cam.angulos()[0]); k = float(np.clip((g - 80) / 35, 0, 1)) * min(1., (distingue - .4) / .4) * .85
        if k <= 0: continue
        im = q.im[::2, ::2][:q.masc.shape[0], :q.masc.shape[1]]; m = q.masc.astype("f4") / 255; h, w_ = im.shape[:2]; persona = m[:h, :w_].sum(-1).clip(0, 1); p = 1 / (1 + np.exp(-np.clip(((_rasgos_color(im) - med) / esc_) @ w, -12, 12))); p = borroso(p.astype("f4"), 2)
        tope = np.arange(h)[:, None] < q.cam.proyectar(np.array([[0, 1.635, -.03]]))[0][0, 1] / 2      # abajo de la nuca puede haber ropa oscura
        n = (m[:h, :w_, 0] * (1 - k) + p * persona * k) * np.where(tope, 1, 1 - k); m[:h, :w_, 1] *= (1 - k); m[:h, :w_, 0] = np.minimum(n, persona); m[:h, :w_, 2] = np.clip(persona - m[:h, :w_, 0] - m[:h, :w_, 1], 0, 1); q.masc = np.round(m * 255).astype("u1"); q.__dict__.pop("_cab", None)
    return distingue


def coherentes(cuadros):
    """Entre fotos sueltas el pelo cambia (levantado con la mano, gorra, mojado). Se queda con las que coinciden con la mayoria."""
    from .pelo import NAZ, NEL, EL0
    if len(cuadros) < 4: return cuadros
    az = np.radians((np.arange(NAZ) + .5) / NAZ * 360 - 180); el = np.radians(EL0 + 8 * (np.arange(NEL) + .5)); E, A = np.meshgrid(el, az, indexing="ij"); D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3); Y = CENTRO + D * np.array([.080, .112, .100]); H, W = [], []
    for q in cuadros:
        d = q.cam.ojo() - Y; c = (D * d).sum(1) / np.linalg.norm(d, axis=1); xy = q.cam.proyectar(Y)[0].astype("f4"); h, w = q.masc.shape[:2]; m = rapido.muestras(q.masc.astype("f4") / 255, xy[:, 0] / 2 - .25, xy[:, 1] / 2 - .25); dentro = (xy > 4).all(1) & (xy < [2 * w - 6, 2 * h - 6]).all(1); H.append(m[:, 0] / np.maximum(m.sum(1), .3)); W.append(np.clip((c - .35) / .4, 0, 1) * dentro)
    H, W = np.array(H), np.array(W); quien = np.ones(len(H), bool)
    for _ in range(4):
        o = np.argsort(np.where(quien[:, None], H, 9), 0); w = np.take_along_axis(W * quien[:, None], o, 0); a = np.cumsum(w, 0); med = np.take_along_axis(H, np.take_along_axis(o, (a >= .5 * a[-1:]).argmax(0)[None], 0), 0)[0]; ok = (W * quien[:, None] > .2).sum(0) >= 3
        e = np.array([(abs(h - med) * w * ok).sum() / max((w * ok).sum(), 1e-6) if (w * ok).sum() > 5 else 0. for h, w in zip(H, W)]); n = e < max(1.8 * np.median(e[quien]), .09)
        if n.sum() < 3 or (n == quien).all(): break
        quien = n
    return [q for q, b in zip(cuadros, quien) if b]
