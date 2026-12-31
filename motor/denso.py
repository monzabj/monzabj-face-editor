"""Afinado con todos los pixeles: sigue pedacitos de piel de una foto a otra. Como se sabe desde donde se saco cada una,
lo que se corre un pedacito entre dos fotos dice a que profundidad esta. Pesado: es lo que hacen los esfuerzos altos."""
import numpy as np
from . import forma, rapido
from .camara import O
from .forma import BB, F, K, MU, SOLD, UV
from .imagen import borroso, brillo
from .pes import normales

_pts = None


def _puntos(paso):
    """Puntos repartidos parejo sobre la piel (triangulo y baricentricas)."""
    global _pts
    if _pts is None or _pts[0] != paso:
        T = 1024; I, Bz, _ = rapido.triangulos(UV * T - .5, np.zeros(len(UV)), F, T, T); y, x = np.mgrid[0:T:paso, 0:T:paso]; t, b = I[y, x].ravel(), Bz[y, x].reshape(-1, 3); k = t >= 0; t, b = t[k], b[k]; p = (MU[F[t]] * b[..., None]).sum(1)
        k = (p[:, 2] > .055) & (p[:, 1] > 1.578) & (p[:, 1] < 1.735) & (abs(p[:, 0]) < .074); oj = np.linalg.norm(p[:, None] - forma.OJOS[None], axis=2).min(1) > .0155; k &= oj; _pts = (paso, t[k], b[k])
    return _pts[1:]


def preparar(f, s=1.2):
    """Brillo con el contraste local parejo, para que la luz de cada foto no moleste."""
    im = f["im"].astype("f4") / 255 if f["im"].dtype == np.uint8 else f["im"]; L = np.log(brillo(im) + .03); e = np.linalg.norm(np.ptp(f["P"][:, :2], 0)) / 900; g = borroso(L, max(s * e, .6)) if s * e > .7 else L.astype("f4"); return (g - borroso(L, 34 * e)).astype("f4")


def seguir(x):
    """De la foto r a la foto k. Devuelve indices, donde estaba en r, donde aparecio en k, y precision (px)."""
    X, N, r, k, zr, zk, radio, alcance, pasos = x; o = []
    for f, Z in ((r, zr), (k, zk)):
        xy, z = f["cam"].proyectar(X); w, h = f["cam"].wh; d = f["cam"].ojo() - X; c = (N * d).sum(1) / np.linalg.norm(d, axis=1); o.append((xy, c, (z < Z[np.clip(xy[:, 1].round().astype(int), 0, h - 1), np.clip(xy[:, 0].round().astype(int), 0, w - 1)] + .003) & (xy > 12).all(1) & (xy < [w - 13, h - 13]).all(1)))
    ix = np.where(o[0][2] & o[1][2] & (o[0][1] > .42) & (o[1][1] > .42))[0]
    if len(ix) < 30: return None
    P, n = X[ix], N[ix]; a = np.cross(n, [0, 1., 0]); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9; b = np.cross(n, a); g = np.linspace(-radio, radio, 11); U, V = np.meshgrid(g, g); Q = P[:, None] + a[:, None] * U.ravel()[None, :, None] + b[:, None] * V.ravel()[None, :, None]; peso = np.exp(-(U ** 2 + V ** 2).ravel() / (2 * (.6 * radio) ** 2)).astype("f4"); peso /= peso.sum()
    q = r["cam"].proyectar(Q)[0]; A = rapido.muestras(r["g"], q[..., 0], q[..., 1]); A = A - (A * peso).sum(1, keepdims=True); sa = np.sqrt((A * A * peso).sum(1)); q = k["cam"].proyectar(Q)[0]; mm = k["cam"].f / k["cam"].proyectar(P)[1].mean() / 1000; d = np.linspace(-alcance, alcance, pasos) * mm; S = rapido.parecido(A / (sa[:, None] + 1e-5), peso, q[..., 0], q[..., 1], k["g"], d)
    m = S.reshape(len(P), -1).argmax(1); i, j = np.unravel_index(m, (pasos, pasos)); c = S[np.arange(len(P)), i, j]; ok = (i > 0) & (j > 0) & (i < pasos - 1) & (j < pasos - 1) & (c > .72) & (sa > .025); ii = np.arange(len(P)); h = d[1] - d[0]; i, j = np.clip(i, 1, pasos - 2), np.clip(j, 1, pasos - 2)
    gx, gy = (S[ii, i, j + 1] - S[ii, i, j - 1]) / 2, (S[ii, i + 1, j] - S[ii, i - 1, j]) / 2; hx, hy = 2 * c - S[ii, i, j + 1] - S[ii, i, j - 1], 2 * c - S[ii, i + 1, j] - S[ii, i - 1, j]; ok &= (hx > .008) & (hy > .008)
    # el mejor lugar tiene que ganarle claro a los demas
    lejos = (np.abs(np.arange(pasos)[None, :, None] - i[:, None, None]) > 2) | (np.abs(np.arange(pasos)[None, None] - j[:, None, None]) > 2); ok &= c - np.where(lejos, S, -1).reshape(len(P), -1).max(1) > .04
    fino = np.stack([np.clip(gx / np.maximum(hx, 1e-4), -.6, .6), np.clip(gy / np.maximum(hy, 1e-4), -.6, .6)], 1) * h; corr = np.stack([d[j], d[i]], 1) + fino; prec = np.stack([h * np.sqrt(.02 / np.maximum(hx, .008)), h * np.sqrt(.02 / np.maximum(hy, .008))], 1) + .25 * mm
    return ix[ok], o[0][0][ix][ok], (o[1][0][ix] + corr)[ok], prec[ok]


def _parejas(F, cuantas):
    """Cada foto con las mas parecidas en angulo pero no iguales (hace falta algo de diferencia para medir profundidad)."""
    g = np.array([[f["cam"].angulos()[0], f["cam"].angulos()[1]] for f in F]); o = set()
    for k in range(len(F)):
        d = np.hypot(g[:, 0] - g[k, 0], (g[:, 1] - g[k, 1]) * .8); c = [r for r in np.argsort(abs(d - 22)) if 7 < d[r] < 48]
        for r in c[:cuantas]: o.add((int(r), k))
    return sorted(o)


def afinar(a, fotos, vueltas=((9, 3.2, 9), (7, 2., 9), (6, 1.4, 9)), cuantas=3, paso=14, peso=1., mapa=map, aviso=lambda t, x: None, ancla=2.):
    """vueltas: (radio del pedacito, alcance de busqueda) en mm y pasos. Los puntos aprendidos siguen como ancla."""
    fotos = [dict(f) for f in fotos]; t, b = _puntos(paso); grupos = sorted({f["grupo"] for f in fotos}); escala = np.sqrt(14 / max(14, len(fotos))); usados = 0
    for v, (radio, alcance, pasos) in enumerate(vueltas):
        p = forma.malla(a); X = (p[F[t]] * b[..., None]).sum(1); n = (normales(p, F, SOLD)[F[t]] * b[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True); Z = []
        for f in fotos:
            xy, z = f["cam"].proyectar(p); Z.append(rapido.triangulos(xy, z, F, f["cam"].wh[1], f["cam"].wh[0])[2])
            if "g" not in f: f["g"] = preparar(f)
        pares = _parejas(fotos, cuantas); M = list(mapa(seguir, [(X, n, dict(cam=fotos[r]["cam"], g=fotos[r]["g"]), dict(cam=fotos[k]["cam"], g=fotos[k]["g"]), Z[r], Z[k], radio * 1e-3, alcance, pasos) for r, k in pares])); extra = [[] for _ in fotos]; usados = 0
        for (r, k), m in zip(pares, M):
            if m is None: continue
            ix, xr, xk, pr = m; usados += len(ix)
            for q, x, s in ((r, xr, np.maximum(pr, .3)), (k, xk, pr)): extra[q].append((ix, x, s))
        for f, e in zip(fotos, extra):
            tb, bb, cov = forma.puntos_en_malla(f["cam"].angulos()[0]); f["t"], f["b"] = tb, bb; W = forma._pesos_tabla(f, cov) * escala; f["P2"] = f["P"][:, :2]
            if e:
                ix = np.concatenate([q[0] for q in e]); x = np.concatenate([q[1] for q in e]); s = np.concatenate([q[2] for q in e]); w = peso * .55 / np.sqrt(max(len(ix) / 250, 1)) / np.maximum(s, .4) * escala; f["t"], f["b"] = np.r_[tb, t[ix]], np.vstack([bb, b[ix]]); f["P2"] = np.vstack([f["P2"], x]); W = np.concatenate([W, w[:, :, None] * np.eye(2)[None]])
            f["w"] = W
        lg = {g: np.mean([np.log(f["cam"].f) for f in fotos if f["grupo"] == g]) for g in grupos}; a, fotos, _ = forma._resolver(a, fotos, lg, lg, .2, ancla); aviso(f"Comparando píxel por píxel, vuelta {v + 1} de {len(vueltas)}", (v + 1) / len(vueltas))
    for f in fotos: f.pop("g", None)
    return a, fotos, usados
