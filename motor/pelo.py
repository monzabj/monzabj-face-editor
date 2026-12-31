"""Peinados. Un corte del juego son tiras con mechones pintados, apoyadas sobre un cuero que tambien esta pintado.
Aca se separa cada corte en mechones, se mide por zonas y se arman cortes nuevos con partes de varios."""
import collections, copy, io, os
import numpy as np
from . import ajustes, juego, pes, rapido
from .imagen import borroso, brillo, escalon as esc

N = pes.N; Fmdl = N.FmdlFile
CENTRO = np.array([0, 1.715, .035])
ZONAS = ("arriba", "costados", "nuca")
CUERO = 341                                   # casi todos los cortes comparten este cuero; cada archivo lo guarda en otro orden y se empareja por la textura
NAZ, NEL, EL0 = 48, 19, -62.                  # casilleros de direccion: 7,5 grados cada uno
TEX = ("bsm_alp", "nrm", "srm", "trm")


def direccion(p):
    """Giro (0 = frente, + hacia x) y altura, en grados, vistos desde el centro de la cabeza."""
    d = np.asarray(p, float) - CENTRO; return np.degrees(np.arctan2(d[..., 0], d[..., 2])), np.degrees(np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2])))


def pesos_zona(p, suave=9.):
    """Cuanto es de arriba, de costados y de nuca cada punto (suman 1)."""
    az, el = direccion(p); a = abs(az)
    # el limite de arriba sube del flequillo a la coronilla: en el frente baja hasta la frente, atras queda mas alto
    limite = np.interp(a, [0, 38, 52, 75, 110, 140, 180], [-90, -90, 12, 24, 30, 26, 24]); s = np.clip((el - limite) / suave + .5, 0, 1); s = s * s * (3 - 2 * s)
    n = np.clip((a - 122) / (suave * 1.4) + .5, 0, 1); n = n * n * (3 - 2 * n); return np.stack([s, (1 - s) * (1 - n), (1 - s) * n], -1)


def _uv_cuero():
    if _uv[0] is None: _uv[0] = np.load(os.path.join(ajustes.DATOS, "cuero.npz"))["U"]
    return _uv[0]


_uv = [None, None]


class Corte:
    """Peinado de un jugador."""
    def __init__(s, id_, carpeta=None, chico=0):
        s.id = str(id_); s.chico = chico; s.carpeta = carpeta or juego.carpeta_cara(id_, destino=False)
        if not s.carpeta: raise ValueError(f"El jugador {id_} no tiene cara propia en el juego.")
        s.p = pes.Paquete(s.carpeta, bool(chico)); H = s.p.pelo
        if s.p.cuero is None: raise ValueError("Ese corte no trae el cuero cabelludo separado.")
        s.cP, s.cU, s.cF = H.positions[s.p.cuero].astype(float), H.uvs[s.p.cuero].astype(float), H.faces[s.p.cuero]; s.mallas = []
        s.cI = np.lexsort(np.round(s.cU, 4).T); inv = np.empty(len(s.cI), int); inv[s.cI] = np.arange(len(s.cI)); s.cP, s.cU, s.cF = s.cP[s.cI], s.cU[s.cI], inv[np.asarray(s.cF)]      # cI: a que punto del archivo corresponde cada uno
        for i, m in enumerate(H.meshes):
            n = m.materialInstance.name.split(".")[0]
            if n in ("fox_hair_mat", "fox_hair_transfer_mat", "fox_hair_decal_mat", "fox_head_shell_mat") and len(H.faces[i]):
                P = H.positions[i].astype(float); F = np.asarray(H.faces[i]); c = P[F].mean(1)
                if n != "fox_head_shell_mat": F = F[~((c[:, 1] < 1.678) & (c[:, 2] > .05)) & (np.linalg.norm(c - CENTRO, axis=1) < .30)]      # sin barba ni patillas largas: eso lo pone la cara de la persona
                if not len(F): continue
                s.mallas.append(dict(i=i, tipo=n, P=P, U=H.uvs[i].astype(float), F=F, propia=any("hair" in t.filename.lower() for _, t in m.materialInstance.textures)))
        s.unible = len(s.cP) == CUERO and np.abs(s.cU - _uv_cuero()).max() < 2e-3

    def es_barba(s, m): return m["tipo"].startswith("fox_hair_transfer") and m["P"][:, 1].max() < 1.668 and np.median(m["P"][:, 2]) > .08

    def textura(s, cual, canales="rgba"):
        t = s.p.textura("hair_parts_" + cual); return None if not t else pes.ftex_chica(t, 512 * s.chico) if s.chico else pes.ftex_a_imagen(t, canales)


    def separado(s, m):
        """(mechon de cada triangulo, donde nace cada uno). Tarda un poco: se guarda."""
        if "g" not in m: m["g"] = mechones(m["P"], m["F"]); m["r"] = raices(m["P"], m["F"], m["g"], s.cP)
        return m["g"], m["r"]

    def color(s):
        """Color medio de los mechones."""
        if not hasattr(s, "_color"): t = s.textura("bsm_alp"); m = t[..., 3] > .5 if t is not None else None; s._color = np.maximum(t[m][:, :3].mean(0), .015).astype("f4") if t is not None and m.any() else np.full(3, .12, "f4")
        return s._color

    def color_pintado(s):
        """Color medio del pelo rapado (el que va pintado sobre el cuero)."""
        if not hasattr(s, "_cpint"): t = s.rapado(); m = t[..., 3] > .6; s._cpint = np.maximum(np.median(t[m][:, :3], 0), .015).astype("f4") if m.sum() > 300 else s.color()
        return s._cpint

    def rapado(s):
        """Textura de la cara con la transparencia cambiada por cuanto pelo hay pintado. En unos cortes el alfa lo dice; en otros
        el pelo rapado esta pintado sobre la piel y hay que deducirlo de lo oscuro que es."""
        if hasattr(s, "_rapado"): return s._rapado
        from .piel import Lienzo, _a
        T = 256 * s.chico if s.chico else 1024; t = s.p.textura("face_bsm_alp"); t = _a(pes.ftex_chica(t, T) if s.chico else pes.ftex_a_imagen(t), T).copy(); li = Lienzo(T); L = brillo(t[..., :3]); piel = li.hit & (li.ax > .025) & (li.ax < .05) & (li.y > 1.66) & (li.y < 1.69) & (li.z > .09); lp = float(np.median(L[piel])); cu = li.mapa(s.cU, s.cF, np.c_[s.cP[:, 1], s.cP[:, 2]].astype("f4")); arriba = cu[1] & (cu[0][..., 0] > 1.70)
        lo = float(np.percentile(L[arriba], 12)) if arriba.any() else .1; lo = min(lo, .55 * lp); d = np.clip((.90 * lp - L) / max(.90 * lp - lo, .05), 0, 1); frente = esc(1.740, 1.752, li.y); lado = 1 - esc(0, .2, li.g(li.oreja.astype("f4"), 3)); cara = li.hit & ~cu[1]; d = borroso(d.astype("f4"), 1.2) if T > 512 else d
        # en la cara lo oscuro puede ser sombra o barba: si el alfa dice donde hay pelo, solo cuenta lo muy oscuro; si no, lo oscuro cerca de la patilla. Nunca las cejas
        dice = arriba.any() and np.median(t[..., 3][arriba]) > .5 and np.median(t[..., 3][piel]) < .1; a = t[..., 3] * np.where(cara, np.maximum(frente, esc(.055, .063, li.ax) * esc(1.668, 1.680, li.y)) * lado, 1)
        u = .55 if dice else .2
        t[..., 3] = np.maximum(a, np.where(cara, np.clip((d - u) / (1 - u), 0, 1) * np.maximum(frente, esc(.058, .068, li.ax) * esc(1.668, 1.684, li.y) * (1 - esc(.080, .108, li.z))) * lado, d))
        k = 9 * T / 1024; h = li.g((cu[1] & ~li.hit).astype("f4"), k); h = 4 * h * (1 - h) * (li.hit | cu[1]) * lado; t[..., 3] = t[..., 3] * (1 - h) + li.g(t[..., 3], k) * h      # que no se note donde termina el cuero y empieza la cara
        y, z = np.where(cu[1], cu[0][..., 0], li.y), np.where(cu[1], cu[0][..., 1], li.z); cuello = esc(0, .020, y - np.interp(z, [-.030, -.005, .035], [1.578, 1.592, 1.650]).astype("f4"))      # mas abajo es la sombra del cuello, no pelo
        # en la textura el rapado ya viene mezclado con la piel de ese jugador: se despeja el color del pelo solo
        c = np.median(t[..., :3][piel], 0); a = t[..., 3:]; puro = np.clip((t[..., :3] - (1 - a) * c) / np.maximum(a, .08), 0, 1); puro *= np.minimum(1, 1.5 * brillo(s.color()) / np.maximum(brillo(puro), 1e-3))[..., None]; lc = max(float(brillo(s.color())), .01); tono = (lc + (s.color() - lc) * min(1, lc / .08)) * np.clip(brillo(puro) / lc, .4, 1.5)[..., None]; w = np.clip((a - .75) / .2, 0, 1); t[..., :3] = puro * w + tono * (1 - w)      # donde hay poco pelo el color despejado es puro ruido: ahi vale solo el brillo
        t[..., 3] *= cuello; s._rapado = t; return t


def teñir(rgb, de, a, fuerza=.85):
    """Lleva un pelo de un color a otro conservando sus luces y sombras (multiplicar canal por canal lo deja verdoso)."""
    L = brillo(rgb)[..., None] / max(float(brillo(de)), .01); a = np.asarray(a, "f4"); k = float(brillo(a)) / max(float(brillo(de)), .01); return np.clip(fuerza * a * L ** .92 + (1 - fuerza) * rgb * k, 0, 1)


def mechones(P, F):
    """Numero de mechon (tira suelta) de cada triangulo."""
    w = pes.soldar(P); padre = np.arange(len(P))

    def raiz(i):
        while padre[i] != i: padre[i] = padre[padre[i]]; i = padre[i]
        return i
    for a, b, c in w[F]:
        ra, rb, rc = raiz(a), raiz(b), raiz(c); padre[rb] = ra; padre[raiz(rc)] = ra
    r = np.array([raiz(i) for i in w]); return np.unique(r[F[:, 0]], return_inverse=True)[1]


def raices(P, F, m, cuero):
    """Donde nace cada mechon: su punto mas pegado al cuero."""
    n = m.max() + 1; d = np.sqrt(((P[:, None] - cuero[None]) ** 2).sum(2)).min(1); o = np.empty((n, 3))
    for k in range(n): v = np.unique(F[m == k]); q = v[d[v] <= np.percentile(d[v], 25) + 1e-6]; o[k] = P[q].mean(0)
    return o


def acomodar(P, cuero_de, cuero_a, vecinos=8):
    """Pasa mechones de una cabeza a otra: cada punto se mueve lo mismo que el cuero que tiene debajo."""
    d = ((P[:, None] - cuero_de[None]) ** 2).sum(2); k = np.argpartition(d, vecinos, 1)[:, :vecinos]; w = 1 / (np.take_along_axis(d, k, 1) + 4e-5) ** 1.5; w /= w.sum(1, keepdims=True); return P + ((cuero_a - cuero_de)[k] * w[..., None]).sum(1)


def retocar(P, cuero, flequillo=0., volumen=0.):
    """flequillo: mm que baja (+) o sube (-) el pelo que cae sobre la frente. volumen: % mas o menos de altura arriba."""
    if volumen:
        d = ((P[:, None] - cuero[None]) ** 2).sum(2); k = np.argpartition(d, 6, 1)[:, :6]; w = 1 / (np.take_along_axis(d, k, 1) + 4e-5) ** 1.5; w /= w.sum(1, keepdims=True); q = (cuero[k] * w[..., None]).sum(1); P = P + (P - q) * (volumen / 100 * esc(1.75, 1.79, P[:, 1]))[:, None]
    if flequillo: w = (1 - esc(1.755, 1.800, P[:, 1])) * esc(.060, .105, P[:, 2]) * (1 - esc(.055, .080, abs(P[:, 0]))) * flequillo * 1e-3; P = P + np.stack([0 * w, -w, .22 * w], 1)
    return P


# ---------- medir un corte ----------
def casillero(p):
    az, el = direccion(p); return np.floor((az + 180) / 360 * NAZ).astype(int) % NAZ, np.clip(np.floor((el - EL0) / 8).astype(int), 0, NEL - 1)


def medir(c, puntos_por_mechon=3):
    """Mapa por direccion: hasta donde llega el pelo (mm desde el centro), cuanto tapa, y cuanto cuero esta pintado."""
    lejos, tapa, cant = np.zeros((NEL, NAZ)), np.zeros((NEL, NAZ)), np.zeros((NEL, NAZ)); g = (np.arange(6) + .5) / 6; u, v = np.meshgrid(g, g); k = u + v < 1; u, v = u[k], v[k]; tex = None
    for m in c.mallas:
        if m["tipo"] == "fox_head_shell_mat" or c.es_barba(m) or not m["propia"]: continue
        if tex is None: tex = c.textura("bsm_alp")
        if tex is None: break
        T = m["P"][m["F"]]; Q = T[:, None, 0] * (1 - u - v)[None, :, None] + T[:, None, 1] * u[None, :, None] + T[:, None, 2] * v[None, :, None]; T = m["U"][m["F"]]; q = T[:, None, 0] * (1 - u - v)[None, :, None] + T[:, None, 1] * u[None, :, None] + T[:, None, 2] * v[None, :, None]
        a = rapido.muestras(tex[..., 3], q[..., 0] * tex.shape[1] - .5, q[..., 1] * tex.shape[0] - .5); t = m["P"][m["F"]]; area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2 / len(u); ok = a > .35; Q2 = Q[ok]; i, j = casillero(Q2); r = np.linalg.norm(Q2 - CENTRO, axis=1) * 1000
        o = np.argsort(r); L = np.zeros(NEL * NAZ); L[j[o] * NAZ + i[o]] = r[o]; lejos = np.maximum(lejos, L.reshape(NEL, NAZ)); np.add.at(cant, (j, i), (a * area[:, None])[ok])
    # area que ocupa cada casillero a la altura del cuero, para saber si esta tapado
    el = np.radians(EL0 + 8 * (np.arange(NEL) + .5)); casilla = (.095 * np.radians(8)) * (.095 * np.cos(el) * 2 * np.pi / NAZ); tapa = np.clip(cant / np.maximum(casilla[:, None], 2e-5) / 1.6, 0, 1)
    f = pes.ftex_a_imagen(c.p.textura("face_bsm_alp")); k = max(1, f.shape[0] // 1024); f = np.ascontiguousarray(f[::k, ::k]) if k > 1 else f; q = _uv_piel(); lp = float(np.median(brillo(rapido.muestras(f[..., :3], q[:, 0] * f.shape[1] - .5, q[:, 1] * f.shape[0] - .5))))
    t = c.cU[c.cF]; q = t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None] + t[:, None, 2] * v[None, :, None]; m = rapido.muestras(f, q[..., 0] * f.shape[1] - .5, q[..., 1] * f.shape[0] - .5); L = brillo(m[..., :3]); lo = min(float(np.percentile(L, 12)), .55 * lp); a = np.maximum(m[..., 3], np.clip((.90 * lp - L) / max(.90 * lp - lo, .05), 0, 1))
    t = c.cP[c.cF]; Q = t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None] + t[:, None, 2] * v[None, :, None]; i, j = casillero(Q); pint, n = np.zeros((NEL, NAZ)), np.zeros((NEL, NAZ)); np.add.at(pint, (j, i), a); np.add.at(n, (j, i), 1); return lejos, tapa, np.where(n > 0, pint / np.maximum(n, 1), 0), radio_cuero(c.cP, c.cF)


def _uv_piel():
    """Coordenadas de textura de la mejilla, para saber de que color es la piel."""
    if _uv[1] is None: from . import forma; P = forma.MU; k = (abs(P[:, 0]) > .025) & (abs(P[:, 0]) < .05) & (P[:, 1] > 1.655) & (P[:, 1] < 1.69) & (P[:, 2] > .08); _uv[1] = forma.UV[k].astype(float)
    return _uv[1]


def radio_cuero(P, F):
    """Distancia del centro al cuero en cada casillero (mm); 0 donde no hay cuero."""
    g = (np.arange(6) + .5) / 6; u, v = np.meshgrid(g, g); k = u + v < 1; u, v = u[k], v[k]; t = P[F]; Q = t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None] + t[:, None, 2] * v[None, :, None]; i, j = casillero(Q); r = np.linalg.norm(Q - CENTRO, axis=-1) * 1000; a, n = np.zeros((NEL, NAZ)), np.zeros((NEL, NAZ)); np.add.at(a, (j, i), r); np.add.at(n, (j, i), 1); return np.where(n > 0, a / np.maximum(n, 1), 0)


# ---------- armar un corte con partes ----------
class Mezcla:
    """Corte hecho con el de arriba de uno, los costados de otro y la nuca de otro. partes: {'arriba': id, 'costados': id, 'nuca': id}.
    Los de arriba caen por encima de los costados, como en una cabeza de verdad: por eso los costados siguen un poco por debajo."""
    PISAR = dict(arriba=0., costados=13., nuca=10.)      # grados que cada zona se mete debajo de las otras

    def __init__(s, partes, cuero=None, color=None, flequillo=0., volumen=0., chico=0):
        """cuero: puntos del cuero al que hay que acomodarlo (341). color: rgb que tienen que tener todas las partes (None: el de arriba)."""
        s.partes = {z: str(partes[z]) for z in ZONAS}; s.cortes = {}
        for i in dict.fromkeys(s.partes.values()): s.cortes[i] = _corte(i, chico)
        for i, c in s.cortes.items():
            if not c.unible and len(s.cortes) > 1: raise ValueError(f"El corte de {i} tiene otra estructura y no se puede mezclar con otros.")
        a = s.cortes[s.partes["arriba"]]; s.cuero = a.cP if cuero is None else np.asarray(cuero, float); s.cU, s.cF = a.cU, a.cF; s.orden = list(s.cortes); s.color = np.asarray(a.color() if color is None else color, "f4"); s.tocar = color is not None or len(s.cortes) > 1; s.piezas = []; s.capas = []; s._todas = []
        capa = next((s.partes[z] for z in ("costados", "nuca", "arriba") if any(m["tipo"] == "fox_head_shell_mat" and _solo_cara(s.cortes[s.partes[z]], m) for m in s.cortes[s.partes[z]].mallas)), None)
        for i, c in s.cortes.items():
            zs = [z for z in ZONAS if s.partes[z] == i]
            for m in c.mallas:
                if c.es_barba(m): continue
                P = retocar(acomodar(m["P"], c.cP, s.cuero), s.cuero, flequillo, volumen) if len(c.cP) == len(s.cuero) else m["P"]
                if not m["propia"] or m["tipo"] == "fox_head_shell_mat":
                    if i == capa and _solo_cara(c, m): s.capas.append(dict(m, P=P, corte=c))
                    continue
                k = np.ones(len(m["F"]), bool)
                if len(zs) < 3:
                    g, r = c.separado(m); v = np.max([s._en_zona(r, z) for z in zs], 0); k = v[g]; s._todas.append((i, m, P, g, v, zs))
                    continue
                s.piezas.append(dict(P=P, U=m["U"], F=m["F"], corte=c, i=m["i"]))
        s._sin_huecos()

    def _sin_huecos(s):
        """Donde se juntan dos cortes puede faltar pelo (cada uno lo resolvia con mechones que no entraron). Se compara cuanto pelo
        habia en cada lugar en los originales con cuanto quedo, y se agregan los mechones que tapan lo que falta."""
        if not s._todas: return
        n = NEL * NAZ; quiero, hay = np.zeros(n), np.zeros(n); A = []
        for i, m, P, g, v, zs in s._todas:
            t = P[m["F"]]; c = t.mean(1); a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; x, y = casillero(c); b = y * NAZ + x; w = pesos_zona(c)[:, [ZONAS.index(z) for z in zs]].sum(1); np.add.at(quiero, b, a * w); np.add.at(hay, b, a * v[g]); A.append((a, b))
        for (i, m, P, g, v, zs), (a, b) in zip(s._todas, A):
            falta = np.clip(quiero * .9 - hay, 0, None); total = np.bincount(g, a, len(v)); util = np.bincount(g, a * np.clip(falta[b] / np.maximum(quiero[b], 1e-9), 0, 1), len(v)) / np.maximum(total, 1e-12)
            for k in np.argsort(-util):
                if util[k] < .3: break
                if v[k]: continue
                q = g == k; f = np.clip(quiero[b[q]] * .9 - hay[b[q]], 0, None) / np.maximum(quiero[b[q]], 1e-9)
                if (a[q] * np.clip(f, 0, 1)).sum() > .25 * total[k]: v[k] = True; np.add.at(hay, b[q], a[q])
            k = v[g]
            if k.any(): s.piezas.append(dict(P=P, U=m["U"], F=m["F"][k], corte=s.cortes[i], i=m["i"]))

    def _en_zona(s, r, z):
        az, el = direccion(r); p = s.PISAR[z]
        if z == "arriba": return pesos_zona(r)[:, 0] >= .5
        q = CENTRO + _girar(r - CENTRO, -p if z == "costados" else 0, el); w = pesos_zona(q)      # correr el limite para que se superpongan
        if z == "nuca": q = CENTRO + _girar(r - CENTRO, -p, el, (abs(az) + p) / np.maximum(abs(az), 1)); w = pesos_zona(q); return w[:, 2] >= .5
        return (w[:, 1] >= .5) | (pesos_zona(CENTRO + _girar(r - CENTRO, -p, el, (np.maximum(abs(az) - p, 1)) / np.maximum(abs(az), 1)))[:, 1] >= .5)

    # ---- lo que necesita el dibujo y el paquete ----
    def cuero_pintado(s, T):
        """Color y transparencia del rapado (en la textura de la cara), fundiendo las zonas. Tercer valor: donde hay que ponerlo."""
        from .piel import _a, Lienzo
        li = Lienzo(T); q, hc = li.mapa(s.cU, s.cF, s.cuero.astype("f4")); X = np.where(hc[..., None], q, np.stack([li.x, li.y, li.z], -1)); w = pesos_zona(X, 16.); cara = li.hit & ~hc & (li.y > 1.668) & ~((li.ax < .060) & (li.y < 1.737) & (li.z > .09)) & (li.g(li.oreja.astype("f4"), 3) < .1); donde = hc | cara; o = np.zeros((T, T, 4), "f4")
        for i, c in s.cortes.items():
            t = _a(c.rapado(), T); t = np.concatenate([teñir(t[..., :3], c.color_pintado(), s.color), t[..., 3:]], -1) if s.tocar else t; o += t * sum(w[..., k] for k, z in enumerate(ZONAS) if s.partes[z] == i)[..., None]
        fuera = ~(li.hit | hc); lleno = li.gm(o, donde, 5); return np.where(donde[..., None], o, np.where((fuera & (li.g(donde.astype("f4"), 5) > .02))[..., None], lleno, 0)), li.g(donde.astype("f4"), 2), li

    def _ranuras(s): return [i for i in s.orden if any(p["corte"] is s.cortes[i] for p in s.piezas)]

    def atlas(s, cual):
        """Las texturas de mechones de cada corte, una debajo de la otra (o la original si es un corte solo)."""
        o = []; vivos = s._ranuras()
        for i in vivos:
            c = s.cortes[i]; f = c.p.textura("hair_parts_" + cual); im = None if not f else pes.relieve_a_imagen(f) if cual == "nrm" else pes.ftex_a_imagen(f)
            if im is None: im = np.ones((8, 8, 4), "f4") * (dict(nrm=[.5, .5, 1, 1]).get(cual, [.3, .3, .3, 1]))
            if cual == "bsm_alp" and s.tocar: im = np.concatenate([teñir(im[..., :3], c.color(), s.color), im[..., 3:]], -1)
            o.append(im.astype("f4"))
        if len(o) <= 1: return o[0] if o else None
        W = max(x.shape[1] for x in o); H = max(W // 4, 64); n = 2 if len(o) == 2 else 4; A = np.zeros((n * H, W, 4), "f4"); A[..., :3] = np.mean([x[..., :3].mean((0, 1)) for x in o], 0)
        for k, x in enumerate(o): A[k * H:(k + 1) * H] = _a_medida(x, H, W)
        return A

    def uv(s, p):
        """Coordenada de textura de una pieza dentro del atlas."""
        v = s._ranuras()
        if len(v) <= 1: return p["U"]
        n = 2 if len(v) == 2 else 4; return np.c_[p["U"][:, 0], (np.clip(p["U"][:, 1], .003, .997) + v.index(p["corte"].id)) / n]

    def dibujable(s):
        """(puntos, uv, triangulos, textura) para la vista."""
        if not s.piezas: return None
        P, U, F, o = [], [], [], 0
        for p in s.piezas: P.append(p["P"]); U.append(s.uv(p)); F.append(p["F"] + o); o += len(p["P"])
        return np.vstack(P), np.vstack(U), np.vstack(F), s.atlas("bsm_alp")

    def modelo(s, id_, carpeta_tex):
        """hair_high.fmdl nuevo. carpeta_tex: donde van a estar sus texturas dentro del juego."""
        a = s.cortes[s.partes["arriba"]]; H = a.p.pelo; f = Fmdl(); huesos = {}; f.bones = []

        def hueso(b):
            if b is None: return None
            if b.name not in huesos: q = Fmdl.Bone(); q.name, q.boundingBox, q.localPosition, q.globalPosition = b.name, b.boundingBox, b.localPosition, b.globalPosition; huesos[b.name] = q; q.parent = hueso(b.parent); q.children = []; (q.parent.children.append(q) if q.parent else None); f.bones.append(q)
            return huesos[b.name]

        def malla(m0, tri, P, U, mat, de=None):
            m = Fmdl.Mesh(); m.materialInstance = mat; m.alphaFlags, m.shadowFlags, m.vertexFields = m0.alphaFlags, m0.shadowFlags, m0.vertexFields; m.extensionHeaders = set(); g = Fmdl.BoneGroup(); mapa = {}
            for t in tri:
                vs = []
                for i in t:
                    if i not in mapa:
                        v0 = m0.vertices[i if de is None else de[i]]; v = Fmdl.Vertex(); v.position = Fmdl.Vector3(*map(float, P[i])); v.normal, v.tangent, v.color = v0.normal, v0.tangent, v0.color; v.uv = [Fmdl.Vector2(float(U[i][0]), float(U[i][1]))] + list(v0.uv[1:]); v.boneMapping = {hueso(b): w for b, w in v0.boneMapping.items()} if v0.boneMapping else v0.boneMapping
                        for b in (v.boneMapping or {}):
                            if b not in g.bones: g.bones.append(b)
                        mapa[i] = v; m.vertices.append(v)
                    vs.append(mapa[i])
                m.faces.append(Fmdl.Face(*vs))
            m.boneGroup = g if m0.boneGroup is not None else None; return m
        mats, fuera = [], {}

        def material(m0, propio):
            k = (id(m0), propio)
            if k not in fuera:
                q = copy.copy(m0); q.textures = []
                for rol, t in m0.textures:
                    x = Fmdl.Texture(); x.filename, x.directory = t.filename, t.directory
                    if "/face/real/" in t.directory.replace("\\", "/").lower(): x.directory = carpeta_tex      # todo lo propio de una cara queda en la carpeta nueva
                    q.textures.append((rol, x))
                q.name = m0.name.split(".")[0]; fuera[k] = q; mats.append(q)
            return fuera[k]
        mallas = [malla(H.meshes[a.p.cuero], a.cF, s.cuero, a.cU, material(H.meshes[a.p.cuero].materialInstance, True), a.cI)]; mh = None
        for p in s.piezas:
            m0 = p["corte"].p.pelo.meshes[p["i"]]; mh = mh or material(m0.materialInstance, True); mallas.append(malla(m0, p["F"], p["P"], s.uv(p), mh if m0.materialInstance.shader == mh.shader and m0.materialInstance.technique == mh.technique else material(m0.materialInstance, True)))
        for c in s.capas: m0 = c["corte"].p.pelo.meshes[c["i"]]; mallas.append(malla(m0, c["F"], c["P"], c["U"], material(m0.materialInstance, True)))
        f.materialInstances = mats; f.meshes = mallas; f.extensionHeaders = set(); g0 = H.groups[0]; g = Fmdl.MeshGroup(); g.name, g.visible, g.boundingBox = g0.name, g0.visible, None; g.meshes = mallas; g.children = []; g.extensionHeaders = set(); P = np.vstack([[[v.position.x, v.position.y, v.position.z] for v in m.vertices] for m in mallas]); lo, hi = P.min(0) - .01, P.max(0) + .01
        g.boundingBox = Fmdl.BoundingBox(Fmdl.Vector4(*map(float, lo), 1.), Fmdl.Vector4(*map(float, hi), 1.)); f.meshGroups = [g]; import tempfile
        with tempfile.NamedTemporaryFile(suffix=".fmdl") as t: f.writeFile(t.name); b = open(t.name, "rb").read()
        N.Modelo(b); return b


def _girar(d, sube, el, k_az=None):
    """Mueve direcciones: 'sube' grados de altura y k_az multiplica el giro."""
    r = np.linalg.norm(d, axis=1); az = np.arctan2(d[:, 0], d[:, 2]) * (1 if k_az is None else k_az); e = np.radians(np.clip(el + sube, -89, 89)); return np.stack([r * np.cos(e) * np.sin(az), r * np.sin(e), r * np.cos(e) * np.cos(az)], 1)


def _a_medida(im, H, W):
    if im.shape[:2] == (H, W): return im
    ky, kx = im.shape[0] / H, im.shape[1] / W; X, Y = np.meshgrid((np.arange(W) + .5) * kx - .5, (np.arange(H) + .5) * ky - .5); k = max(kx, ky); return rapido.muestras(borroso(im, k * .4) if k > 1.2 else im, X, Y)


def _solo_cara(c, m): return any(r.startswith("Base_Tex_SRGB") and t.filename.lower().startswith("face_") for r, t in c.p.pelo.meshes[m["i"]].materialInstance.textures)


_cache = collections.OrderedDict()


def _corte(i, chico=0):
    k = (i, chico)
    if k not in _cache:
        _cache[k] = Corte(i, chico=chico)
        while len(_cache) > 12: _cache.popitem(last=False)
    return _cache[k]


def guardar_mezcla(M, base, destino, igual=None, pelado=False):
    """Guarda el corte como si fuera la cara de un jugador mas: la cabeza de 'base' con este pelo. Asi el resto de la app lo usa igual."""
    import shutil
    from . import paquete
    from .piel import _a
    c0 = M.cortes[M.partes["arriba"]]; tmp = destino + ".armando"; shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(igual or base.carpeta, tmp, copy_function=shutil.copyfile); arch = os.path.join(tmp, pes.WIN); orig = open(arch, "rb").read(); a = N.abrir_fpk(orig)
    ruta = next(t.directory for m in base.p.pelo.meshes for _, t in m.materialInstance.textures if t.filename.lower().startswith("face_bsm")); a.entries["hair_high.fmdl"] = M.modelo(base.id, ruta); w = a.write(False); open(arch, "wb").write(N.como_estaba(w, orig))
    if igual: shutil.rmtree(destino, ignore_errors=True); os.rename(tmp, destino); return destino      # mismas partes, solo cambio la forma: las texturas ya estan
    d = os.path.dirname(os.path.join(tmp, os.path.relpath(base.p.textura("face_bsm_alp"), base.carpeta)))
    for f in os.listdir(d):
        if f.lower().startswith(("hair_", "hair2_")): os.remove(os.path.join(d, f))
    for t in TEX:
        im, molde = M.atlas(t), c0.p.textura("hair_parts_" + t)
        if im is None or molde is None: continue
        x = paquete.dds_color(im[..., :3], im[..., 3]) if t == "bsm_alp" else paquete.dds_relieve(im[..., 0] * 2 - 1, im[..., 1] * 2 - 1) if t == "nrm" else paquete.dds_liso(im[..., :3]); paquete._poner(os.path.join(d, f"hair_parts_{t}.ftex"), molde, x, dict(bsm_alp="SRGB", nrm="NORMAL").get(t, "LINEAR"))
    # el rapado va pintado en la textura de la cara
    f = os.path.join(d, os.path.basename(base.p.textura("face_bsm_alp"))); B = pes.ftex_a_imagen(f); T = 1024; B = _a(B, T); cp, donde, li = M.cuero_pintado(T); donde = donde[..., None]; cp = cp * [1, 1, 1, 0] if pelado else cp; q = _uv_piel(); piel = np.median(rapido.muestras(B[..., :3], q[:, 0] * T - .5, q[:, 1] * T - .5), 0)
    al = cp[..., 3:]; w = np.clip(al * 5, 0, 1)
    # alrededor de la oreja no se pone rapado nuevo, pero hay que sacar el de la cabeza base
    borde_ = ((li.hit & (li.y > 1.668) & ~((li.ax < .060) & (li.y < 1.737) & (li.z > .09))) * (1 - donde[..., 0]))[..., None]; lp = float(brillo(piel)); o_ = np.clip(li.g(li.oreja.astype("f4"), 3), 0, 1); viejo = np.clip(((.84 - .36 * o_ * (1 - esc(1.692, 1.702, li.y))) * lp - brillo(B[..., :3])) / (.25 * lp), 0, 1)[..., None] * borde_ * np.maximum(1 - o_, esc(1.690, 1.702, li.y))[..., None]; viejo = li.g(np.clip(viejo * 1.4, 0, 1).astype("f4"), 2.5)      # la sombra propia de la oreja se deja
    B[..., :3] = B[..., :3] * (1 - viejo) + piel * viejo; B[..., 3:] *= 1 - borde_
    nuevo = np.concatenate([piel * (1 - w) + cp[..., :3] * w, al], -1); B = B * (1 - donde) + nuevo * donde; paquete._poner(f, f, paquete.dds_color(B[..., :3], B[..., 3]), "SRGB"); shutil.rmtree(destino, ignore_errors=True); os.rename(tmp, destino); return destino
