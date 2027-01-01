"""Arma la cara final: pasa la forma encontrada a la malla del jugador base (que pone craneo, orejas y pelo),
aplica los sliders y los tirones a mano, y acomoda parpados, boca y huesos para que el juego la anime bien."""
import collections, os
import numpy as np
from . import ajustes, forma, pes, sliders
from .dibujo import R_OJO
from .imagen import escalon
from .pes import borde, distancia, soldar

N = pes.N


class Base:
    """Jugador del que se usa la cabeza. Guarda todo lo que no depende de la persona."""
    _hechas = {}

    @classmethod
    def de(cls, carpeta):
        if carpeta not in cls._hechas: cls._hechas = dict([*cls._hechas.items()][-2:]); cls._hechas[carpeta] = cls(carpeta)      # las ultimas tres, ocupan bastante
        return cls._hechas[carpeta]

    def __init__(s, carpeta):
        p = s.paquete = pes.Paquete(carpeta); M, H = p.cara, p.pelo; s.piel = p.piel
        s.P = np.vstack([M.positions[i] for i in p.piel]).astype(float); s.U = np.vstack([M.uvs[i] for i in p.piel]).astype(float); s.F = []; o = 0; s.tramos = []
        for i in p.piel: n = len(M.positions[i]); s.F.append(M.faces[i] + o); s.tramos.append((i, o, n)); o += n
        s.F = np.vstack(s.F); s.sold = soldar(s.P)
        if p.cuero is None: raise ValueError("Ese jugador no trae cuero cabelludo aparte: no sirve como base. Elegí otro.")
        s.hP, s.hU, s.hF = H.positions[p.cuero].astype(float), H.uvs[p.cuero].astype(float), H.faces[p.cuero]; s.hborde = borde(s.hP, s.hF)
        ocl = [M.positions[i] for i, n in enumerate(p.nombres) if n.startswith("fox_eyeOcclusion")]
        q = ((s.U[:, None] - forma.UV[None]) ** 2).sum(2); k = np.argsort(q, 1)[:, :4]; w = 1 / (np.take_along_axis(q, k, 1) + 1e-9); s.uv_k, s.uv_w = k, w / w.sum(1, keepdims=True)      # de la malla estadistica a esta
        q = ((forma.UV[:, None] - s.U[None]) ** 2).sum(2); k = np.argsort(q, 1)[:, :4]; w = 1 / (np.take_along_axis(q, k, 1) + 1e-9); s.inv_k, s.inv_w = k, w / w.sum(1, keepdims=True)   # y al reves
        s.canon = s.pasar(forma.MU)
        s.ojos = forma.ojos_de(s.en_estadistica(s.P)); s.parpado = np.vstack(ocl).astype(float) if ocl else s._aro()
        s.d_cuero = distancia(s.P, s.hP[s.hborde]); s.d_parp = distancia(s.P, s.parpado); s.vecinos = collections.defaultdict(set)
        for a, b, c in s.sold[s.F]: s.vecinos[a] |= {b, c}; s.vecinos[b] |= {a, c}; s.vecinos[c] |= {a, b}
        s.boca = _Boca(os.path.join(ajustes.DEL_JUEGO, "mouth.fmdl"))

    def pelo_medio(s):
        """Color medio de la textura de pelo del jugador base."""
        if not hasattr(s, "_pelo"):
            t = s.paquete.textura("hair_parts_bsm_alp"); im = pes.ftex_a_imagen(t) if t else np.full((4, 4, 4), .12, "f4"); m = im[..., 3] > .5; s._pelo = np.maximum(im[m][:, :3].mean(0) if m.any() else np.full(3, .12), .02).astype("f4")
        return s._pelo

    def _aro(s):
        return s.P[np.linalg.norm(s.P[:, None] - s.ojos[None], axis=2).min(1) < R_OJO + .0025]

    def pasar(s, p): return (p[s.uv_k] * s.uv_w[..., None]).sum(1)

    def en_estadistica(s, P): return (P[s.inv_k] * s.inv_w[..., None]).sum(1)

    def suavizar(s, d, veces, fijos):
        for _ in range(veces):
            n = d.copy()
            for i, v in s.vecinos.items(): n[i] = .55 * d[i] + .45 * d[list(v - {i})].mean(0)
            d = np.where(fijos[:, None], 0, n[s.sold])
        return d


class _Boca:
    """Dientes y encias del juego: son iguales para todos, asi que la piel no puede quedar por detras."""
    def __init__(s, archivo, paso=.0005):
        m = N.Modelo(open(archivo, "rb").read()); a = np.linspace(0, 1, 14); u, v = np.meshgrid(a, a); k = u + v <= 1.0001; u, v = u[k], v[k]; q = []
        for V, F in zip(m.positions, m.faces):
            t = np.asarray(V)[np.asarray(F)]; q.append((t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None] + t[:, None, 2] * v[None, :, None]).reshape(-1, 3))
        q = np.vstack(q); q = q[q[:, 2] > .10]; s.paso = paso; Z = np.full((160, 200), -1.); ix, iy = ((q[:, 0] + .05) / paso).round().astype(int), ((q[:, 1] - 1.59) / paso).round().astype(int); ok = (ix >= 0) & (ix < 200) & (iy >= 0) & (iy < 160)
        np.maximum.at(Z, (iy[ok], ix[ok]), q[ok, 2]); s.Z = np.max([np.roll(Z, (dy, dx), (0, 1)) for dy in range(-2, 3) for dx in range(-2, 3)], 0)

    def frente(s, q):
        d = (abs(q[:, 0]) < .049) & (q[:, 1] > 1.591) & (q[:, 1] < 1.669)
        return np.where(d, s.Z[np.clip(((q[:, 1] - 1.59) / s.paso).round().astype(int), 0, 159), np.clip(((q[:, 0] + .05) / s.paso).round().astype(int), 0, 199)], -1.)


class Cabeza:
    """Resultado: posiciones nuevas de todas las mallas, ojos y huesos."""
    def __init__(s, base, p, valores=None, tirones=(), directo=False):
        """p: malla estadistica (en metros del juego). valores: sliders. tirones: correcciones a mano. directo: la malla viene del motor
        de detalle, asi que parpados, boca y costados van tal cual."""
        s.base = b = base; v = dict(valores or {}); vs = b.P; x, y, z = vs.T
        p = sliders.aplicar(p, v); s.estadistica = p; ojos = forma.ojos_de(p); s.ojos = ojos
        d0 = b.pasar(p) - vs
        # se mueve la cara; el borde con el cuero, la nuca y el cuello quedan quietos
        m = escalon(.0030, .022, b.d_cuero) * escalon(1.560, 1.592, y) * (1 - escalon(1.742, 1.764, y)) * (1 - escalon(.070, .079, abs(x))) * escalon(-.01, .03, z); d = d0 * m[:, None]
        # parpados: siguen al ojo como una pieza para que cierren bien
        lado = (x < 0).astype(int); esc = 1 + .7 * (np.linalg.norm(ojos[0] - ojos[1]) / np.linalg.norm(b.ojos[0] - b.ojos[1]) - 1); ancho = 1 + v.get("ojo_ancho", 0) / 100
        rigido = ojos[lado] + (vs - b.ojos[lado]) * [esc * ancho, esc, 1.] - vs; par = escalon(.0035, .0135, b.d_parp); d = d * par[:, None] + rigido * (1 - par)[:, None]
        fijos = b.d_cuero < .0028; d = b.suavizar(d, 2, fijos)
        gesto = s._gesto(vs, v, 0. if directo else .7); nv = s._fuera_ojo(vs + d + gesto, vs)
        # costado: lo que se ensancha tiene que morir antes de la oreja, si no queda un filo que agarra la luz
        la = nv[:, 0] - x; af = (la * np.sign(x) > 0) & (abs(x) > .040); nv[:, 0] = np.where(af, x + la * (.22 + .78 * escalon(.072, .118, z)), nv[:, 0])
        if directo:
            k = np.maximum.reduce([(1 - escalon(.014, .026, b.d_parp)) * escalon(.06, .09, z), (1 - escalon(.035, .055, abs(x))) * escalon(1.606, 1.616, y) * (1 - escalon(1.648, 1.656, y)) * escalon(.06, .09, z), escalon(.040, .072, z) * (1 - escalon(1.700, 1.715, y)) * escalon(.022, .040, abs(x))])[:, None]
            nv = s._fuera_ojo(nv * (1 - k) + (vs + d0 * m[:, None] + gesto) * k, vs)
        nv = nv + sliders.orejas(b.canon, vs, v) * (1 - np.exp(-(b.d_cuero / .004) ** 2))[:, None]
        nv = nv + sliders.tirones(nv, b.canon, tirones) * (escalon(.0028, .012, b.d_cuero) * escalon(.0005, .003, np.maximum(b.d_parp, 0) + (z < .12)))[:, None]
        nv[:, 2] += s._tapar_boca(vs, nv)
        s.mov = nv - vs; n = np.bincount(b.sold, minlength=len(vs)); s.mov = np.stack([np.bincount(b.sold, s.mov[:, k], len(vs)) for k in range(3)], 1)[b.sold] / n[b.sold][:, None]      # los puntos que se tocan se mueven juntos: si no, se abre una rendija
        s.mov[fijos] = 0; s.P = vs + s.mov; s._d = d; s.valores = v

    def _gesto(s, v0, v, cierre=.7):
        """Apertura de parpados y cejas, en mm."""
        o = np.zeros_like(v0); sup, inf, ceja = v.get("parpado_sup", 0.) + cierre, v.get("parpado_inf", 0.), v.get("ceja_baja", 0.)
        for c in s.base.ojos:
            r = v0 - c; ax = np.clip(1 - (r[:, 0] / .0145) ** 2, 0, 1); k = ax * escalon(-.004, .004, r[:, 2]); f = np.sqrt(ax + 1e-9); mismo = np.sign(v0[:, 0]) == np.sign(c[0])
            o[:, 1] -= sup * 1e-3 * k * np.exp(-np.clip(np.abs(r[:, 1] - .0049 * f) - .0006, 0, None) ** 2 / (2 * .0032 ** 2))
            o[:, 1] += inf * 1e-3 * k * np.exp(-np.clip(np.abs(r[:, 1] + .0056 * f) - .0006, 0, None) ** 2 / (2 * .0028 ** 2))
            o[:, 1] -= ceja * 1e-3 * np.exp(-(np.clip(np.abs(np.abs(v0[:, 0]) - .0235) - .010, 0, None) / .011) ** 2 * .5 - (np.clip(np.abs(v0[:, 1] - 1.7140) - .0025, 0, None) / .0055) ** 2 * .5) * mismo * escalon(.08, .12, v0[:, 2])
        return o

    def _fuera_ojo(s, v, v0):
        """Ningun punto de la piel puede quedar adentro del globo."""
        v = v.copy(); b = s.base
        for c, c0 in zip(s.ojos, b.ojos):
            r = v - c; n = np.linalg.norm(r, axis=1); r0 = np.linalg.norm(v0 - c0, axis=1); mn = np.minimum(r0, R_OJO + .0022); k = (r0 < R_OJO + .006) & (v0[:, 2] > c0[2] + .002) & (n < mn) & (np.sign(v0[:, 0]) == np.sign(c0[0])); v[k] = c + r[k] * (mn[k] / n[k])[:, None]
        return v

    def _tapar_boca(s, vs, nv):
        x, y, z = vs.T; zona = (abs(x) < .040) & (y > 1.603) & (y < 1.652) & (z > .12); h0, h1 = s.base.boca.frente(vs), s.base.boca.frente(nv); delante = zona & (h0 > 0) & (z > h0 + .0008)
        falta = np.where(delante & (h1 > 0), np.maximum(0, h1 + np.minimum(z - h0, .0022) - nv[:, 2]), 0)
        if not (falta > 0).any(): return falta
        k = falta > 0; suave = (np.exp(-((nv[:, None, :2] - nv[None, k, :2]) ** 2).sum(2) / (2 * .0060 ** 2)) * falta[k][None]).max(1); return np.maximum(suave, falta) * escalon(.0028, .010, s.base.d_cuero)

    def mallas(s):
        """Posiciones para todas las mallas de la cara del paquete base."""
        b = s.base; M = b.paquete.cara; out = [q.copy() for q in M.positions]
        for i, o, n in b.tramos: out[i] = s.P[o:o + n].astype(out[i].dtype)
        for i, nombre in enumerate(b.paquete.nombres):
            if i in b.piel or nombre == "collar_ao": continue
            v = M.positions[i].astype(float); q = ((v[:, None] - b.P[None]) ** 2).sum(2); k = np.argsort(q, 1)[:, :5]; w = 1 / (np.take_along_axis(q, k, 1) + 1e-8); w /= w.sum(1, keepdims=True)
            out[i] = s._fuera_ojo(v + (s.mov[k] * w[..., None]).sum(1), v).astype(out[i].dtype)
        return out

    def huesos(s):
        """face_diff.bin: cada hueso se corre lo mismo que la piel de su zona."""
        b = s.base; h = b.paquete.huesos.copy()
        for i, c in zip(forma.B["hueso_id"], forma.B["hueso_pos"]):
            d = s.mov[((b.P - c) ** 2).sum(1).argsort()[:5]].mean(0); h[i] += d[1]; h[i + 1] -= d[2]; h[i + 2] -= d[0]
        for i, j in ((88, 0), (84, 1)): d = s.ojos[j] - b.ojos[j]; h[i] += d[1]; h[i + 1] -= d[2]; h[i + 2] -= d[0]
        return h
