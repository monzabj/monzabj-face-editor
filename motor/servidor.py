"""Motor interactivo: la ventana le pide vistas y le manda cambios. Una orden JSON por linea; responde una linea JSON
y, si trae imagen, los bytes RGB atras."""
import copy, json, os, pickle, sys, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", str(max(2, (os.cpu_count() or 4) - 2)))
import numpy as np
from . import cabeza, camara, compartir, dds, detector, forma, juego, mini, paquete, parecidos, pelo, pes, piel, sliders, trabajo, vuelta
from .imagen import guardar, leer
from .dibujo import Escena
from .proyecto import Proyecto


class Motor:
    def __init__(s): s.p = s.r = s.base = s.cab = None; s.fotos = {}; s.firma = s.firma_piel = None; s.tex = None; s.otra = None

    # ---------- abrir ----------
    def abrir(s, carpeta):
        s.otra = None; s.p = Proyecto(carpeta); s.r = None; s.fotos = {}; s.firma = s.firma_piel = None; a = s.p.ruta("salida", "resultado.pkl")
        if not os.path.exists(a): return dict(hay=False)
        s.r = pickle.load(open(a, "rb"))
        if s.r.get("version") != trabajo.VERSION: s.r = None; return dict(hay=False, viejo=True)
        for f in s.r["fotos"]:      # la carpeta se pudo haber movido, o venir de otra computadora
            if not os.path.isabs(f["ruta"]) or not os.path.exists(f["ruta"]):
                q = "/" + f["ruta"].replace(os.sep, "/"); k = max(q.rfind("/fotos/"), q.rfind("/salida/cuadros/")); f["ruta"] = s.p.ruta(*q[k + 1:].split("/")) if k >= 0 else f["ruta"]
        s._base(); f = s.r["fotos"]
        c = s.r.get("cortes"); return dict(hay=True, cortes=c and {z: [i for i, _ in l] for z, l in c.items()}, flequillos=s.r.get("flequillos", {}), fotos=[dict(archivo=x["archivo"], giro=round(x["giro"])) for x in sorted(f, key=lambda x: abs(x["giro"]))], espejadas=[e[0] for e in s.r.get("espejadas", [])], pelo=None if s.r["pelo"] is None else [float(x) for x in s.r["pelo"]])

    def _base(s, id_=None):
        c = trabajo.cabeza_de(s.p, s.r)
        if s.base is None or s.base.paquete.carpeta != c:
            s.base = cabeza.Base.de(c); p = s.base.paquete; s.fondo = {}; s.firma = s.firma_piel = None; s.pelo = []
            t = {}
            for i, m in enumerate(p.pelo.meshes):
                n = m.materialInstance.name
                if n.startswith("fox_skin") or "shell" in n: continue
                for mat, rol, id2, rel in p.pelo.local_textures():
                    if mat.name == n and "bsm" in os.path.basename(rel).lower():
                        r = os.path.join(p.carpeta, str(rel))
                        if r not in t and os.path.exists(r): t[r] = pes.ftex_a_imagen(r)
                        if r in t: s.pelo.append((i, n, p.pelo.positions[i], p.pelo.uvs[i], p.pelo.faces[i], t[r])); break

    def _armar(s, d):
        """Rehace solo lo que cambio."""
        f = json.dumps([d.get("sliders"), d.get("tirones")], sort_keys=True)
        if f != s.firma: s.cab = cabeza.Cabeza(s.base, s.r["p"], s._con_orejas(d.get("sliders")), d.get("tirones") or [], bool(s.r.get("motor"))); s.firma = f
        fp = json.dumps([(d.get("sliders") or {}).get(k[0], 0) for k in sliders.PIEL])
        if fp != s.firma_piel or s.tex is None: s.tex = s._piel(d, 1024)[0]; s.firma_piel = fp

    def _con_orejas(s, v):
        """Las orejas arrancan tan salidas como se midio en las fotos; el slider suma desde ahi."""
        v = dict(v or {}); m = s.r.get("orejas")
        if m: v["oreja_afuera"] = v.get("oreja_afuera", 0) + float(np.clip(m - vuelta.media_cabeza(s.base.P), -10, 10)) * .8
        return v

    def _color_pelo(s, d): return piel.factor_pelo(s.base, s.r["capas"].get("pelo"), 1.6 * (d.get("sliders") or {}).get("pelo", 0) / 100)

    def _capas(s, T):
        """Las capas de piel de la persona, a T pixeles."""
        c = s.r["capas"]; k = c["T"] // T
        if k <= 1: return c
        if getattr(s, "_chicas", (None,))[0] != id(s.r): q = lambda a: a.reshape(T, k, T, k, *a.shape[2:]).mean((1, 3)).astype("f4") if isinstance(a, np.ndarray) and a.ndim >= 2 and a.shape[0] == c["T"] else a; s._chicas = (id(s.r), dict({n: q(v) for n, v in c.items()}, T=T))
        return s._chicas[1]

    def _piel(s, d, T):
        c = s._capas(T)
        if c["T"] not in s.fondo: s.fondo[c["T"]] = piel.Fondo(s.base, c["T"])
        return piel.componer(c, s.fondo[c["T"]], d.get("sliders"))

    # ---------- vistas ----------
    def _escena(s, d):
        b = s.base; pelo = None; liso = d.get("liso")
        if d.get("con_pelo", True) and s.pelo:
            v, u, f, o, x0 = [], [], [], 0, 0; tx = []; w = sum(q[5].shape[1] for q in s.pelo); h = max(q[5].shape[0] for q in s.pelo)
            for i, n, P, U, F, t in s.pelo:
                if s.p.d.get("sin_barba") and n.startswith("fox_hair_transfer") and P[:, 1].max() < 1.665 and np.median(P[:, 2]) > .08: continue
                tx.append(np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0)))); u.append(np.c_[x0 + (U[:, 0] % 1.0000001) * t.shape[1], (U[:, 1] % 1.0000001) * t.shape[0] / h]); x0 += t.shape[1]; v.append(P); f.append(F + o); o += len(P)
            if v: u = np.vstack(u); u[:, 0] /= x0; T = np.concatenate(tx, 1).copy(); T[..., :3] = np.clip(np.clip(T[..., :3] * s._color_pelo(d), 0, 1) ** 2.2 * 1.5, 0, 1) ** (1 / 2.2); pelo = (np.vstack(v), u, np.vstack(f), T)
        return Escena(np.vstack([s.cab.P, b.hP]), np.vstack([b.U, b.hU]), np.vstack([b.F, b.hF + len(b.P)]), s.cab.ojos, None if liso else s.tex, pelo=pelo)

    def _foto(s, archivo):
        if archivo not in s.fotos:
            f = next(x for x in s.r["fotos"] if x["archivo"] == archivo); im = leer(f["ruta"], 1600); im = im[:, ::-1].copy() if f["espejada"] else im; s.fotos = dict(list(s.fotos.items())[-3:]); s.fotos[archivo] = (im, camara.Camara.de_dic(f["cam"]), f["P"])
        return s.fotos[archivo]

    def _camara(s, d, w, h):
        """Camara de la vista pedida. En modo foto es la misma de la foto, recortada a la cara."""
        z = float(d.get("zoom", 1)); px, py = d.get("corrido", (0, 0))
        if d.get("foto"):
            im, cam, P = s._foto(d["foto"]); c = P[:468, :2].mean(0); a = detector.angulo(P); t = 1.45 * np.linalg.norm(np.ptp(P[:468, :2], 0)) / z; e = h / t; G = camara.giro([0, 0, a]) if d.get("derecha", True) else np.eye(3); q = camara.Camara(G @ cam.R, G @ cam.T, cam.f, cam.wh); ctr = np.array(cam.wh) / 2; co, si = np.cos(a), np.sin(a); M = np.array([[co, si], [-si, co]]) if d.get("derecha", True) else np.eye(2); c2 = M @ (c - ctr) + ctr + np.array([0, -.05 * t]) + np.array([px, py]) / e
            return q.recorte(c2[0], c2[1], e, w, h), (im, M, ctr, c2, e)
        lejos = d.get("lejos", True); dist = 2.4 if lejos else .45; cy, cx = 1.678, 0.; g = float(d.get("giro", 0)); lado = abs(np.sin(np.radians(g))); f = min(h / .33, w / (.20 + .13 * lado)) * dist * z; cam = camara.vista(g, float(d.get("cabeceo", 0)), w, h, f, dist, (cx, cy, .045 + .008 * lado)); return cam.recorte(w / 2 - px, h / 2 - py, 1., w, h), None

    def _version(s, v):
        """Otra version de la misma persona (otra cabeza, pelo o retoques), lista para dibujar. Comparte lo que se saco de las fotos."""
        k = json.dumps([v.get("base"), v.get("pelo")], sort_keys=True)
        if s.otra is None or s.otra[0] != k or s.otra[1].r is not s.r: m = Motor(); m.p = copy.copy(s.p); m.p.d = dict(s.p.d, base=v.get("base") or s.p.d["base"], pelo=v.get("pelo") or s.p.d["pelo"]); m.r = s.r; m._base(); s.otra = (k, m)
        return s.otra[1]

    def vista(s, d):
        if s.r is None: return dict(error="Todavía no hay cara armada.")
        if d.get("contra"):      # dos versiones, una al lado de la otra
            c = {k: x for k, x in d.items() if k not in ("contra", "foto")}; v = d["contra"]; r = [s._version(v).vista(dict(c, sliders=v.get("sliders") or {}, tirones=v.get("tirones") or [])), s.vista(c)]; a, b = (np.frombuffer(q[1], "u1").reshape(q[0]["h"], q[0]["w"], 3) for q in r); o = np.hstack([a, b]); return dict(w=o.shape[1], h=o.shape[0], ms=r[0][0]["ms"] + r[1][0]["ms"]), o.tobytes()
        w, h = int(d["w"]), int(d["h"]); t = time.time(); s._armar(d); cam, foto = s._camara(d, w, h); s.ultima = cam; esc = s._escena(d); luz = dict(luz=(-.8, .45, .45), amb=.25, dif=.9) if d.get("liso") else dict(luz=(-.25, .45, .85), amb=.42, dif=.40, esp=.05)
        im, I, _, _, m = esc.ver(cam, w, h, fondo=.32, extra=True, **luz); izq = None; im[m] = np.clip(im[m] * [.985, 1.0, 1.035], 0, 1)      # la luz del juego es apenas fria
        if foto:
            F, M, ctr, c2, e = foto; X, Y = np.meshgrid((np.arange(w) - w / 2) / e + c2[0] - ctr[0], (np.arange(h) - h / 2) / e + c2[1] - ctr[1]); x, y = X * M[0, 0] + Y * M[1, 0] + ctr[0], X * M[0, 1] + Y * M[1, 1] + ctr[1]; izq = rap(F, x, y); fuera = (x < 0) | (y < 0) | (x > F.shape[1]) | (y > F.shape[0]); izq[fuera] = .32
            k = float(d.get("mezcla", 0))
            if k: im = im * (1 - k) + izq * k
            if d.get("contorno"):
                c = s._mascara_cara(I, m); borde = c & ~(np.roll(c, 1, 0) & np.roll(c, -1, 0) & np.roll(c, 1, 1) & np.roll(c, -1, 1)); oj = cam.proyectar(forma.ojos_de(s.cab.estadistica))[0][:, 1].mean(); borde[:max(int(oj), 0)] = False      # de los ojos para abajo
                izq[borde | s._rasgos(I, w, h)] = [1, .15, .1]
        s.I, s.esc = I, esc; out = im if izq is None else np.hstack([izq, im]); return dict(w=out.shape[1], h=out.shape[0], ms=round((time.time() - t) * 1000)), (np.clip(out, 0, 1) * 255 + .5).astype("u1").tobytes()

    def _mascara_cara(s, I, m):
        """Solo la cara: sin cuello, orejas ni cabeza."""
        b = s.base; c = b.canon[b.F].mean(1); k = np.zeros(I.max() + 2, bool); n = min(len(k), len(c)); k[:n] = ((c[:, 1] > 1.582) & (c[:, 1] < 1.735) & (c[:, 2] > .055))[:n]; return m & k[np.maximum(I, 0)] & (I >= 0)

    def _rasgos(s, I, w, h):
        """Marcas del modelo sobre la foto: ojos, nariz, boca y pera, para comparar lugar y tamaño."""
        o = np.zeros((h, w), bool); t, b, _ = forma.puntos_en_malla(0.); X = (s.cab.estadistica[forma.F[t]] * b[..., None]).sum(1); xy, _ = s.ultima.proyectar(X)
        for linea in ((61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 61), (129, 98, 97, 2, 326, 327, 358), (33, 160, 158, 133, 153, 144, 33), (263, 387, 385, 362, 380, 373, 263)):
            for a, c in zip(linea[:-1], linea[1:]):
                n = int(np.linalg.norm(xy[a] - xy[c])) + 2; q = (xy[a] + (xy[c] - xy[a]) * np.linspace(0, 1, n)[:, None]).round().astype(int); q = q[(q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)]; o[q[:, 1], q[:, 0]] = True
        return o

    def tirar(s, d):
        """Convierte un arrastre del mouse (x0,y0 -> x1,y1 en la ultima vista) en un tiron 3D."""
        x, y = int(d["x0"]), int(d["y0"]); cam = s.ultima; h, w = s.I.shape; b = s.base
        if not (0 <= x < w and 0 <= y < h): return dict(error="afuera")
        t = s.I[y, x]
        if t < 0 or t >= len(b.F):
            yy, xx = np.where((s.I >= 0) & (s.I < len(b.F))); q = (xx - x) ** 2 + (yy - y) ** 2
            if not len(q) or q.min() > 20 ** 2: return dict(error="Arrancá el arrastre desde la cara del modelo.")
            j = q.argmin(); x, y = xx[j], yy[j]; t = s.I[y, x]
        v = b.F[t]; P = s.cab.P[v].mean(0); xy, z = cam.proyectar(s.cab.P[v]); k = ((xy - [x, y]) ** 2).sum(1).argmin(); escala = cam.r[2] if getattr(cam, "r", None) else 1.; px = cam.f / z[k] * escala; dx, dy = (d["x1"] - d["x0"]) / px, (d["y1"] - d["y0"]) / px; m = cam.R[0] * dx - cam.R[1] * dy
        return dict(tiron=dict(punto=[round(float(q), 5) for q in b.canon[v[k]]], mm=[round(float(q) * 1000, 2) for q in m], radio=d.get("radio", 12), espejo=bool(d.get("espejo", True))))

    def ver_base(s, d):
        """Cabeza de un jugador del juego, para elegir peinado."""
        c = trabajo.carpeta_base(d["id"]); p = pes.Paquete(c); P = np.vstack([p.cara.positions[i] for i in p.piel]); U = np.vstack([p.cara.uvs[i] for i in p.piel]); F = []; o = 0; w, h = int(d.get("w", 240)), int(d.get("h", 280))
        for i in p.piel: F.append(p.cara.faces[i] + o); o += len(p.cara.positions[i])
        if p.cuero is not None: F.append(p.pelo.faces[p.cuero] + o); P = np.vstack([P, p.pelo.positions[p.cuero]]); U = np.vstack([U, p.pelo.uvs[p.cuero]])
        pelo = None; t = p.textura("hair_parts_bsm_alp"); k = [i for i, m in enumerate(p.pelo.meshes) if m.materialInstance.name == "fox_hair_mat"]
        if t and k: x = pes.ftex_a_imagen(t); x[..., :3] = np.clip(x[..., :3] ** 2.2 * 1.5, 0, 1) ** (1 / 2.2); pelo = (p.pelo.positions[k[0]], p.pelo.uvs[k[0]], p.pelo.faces[k[0]], x)
        e = Escena(P, U, np.vstack(F), np.zeros((0, 3)), pes.ftex_a_imagen(p.textura("face_bsm_alp"))[..., :3], pelo=pelo); im = np.hstack([e.ver(camara.vista(g, 0, w, h, h * 2.4 / .34, 2.4, (0, 1.69, .045)), fondo=.32) for g in d.get("giros") or (0, 55)]); return dict(w=w * 2, h=h, sirve=p.cuero is not None), (np.clip(im, 0, 1) * 255 + .5).astype("u1").tobytes()

    # ---------- salida ----------
    def mini(s, d):
        """Arma la miniface y devuelve como se ve. de: foto, imagen (ya lista) o modelo."""
        aj = d.get("ajuste") or {}
        if d.get("de") in ("foto", "imagen"):
            if not d.get("archivo"): return dict(error="Elegí una foto." if d["de"] == "foto" else "Elegí una imagen.")
            q = s._recorte(d); s._mini = q.ver(aj); r, i = s._muestra(s._mini, int(d.get("lado", 160))); return dict(r, recortada=q.alfa is not None), i
        else:
            if s.r is None: return dict(error="Para sacarla del modelo 3D primero hay que armar la cara.")
            s._armar(d); n = 640; z = max(float(aj.get("zoom") or 1), .2); c = camara.vista(0, 0, n, n, n * 2.4 / .245 * z, 2.4, (0, 1.692, .045)).recorte(n / 2 - float(aj.get("x") or 0) * n * z, n / 2 - float(aj.get("y") or 0) * n * z, 1., n, n); e = s._escena(d); a, I, _, _, m = e.ver(c, n, n, fondo=0., amb=.46, dif=.38, extra=True, luz=(-.3, .45, .85)); b = e.ver(c, n, n, fondo=1., amb=.46, dif=.38, luz=(-.3, .45, .85)); al = 1 - np.clip((b - a).mean(2), 0, 1); s._mini = mini.de_modelo(np.concatenate([np.clip(a / np.maximum(al, .02)[..., None], 0, 1), al[..., None]], -1), aj)
        return s._muestra(s._mini, int(d.get("lado", 160)))

    def _muestra(s, im, n):
        """La miniface sobre cuadraditos, para verla en la ventana."""
        g = (np.arange(n) + .5) / n; x, y = np.meshgrid(g * im.shape[1] - .5, g * im.shape[0] - .5); p = np.concatenate([im[..., :3] * im[..., 3:], im[..., 3:]], -1); p = rap(p.astype("f4"), x, y); q = (np.arange(n)[None] * 16 // n + np.arange(n)[:, None] * 16 // n) % 2 * .12 + .38; return dict(w=n, h=n), (np.clip(p[..., :3] + q[..., None] * (1 - p[..., 3:]), 0, 1) * 255 + .5).astype("u1").tobytes()

    def _recorte(s, d):
        """La foto o imagen separada del fondo. Queda guardada para que mover y agrandar sea al instante."""
        x = next((x for x in s.r["fotos"] if x["archivo"] == d["archivo"]), None) if s.r and d["de"] == "foto" else None; f = x["ruta"] if x else s.p.ruta(*(("fotos",) if d["de"] == "foto" else ()), d["archivo"]); k = (f, os.path.getmtime(f), bool(d.get("espejada")))
        if getattr(s, "_rec", (None,))[0] != k: im, _, P = s._foto(d["archivo"]) if x else (None, None, None); s._rec = (k, mini.abrir(f, P, im, x["espejada"] if x else k[2]))
        return s._rec[1]

    def mini_actual(s, d):
        """La que muestra hoy el juego para ese jugador."""
        b, de = juego.mini_actual(d["id"])
        if b is None: return dict(w=0, h=0, de=""), b""
        r, i = s._muestra(dds.abrir(b), int(d.get("lado", 160))); return dict(r, de=de), i

    def _mini_dds(s, d):
        r = s.mini(dict(d, de=d.get("mini_de", "modelo"), archivo=d.get("mini_foto"), espejada=d.get("mini_espejada"), ajuste=d.get("mini_ajuste")))
        if isinstance(r, dict): raise RuntimeError(r["error"])
        return mini.a_dds(s._mini)

    def exportar(s, d, destino=None):
        id_ = str(int(d["id"])); s._base(); s._armar(d); T = s.r["capas"]["T"]; rgb, al = s._piel(d, T); fo = s.fondo[T]; nx, ny, _ = paquete.relieve(s.r["capas"], fo, s.base.paquete.textura("face_nrm")); destino = destino or s.p.ruta("salida", "paquete", id_); return destino, paquete.escribir(destino, id_, s.cab, rgb, al, nx, ny, s.r["capas"], s.p.d.get("sin_barba", True), s._color_pelo(d))

    def instalar(s, d):
        """que: todo, cara (no toca la miniface) o mini (no toca la cara)."""
        if juego.abierto(): raise RuntimeError("El juego está abierto. Cerralo y volvé a instalar.")
        que = d.get("que", "todo"); m = None if que == "cara" else s._mini_dds(d); c = None if que == "mini" else s.exportar(d)[0]; donde = paquete.instalar(c, d["id"], m); return dict(ok=True, donde=donde, cara=c is not None, mini=m is not None)

    def compartir(s, d):
        """Todo lo necesario para instalar esta cara en otra computadora, en un .zip."""
        i = str(int(d.get("id") or 1)); c, _ = s.exportar(dict(d, id=i), s.p.ruta("salida", "compartir", i)); m = None
        if d.get("que") != "cara": m = s._mini_dds(d)
        a, b = (np.frombuffer(q[1], "u1").reshape(320, 260, 3) for q in (s.vista(dict(w=260, h=320, giro=g, sliders=d.get("sliders"), tirones=d.get("tirones"), zoom=.9)) for g in (0, 50))); compartir.guardar(d["archivo"], c, i, d.get("nombre", ""), m, np.hstack([a, b])); return dict(ok=True)

    def instalar_todas(s, d):
        """Instala de nuevo varias personas, cada una en su ID, tal como quedaron. Sirve despues de actualizar el juego o el paquete de caras."""
        if juego.abierto(): raise RuntimeError("El juego está abierto. Cerralo y volvé a instalar.")
        bien, mal = [], []
        for c in d["carpetas"]:
            m = Motor()
            try:
                if not m.abrir(c)["hay"] and m.p.d["instalar"] != "mini": raise RuntimeError("hay que armar la cara de nuevo")
                q = m.p.d; mi = m.p.miniface(); mi = dict(mi, mini_de="modelo", mini_ajuste={}) if mi["mini_de"] != "modelo" and not mi["mini_foto"] else mi; m.instalar(dict(id=q["id"], sliders=q["sliders"], tirones=q["tirones"], que=q["instalar"], **mi)); bien.append(q["nombre"])
            except Exception as e: mal.append(f"{m.p.d['nombre'] if m.p else os.path.basename(c)}: {e}"); traceback.print_exc()
        return dict(ok=True, bien=bien, mal=mal)

    def instalar_archivo(s, d): donde, mi = compartir.instalar(d["archivo"], d["id"]); return dict(ok=True, donde=donde, mini=mi)

    def guardar_foto(s, d):
        r = s.vista(d)
        if isinstance(r, dict): return r
        i, b = r; guardar(np.frombuffer(b, "u1").reshape(i["h"], i["w"], 3) / 255, d["archivo"]); return dict(ok=True)


def rap(im, x, y):
    from . import rapido
    return rapido.muestras(im, x, y).copy()


def main():
    salida = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)      # que ningun print suelto ensucie la respuesta
    m = Motor()
    for linea in sys.stdin:
        try:
            d = json.loads(linea); o = d.pop("orden"); r = m.abrir(d["carpeta"]) if o == "abrir" else getattr(m, {"vista": "vista", "tirar": "tirar", "mini": "mini", "mini_actual": "mini_actual", "instalar": "instalar", "guardar_foto": "guardar_foto", "base": "cambiar_base", "ver_base": "ver_base", "parecidos": "parecidos", "opciones": "opciones", "probar_corte": "probar_corte", "similares": "similares", "compartir": "compartir", "instalar_archivo": "instalar_archivo", "instalar_todas": "instalar_todas"}[o])(d)
        except Exception as e: traceback.print_exc(); r = dict(error=str(e) or repr(e))
        inf, datos = r if isinstance(r, tuple) else (r, b""); inf["bytes"] = len(datos); salida.write(json.dumps(inf, ensure_ascii=False).encode() + b"\n" + datos); salida.flush()


def _cambiar_base(s, d):
    """Cambia la cabeza (id) o el pelo por partes (pelo). Si algo no sirve, queda lo que estaba."""
    antes = s.p.d["base"], s.p.d.get("pelo"); s.p.d["base"] = d.get("id", antes[0]); s.p.d["pelo"] = d.get("pelo", antes[1])
    try: s._base()
    except Exception: s.p.d["base"], s.p.d["pelo"] = antes; raise
    return dict(ok=True)


def _parecidos(s, d):
    """Los cortes mas parecidos a lo que se ve en las fotos, por zona."""
    if not s.r or not s.r.get("cortes"): return dict(error="Volvé a armar la cara: esta es de antes de que la app supiera buscar cortes." if s.r else "Primero armá la cara.")
    return dict(cortes={z: [i for i, _ in l] for z, l in s.r["cortes"].items()}, visto=s.r["visto"], flequillos=s.r.get("flequillos", {}), vuelta=bool(s.r.get("vuelta")))


def _limpia(s, d):
    """Textura de la cabeza sin nada de pelo pintado, para probarle cortes encima. Se arma una vez por cabeza y tono."""
    b0 = trabajo.carpeta_base(s.p.d["base"]); k = (b0, s.r.get("segundos"), json.dumps([(d.get("sliders") or {}).get(x[0], 0) for x in sliders.PIEL]))
    if getattr(s, "_sin_pelo", (None,))[0] != k:
        c = pelo.Corte(os.path.basename(b0), carpeta=b0); q = s.r["cuero"][1] if s.r.get("cuero") and s.r["cuero"][0] == b0 else parecidos.craneo(s.r["obs"], c.cP, c.cF)[0] if s.r.get("obs") else c.cP
        dest = s.p.ruta("salida", "pelado"); pelo.guardar_mezcla(pelo.Mezcla({z: s.r["cortes"]["arriba"][0][0] for z in pelo.ZONAS}, cuero=q), c, dest, pelado=True); B = cabeza.Base(dest); cap = s._capas(1024); f = piel.Fondo(B, 1024); s._sin_pelo = (k, B, c, q, piel.componer(cap, f, d.get("sliders"))[0], piel.Lienzo(1024))
    return s._sin_pelo[1:]


def _opciones(s, d):
    """Cortes para elegir: la mejor combinacion, los enteros mas parecidos (sin repetir) y, si se pide, los parecidos a uno."""
    if not s.r or not s.r.get("cortes"): return dict(error="Volvé a armar la cara para que la app busque cortes.")
    n = int(d.get("n", 8)); ya = [str(x) for x in d.get("ya", [])]; hay = juego.ids_con_cara(); fl = s.r.get("flequillos", {})
    if d.get("como"): l = parecidos.variados(parecidos.similares(d["como"], 400, hay), n, 1.6, ya + [str(d["como"])])
    else:
        ent = [i for i, _ in s.r.get("enteros") or s.r["cortes"]["arriba"]]; l = parecidos.variados(ent, n, ya=ya)
        if len(l) < n and ent: l += parecidos.variados(parecidos.similares(ent[0], 1200, hay), n - len(l), ya=ya + l)
    o = [dict(arriba=i, costados=i, nuca=i, flequillo=fl.get(i, 0)) for i in l]
    if not ya and not d.get("como"): c = s.r["cortes"]; a = c["arriba"][0][0]; o = [dict({z: c[z][0][0] for z in pelo.ZONAS}, flequillo=fl.get(a, 0), mezcla=True)] + o[:n - 1]
    return dict(opciones=o, vistas=[v["giro"] for v in s.r.get("vistas") or []])


def _probar_corte(s, d):
    """Dibuja un corte sobre la cara de la persona, visto como en una de sus fotos (o girado). Devuelve la imagen; con 'foto', la foto."""
    w, h = int(d["w"]), int(d["h"]); v = next((v for v in s.r.get("vistas") or [] if v["giro"] == d.get("giro", 0)), None)
    if v is not None: r = v["r"]; e = w / r[3]; cam = camara.Camara.de_dic(v["cam"]).recorte(r[0], r[1], r[2] * e, w, h)
    else: g = float(d.get("giro", 0)); cam = camara.vista(g, 0, w, h, h * 2.4 / .30, 2.4, (0, 1.705, .03))
    if d.get("foto"):
        if v is None: return dict(error="No hay foto de ese lado.")
        g = (np.arange(w) + .5) * r[3] / w - .5; g2 = (np.arange(h) + .5) * r[3] / w - .5; im = rap(v["im"].astype("f4") / 255, *np.meshgrid(g, g2)); return dict(w=w, h=h), (np.clip(im, 0, 1) * 255 + .5).astype("u1").tobytes()
    s._armar(d); B, c, q, tex, li = _limpia(s, d); o = d["corte"]; M = pelo.Mezcla({z: str(o[z]) for z in pelo.ZONAS}, cuero=q, flequillo=float(o.get("flequillo") or 0), volumen=float(o.get("volumen") or 0), chico=2); T = 512; cp, donde, _ = M.cuero_pintado(T); X, Y = np.meshgrid((np.arange(1024) + .5) / 2 - .5, (np.arange(1024) + .5) / 2 - .5); cp = rap(cp.astype("f4"), X, Y); a = cp[..., 3:] * rap(donde.astype("f4"), X, Y)[..., None] * (0 if s.r.get("pelado") and o.get("mezcla") else 1)
    foto = s.r["capas"].get("pelo"); m = M.color; lum = lambda x: float(np.dot(x, [.3, .55, .15])); fp = np.full(3, 1.) if foto is None else np.clip((.5 * foto / max(lum(foto), .02) + .5 * m / lum(m)) * piel.PELO_REF * (max(lum(foto), .02) / piel.PELO_FOTO) ** .7 / m, .25, 3.5); fp = fp * (1 + 1.6 * (d.get("sliders") or {}).get("pelo", 0) / 100); t = tex * (1 - a) + np.clip(cp[..., :3] * fp, 0, 1) * a; x = M.dibujable(); pl = None
    if x is not None: y = x[3].copy(); y[..., :3] = np.clip(np.clip(y[..., :3] * fp, 0, 1) ** 2.2 * 1.5, 0, 1) ** (1 / 2.2); pl = (x[0], x[1], x[2], y)
    e = Escena(np.vstack([s.cab.P, B.hP]), np.vstack([B.U, B.hU]), np.vstack([B.F, B.hF + len(B.P)]), s.cab.ojos, t.astype("f4"), pelo=pl); im = e.ver(cam, w, h, fondo=.32, luz=(-.25, .45, .85), amb=.42, dif=.40, esp=.05); return dict(w=w, h=h), (np.clip(im, 0, 1) * 255 + .5).astype("u1").tobytes()


Motor.cambiar_base = _cambiar_base; Motor.parecidos = _parecidos; Motor.opciones = _opciones; Motor.probar_corte = _probar_corte; Motor.similares = lambda s, d: dict(ids=parecidos.similares(d["id"], 80, juego.ids_con_cara())[1:] or [])
if __name__ == "__main__": main()
