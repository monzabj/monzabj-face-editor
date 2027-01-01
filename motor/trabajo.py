"""Arma la cara de un proyecto. Se corre aparte de la ventana:  python -m motor.trabajo <carpeta del proyecto>
Va escribiendo lineas JSON con el avance. Para cortarlo: crear el archivo 'parar' en la carpeta (termina con lo mejor que tenga)."""
import hashlib, json, multiprocessing as mp, os, pickle, re, shutil, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from . import ajustes, cabeza, corregir, denso, detalle, detector, forma, juego, parecidos, pelo, piel, registro, vuelta
from .imagen import leer
from .proyecto import Proyecto

#            fotos  vueltas  textura  cuadros por video
ESFUERZOS = dict(rapido=(10, 2, 1024, 75), normal=(24, 3, 2048, 90), fondo=(60, 4, 2048, 240), noche=(160, 4, 2048, 900))
VERSION = 5      # subirla cuando cambia lo que se guarda en resultado.pkl
NUCLEOS = int(os.environ.get("CARAPES_NUCLEOS", 0)) or max(2, (os.cpu_count() or 4) - 3)
ESPEJO = None


def decir(texto, x=None, **mas): print(json.dumps(dict(texto=texto, avance=x, **mas), ensure_ascii=False), flush=True)


def _detectar(x):
    ruta, espejada, video = x
    try: im = leer(ruta, 1600)
    except Exception as e: return dict(error=str(e))
    if espejada: im = im[:, ::-1].copy()
    P, conf = detector.buscar(im, bool(video))
    if P is None: return dict(error="no se encontró una cara")
    cam, e = forma.camara_inicial(P, im.shape[1::-1]); return dict(P=P, conf=conf, cam=cam, nitidez=detector.nitidez(im, P), wh=im.shape[1::-1], video=video)


def _ffmpeg():
    """El del sistema o, si no hay, el que viene con la app."""
    if shutil.which("ffmpeg"): return "ffmpeg"
    try: import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: raise RuntimeError("Para usar videos hace falta ffmpeg.")


def _cuadros(ruta, tope, destino):
    """Saca cuadros repartidos en todo el video."""
    f = _ffmpeg(); t = subprocess.run([f, "-hide_banner", "-i", ruta], capture_output=True, text=True, errors="replace").stderr; e = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t); dur = int(e[1]) * 3600 + int(e[2]) * 60 + float(e[3]) if e else 10.
    subprocess.run([f, "-v", "error", "-y", "-i", ruta, "-vf", f"fps={tope / max(dur, .1):.4f},scale='if(gt(iw,ih),min(1600,iw),-2)':'if(gt(iw,ih),-2,min(1600,ih))'", "-q:v", "2", "-frames:v", str(tope), os.path.join(destino, "c%04d.jpg")], check=True)
    return [os.path.join(destino, x) for x in sorted(os.listdir(destino))]


def cargar(p, esfuerzo, pool, avisar=True):
    """Lista de fotos con sus puntos. Lo ya detectado se guarda en cache."""
    cache = p.ruta("salida", "deteccion.pkl"); os.makedirs(p.ruta("salida", "cuadros"), exist_ok=True)
    try: viejo = pickle.load(open(cache, "rb"))
    except Exception: viejo = {}
    pedir = []; claves = []; cambio = False
    for f in p.d["fotos"]:
        ruta = p.ruta("fotos", f["archivo"])
        if not os.path.exists(ruta): continue
        if f.get("video"):
            if not f["usar"]: continue
            d = p.ruta("salida", "cuadros", f"{f['archivo']}_{ESFUERZOS[esfuerzo][3]}")
            if not os.path.isdir(d) or not os.listdir(d):
                os.makedirs(d, exist_ok=True)
                if avisar: decir(f"Sacando cuadros de {f['archivo']}", .02)
                _cuadros(ruta, ESFUERZOS[esfuerzo][3], d)
            for c in sorted(os.listdir(d)): claves.append((os.path.join(d, c), bool(f["espejada"]), f["archivo"], f["archivo"] + " " + c[1:5]))
        else: claves.append((ruta, bool(f["espejada"]), "", f["archivo"]))
    for c in claves:
        k = (c[0], c[1], os.path.getmtime(c[0]))
        if k not in viejo: pedir.append((k, (c[0], c[1], c[2])))
    for i, (k, r) in enumerate(zip([x[0] for x in pedir], pool.imap(_detectar, [x[1] for x in pedir], chunksize=1))):
        viejo[k] = r; cambio = True
        if avisar: decir(f"Buscando la cara: {i + 1} de {len(pedir)}", .03 + .22 * (i + 1) / len(pedir), foto=os.path.basename(k[0]), problema=r.get("error"))
    if cambio: pickle.dump(viejo, open(cache + ".tmp", "wb")); os.replace(cache + ".tmp", cache)
    out = []
    for ruta, esp, video, nombre in claves:
        r = viejo[(ruta, esp, os.path.getmtime(ruta))]; d = dict(ruta=ruta, archivo=nombre, espejada=esp, usar=next(f["usar"] for f in p.d["fotos"] if f["archivo"] == (video or nombre)), **{"video": video, **r})
        if "P" in r: d["grupo"] = "video:" + video if video else "%dx%d" % tuple(r["wh"]); d["giro"] = r["cam"].angulos()[0]; d["tam"] = float(np.linalg.norm(np.ptp(r["P"][:, :2], 0)))
        out.append(d)
    return out


def sirve(f): return bool(f.get("sirve"))


def revisar(fotos):
    """Marca las que sirven. La nitidez se compara con la de las mejores de la misma persona: un video parejo o suave tambien vale."""
    v = [f["nitidez"] for f in fotos if "P" in f and f["conf"] > 7]; piso = float(np.clip(.5 * np.percentile(v, 80), .12, .9)) if v else 0.
    for f in fotos: f["sirve"] = "P" in f and f["conf"] > 7 and f["nitidez"] > piso and f["tam"] > 130


def que_falta(todas, fotos):
    """Explica por que no alcanza, para que se sepa que agregar. None si alcanza."""
    con = [f for f in todas if "P" in f and f["usar"]]
    if not con: return "No encontré ninguna cara. Fijate que se vea entera, derecha y sin nada que la tape."
    if not any(abs(f["giro"]) < 20 for f in fotos):
        if any(abs(f["giro"]) < 20 for f in con): return "Las de frente están borrosas o la cara sale muy chica. Agregá una de más cerca y con buena luz."
        return "Falta al menos una foto de frente, con la cara completa."
    if len(fotos) < 3: return f"Hay {len(fotos)} foto(s) que sirven y hacen falta 3 como mínimo (lo ideal son 10 o 15, o un video)."


def elegir(fotos, tope):
    """Reparte los lugares entre todos los angulos y prefiere las mas nitidas."""
    f = [x for x in fotos if x["usar"] and sirve(x)]
    if len(f) <= tope: return f
    grupos = {}
    for x in sorted(f, key=lambda x: -x["nitidez"] * min(x["tam"] / 600, 1.2) - (.0 if x["video"] else 1.5)): grupos.setdefault(int(np.digitize(x["giro"], [-50, -30, -12, 12, 30, 50])), []).append(x)
    r = []
    while len(r) < tope and any(grupos.values()):
        for g in list(grupos):
            if grupos[g] and len(r) < tope: r.append(grupos[g].pop(0))
    return r


def _espejar(f):
    """La misma foto dada vuelta, sin volver a detectar."""
    global ESPEJO
    if ESPEJO is None: ESPEJO = ((forma.LM3[:, None] * [-1, 1, 1] - forma.LM3[None]) ** 2).sum(2).argmin(1); ESPEJO[468:478] = [473, 476, 475, 474, 477, 468, 471, 470, 469, 472]
    P = f["P"][ESPEJO].copy(); P[:, 0] = f["wh"][0] - 1 - P[:, 0]; cam, _ = forma.camara_inicial(P, f["wh"], f["cam"].f); return dict(f, P=P, cam=cam, espejada=not f["espejada"])


def buscar_espejadas(p3, fotos, pool):
    """Fotos frente a un espejo: si dada vuelta explica mucho mejor la cara, estaba espejada."""
    c = [f for f in fotos if not f["video"] and abs(f["giro"]) > 12]
    if not c: return []
    d = pool.map(_espejar, c); a = pool.map(forma._puntaje1, [(p3, f) for f in c]); b = pool.map(forma._puntaje1, [(p3, f) for f in d]); return [(f["archivo"], x, y) for f, x, y in zip(c, a, b) if y < .80 * x]


def armar(carpeta):
    global LIMITE
    t0 = time.time(); p = Proyecto(carpeta); esf = p.d["esfuerzo"] if p.d["esfuerzo"] in ESFUERZOS else "normal"; tope, vueltas, T, _ = ESFUERZOS[esf]; parar = p.ruta("parar")
    if os.path.exists(parar): os.remove(parar)
    if esf == "noche":      # hasta la hora elegida
        h, m = map(int, (p.d.get("hasta") or "08:00").split(":")); a = time.localtime(); LIMITE = time.mktime((a.tm_year, a.tm_mon, a.tm_mday, h, m, 0, 0, 0, -1)); LIMITE += 86400 if LIMITE < time.time() + 60 else 0
    base = cabeza.Base.de(carpeta_base(p.d["base"]))
    with mp.get_context("fork").Pool(NUCLEOS) as pool:
        todas = cargar(p, esf, pool); revisar(todas); fotos = elegir(todas, tope); json.dump({f["archivo"]: dict(giro=round(f["giro"]), nitidez=round(f["nitidez"], 1), sirve=bool(sirve(f)), usada=any(f is x for x in fotos), chica=f["tam"] <= 130) if "P" in f else dict(error=f["error"]) for f in todas}, open(p.ruta("salida", "fotos.json"), "w"), ensure_ascii=False)
        falta = que_falta(todas, fotos)
        if falta: raise RuntimeError(falta)
        limpias = lambda l: [{k: f[k] for k in ("P", "cam", "grupo", "video", "archivo", "giro", "wh", "espejada")} for f in l]; decir(f"Ajustando la forma con {len(fotos)} fotos", .27)
        a, F = forma.ajustar(limpias(fotos), vueltas, lambda s, x: decir(s, .27 + .28 * x), paralelo=pool.map, ancla=2., sigma_foco=.2)
        if esf in ("fondo", "noche"): a, F = _insistir(p, a, F, fotos, vueltas, pool, esf, parar)
        if esf in ("fondo", "noche") and not os.path.exists(parar): a, F = _pixeles(a, F, fotos, pool, esf)
        m = forma.malla(a); esp = buscar_espejadas(m, F, pool) if len(F) >= 6 else []
        q, A, b, g = forma.enderezar(m)
        for f in F: f["cam"] = f["cam"].transformada(A, 1., b); f["ruta"] = next(x["ruta"] for x in fotos if x["archivo"] == f["archivo"]); f["nitidez"] = next(x["nitidez"] for x in fotos if x["archivo"] == f["archivo"])
        q, F, motor = _motor(p, q, F, parar); obs = _alrededor(p, todas, F, q, esf, pool)
        _pintar(p, base, q, F, T, esp, t0, obs, motor, esf, dict(rapido=0, normal=2, fondo=4, noche=40)[esf], parar, pool)


def _motor(p, q, F, parar):
    """Si esta instalado el motor de detalle, la cara de adentro la pone el. Si algo falla queda la de siempre."""
    if not p.d.get("motor", True) or not detalle.instalado(): return q, F, None
    try: r = detalle.cara(F, q, p.ruta("salida", "motor"), lambda t, x: decir(t, .56 + .07 * x), lambda: os.path.exists(parar))
    except Exception: import traceback; traceback.print_exc(); r = None
    if r is None: decir("El motor de detalle no pudo con estas fotos: sigo sin él", .63); return q, F, None
    return r["p"], corregir.acomodar_camaras(r["p"], F), r


def _alrededor(p, todas, F, q, esf, pool):
    """Que pelo tiene, visto desde todos lados. Si algun video da la vuelta a la cabeza se usa entero; si no, las fotos."""
    o = {}; videos = {}
    for f in todas:
        if f.get("video") and f["usar"]: videos.setdefault(f["video"], []).append(f)
    try:
        for v, c in videos.items():
            if not vuelta.da_la_vuelta(c): continue
            fs = [f["cam"].f / max(f["cam"].wh) for f in F if f["grupo"] == "video:" + v] or [f["cam"].f / max(f["cam"].wh) for f in F]; r = vuelta.de_video(c, q, float(np.median(fs)), pool, (1.,) if esf == "rapido" else (.85, 1., 1.2, 1.44), 75 if esf == "rapido" else 90, lambda t, x: decir(t, .56 + .07 * x))
            if r and r["ubicados"] > .6 * r["de"] and r["nota"] < 45: o = dict(obs=vuelta.observar(r["cuadros"], None), vistas=parecidos.vistas(r["cuadros"]), orejas=vuelta.orejas(r["cuadros"]), vuelta=dict(video=v, ubicados=r["ubicados"], de=r["de"], nota=r["nota"], foco=r["foco"])); decir(f"Vuelta completa: {r['ubicados']} de {r['de']} cuadros ubicados", .63); break
            decir("No pude seguir la cabeza en toda la vuelta: uso solo donde se ve la cara", .63)
        if not o: Q = vuelta.de_fotos([f for f in F if "ruta" in f], pool); o = dict(obs=vuelta.observar(Q, None), vistas=parecidos.vistas(Q), orejas=vuelta.orejas(Q))
    except Exception:      # sin esto la cara sale igual, con el pelo del jugador base
        import traceback; traceback.print_exc()
    return o


def _buscar_corte(base, cab, obs, esf, pool):
    """Cortes del juego que mas se parecen, por zona, y el craneo adaptado a esta persona."""
    if not obs.get("obs") or len(base.hP) != pelo.CUERO: return {}
    try:
        decir("Buscando cortes parecidos", .97); c = pelo.Corte(os.path.basename(base.paquete.carpeta), carpeta=base.paquete.carpeta); q, m = parecidos.craneo(obs["obs"], c.cP, c.cF); l, visto, fleq, ent = parecidos.buscar(obs["obs"], obs.get("vistas") or [], (cab.P, base.U, base.F, q, c.cU, c.cF), dict(rapido=30, normal=90, fondo=300, noche=700)[esf], 15, lambda g, x: pool.map(g, x, chunksize=1), 2 * NUCLEOS)
        o = obs["obs"]; return dict(cortes=l, visto=visto, flequillos=fleq, enteros=ent, pelado=bool((o["hay"][8:] * o["peso"][8:]).sum() / max(o["peso"][8:].sum(), 1e-6) < .12), cuero=(base.paquete.carpeta, q, m))
    except Exception: import traceback; traceback.print_exc(); return {}


def cabeza_de(p, r=None):
    """Carpeta de la cabeza que hay que usar: la del jugador base, o la del base con el pelo armado por partes."""
    base = carpeta_base(p.d["base"]); d = p.d.get("pelo") or {}
    if d.get("modo") != "partes" or not all(d.get(z) for z in pelo.ZONAS): return base
    c = pelo.Corte(os.path.basename(base), carpeta=base); q = c.cP
    if not c.unible: raise RuntimeError("Esa cabeza no permite cambiarle el pelo. Elegí otra en “Cabeza de”.")
    if r and r.get("obs"): q = r["cuero"][1] if r.get("cuero") and r["cuero"][0] == base else parecidos.craneo(r["obs"], c.cP, c.cF)[0]
    fl, vo = round(float(d.get("flequillo") or 0), 1), round(float(d.get("volumen") or 0)); ids = [str(d[z]) for z in pelo.ZONAS]; dest = p.ruta("salida", "pelo", "_".join([os.path.basename(base)] + ids + [hashlib.md5(np.round(q, 5).tobytes()).hexdigest()[:6]])); mismas = dest; dest += f"_f{fl:g}_v{vo}"; marca = max(os.path.getmtime(os.path.join(base, "#Win", "face.fpk")), os.path.getmtime(pelo.__file__))
    if not os.path.isdir(dest) or os.path.getmtime(dest) < marca:
        donde = os.path.dirname(dest); os.makedirs(donde, exist_ok=True)
        for x in sorted((os.path.join(donde, x) for x in os.listdir(donde)), key=os.path.getmtime)[:-8]: shutil.rmtree(x, ignore_errors=True)      # se guardan los ultimos, son 3 MB cada uno
        igual = next((os.path.join(donde, x) for x in os.listdir(donde) if os.path.join(donde, x).startswith(mismas + "_f") and not x.endswith(".armando") and os.path.getmtime(os.path.join(donde, x)) >= marca), None); pelo.guardar_mezcla(pelo.Mezcla(dict(zip(pelo.ZONAS, ids)), cuero=q, flequillo=fl, volumen=vo), c, dest, igual, pelado=bool(r and r.get("pelado") and all(r["cortes"][z][0][0] == i for z, i in zip(pelo.ZONAS, ids))))
    return dest


def _insistir(p, a, F, fotos, vueltas, pool, esf, parar):
    """Saca las fotos que no cierran con el resto y vuelve a ajustar."""
    for i in range(3 if esf == "noche" else 1):
        if os.path.exists(parar): break
        med = np.median([f["error"] for f in F]); buenas = [f for f in F if f["error"] < 2. * med]
        for lado in (-1, 1):      # nunca dejar un costado sin ninguna foto
            c = [f for f in F if 20 < lado * f["cam"].angulos()[0] < 58]
            if c and not any(f is x for f in c for x in buenas): buenas.append(min(c, key=lambda f: f["error"]))
        if len(buenas) >= len(F) or len(buenas) < 5: break
        decir(f"Descarto {len(F) - len(buenas)} foto(s) que no cierran con las demás", .56); F = [{k: f[k] for k in ("P", "cam", "grupo", "video", "archivo", "giro", "wh", "espejada")} for f in buenas]
        a, F = forma.ajustar(F, vueltas, lambda s, x: decir(s, .56 + .06 * x), inicio=a, paralelo=pool.map, ancla=2., sigma_foco=.2)
    return a, F


def _pixeles(a, F, fotos, pool, esf):
    """Afinado denso. Abre las fotos solo mientras las necesita."""
    F = sorted(F, key=lambda f: -next(x["nitidez"] for x in fotos if x["archivo"] == f["archivo"]))[:24 if esf == "fondo" else 60]
    for f, g in zip(F, pool.imap(_contraste, [(next(x["ruta"] for x in fotos if x["archivo"] == f["archivo"]), f["espejada"], f["P"]) for f in F])): f["g"] = g
    a2, F2, n = denso.afinar(a, F, cuantas=3 if esf == "fondo" else 6, paso=14 if esf == "fondo" else 9, mapa=pool.imap, aviso=lambda s, x: decir(s, .56 + .07 * x)); return (a2, F2) if n > 300 else (a, F)


def _contraste(x):
    im = leer(x[0], 1600); return denso.preparar(dict(im=im[:, ::-1] if x[1] else im, P=x[2]))


def _corregir(p, base, q, F, capas_de, veces, parar, pool, directo=False):
    """Compara la cara pintada con las fotos y corrige. Solo se queda con un cambio si mejora fotos que no usó para calcularlo."""
    fondo = piel.Fondo(base, 1024); F = [dict(f) for f in F]; prueba = F[2::4] if len(F) >= 8 else F; resto = [f for f in F if not any(f is x for x in prueba)] if len(F) >= 8 else F
    def ver(m, G): c = cabeza.Cabeza(base, m, directo=directo); return c, piel.componer(capas_de(c), fondo)[0]
    c, rgb = ver(q, F); mejor = corregir.error(corregir.medir(c, rgb, prueba, pool.map)); inicio = mejor; fuerza = .8; fallas = 0
    for i in range(veces):
        if os.path.exists(parar) or time.time() > LIMITE: break
        decir(f"Comparando con tus fotos y corrigiendo ({mejor:.2f} mm)", .80 + .10 * min(i / max(veces, 1), 1)); res = corregir.medir(c, rgb, resto, pool.map); m = corregir.paso(q, resto, res, fuerza); G = corregir.acomodar_camaras(m, [dict(f) for f in F]); P = [next(g for g in G if g["archivo"] == f["archivo"]) for f in prueba]; c2, rgb2 = ver(m, G); e = corregir.error(corregir.medir(c2, rgb2, P, pool.map))
        if e < mejor - .004: q, F, c, rgb, mejor, fallas = m, G, c2, rgb2, e, 0; prueba = P; resto = [f for f in F if not any(f is x for x in prueba)] if len(F) >= 8 else F
        else:
            fuerza *= .6; fallas += 1
            if fallas >= 3: break
    return q, F, inicio, mejor


LIMITE = float("inf")


def _pintar(p, base, q, F, T, esp, t0, obs, motor, esf, veces, parar, pool):
    directo = motor is not None; cab = cabeza.Cabeza(base, q, directo=directo); decir("Mirando qué es piel y qué es pelo", .64); sel = piel.elegir(_con_imagen(F))
    usadas = {id(f): f for f in sel.values() if f is not None}
    for f in usadas.values(): z = detector.zonas(f["im"].astype("f4") / 255, f["P"]); f["cara"] = z[..., 3]; f["pelo"] = _color_pelo(f["im"], z)
    lista = list(usadas.values()) + [f for f in F if id(f) not in usadas and "im" in f][:4]; barba = p.d.get("barba", "auto"); antes = despues = None
    if veces:
        im = {f["archivo"]: f for f in lista}; q, F, antes, despues = _corregir(p, base, q, [{k: v for k, v in f.items() if k not in ("im", "cara", "g")} for f in F], lambda c: piel.capas(base, c, lista, 1024, barba=barba, limpia=False), veces, parar, pool, directo); cab = cabeza.Cabeza(base, q, directo=directo)
        for f in F:
            if f["archivo"] in im: im[f["archivo"]]["cam"] = f["cam"]
    rel = registro.relieve(cab, motor["H"], motor["T"]) if directo else None; mover = _cejas(base, cab, F, lista, barba, rel, pool) if veces else (0., 0.)
    capas = piel.capas(base, cab, lista, T, lambda s, x: decir(s, .90 + .06 * x), barba=barba, motor=rel, mover=mover); pelos = [f["pelo"] for f in usadas.values() if f.get("pelo") is not None]
    capas["pelo"] = np.median(pelos, 0).astype("f4") if pelos else None; obs.update(_buscar_corte(base, cab, obs, esf, pool)); decir("Guardando", .99); fotos = [dict(archivo=f["archivo"], ruta=f["ruta"], espejada=f["espejada"], cam=f["cam"].a_dic(), P=f["P"].astype("f4"), error=f["error"], giro=f["cam"].angulos()[0], nitidez=f["nitidez"]) for f in F]
    r = dict(version=VERSION, p=q, fotos=fotos, capas=capas, base=base.paquete.carpeta, pelo=np.median(pelos, 0) if pelos else None, motor=motor and motor["fotos"], espejadas=esp, segundos=time.time() - t0, **obs); a = p.ruta("salida", "resultado.pkl"); pickle.dump(r, open(a + ".tmp", "wb")); os.replace(a + ".tmp", a)
    err = float(np.median([f["error"] for f in F])); decir("Listo", 1., fin=True, segundos=round(time.time() - t0), fotos=len(F), error=round(err, 2), antes=antes and round(antes, 2), despues=despues and round(despues, 2), motor=motor and motor["fotos"], espejadas=[e[0] for e in esp], elegidas=capas["elegidas"], vuelta=f"{obs['vuelta']['ubicados']} de {obs['vuelta']['de']} cuadros" if obs.get("vuelta") else None)


def _cejas(base, cab, F, lista, barba, rel, pool):
    """Pinta, mira donde cayeron las cejas y las acomoda. Un corrimiento de 1 mm ya cambia la expresion."""
    decir("Acomodando las cejas", .90); m = (0., 0.); fondo = piel.Fondo(base, 1024); fr = sorted([{k: v for k, v in f.items() if k not in ("im", "cara", "g")} for f in F if abs(f["cam"].angulos()[0]) < 20], key=lambda f: -f["nitidez"])[:6]
    for _ in range(2 if fr else 0): rgb = piel.componer(piel.capas(base, cab, lista, 1024, barba=barba, motor=rel, mover=m), fondo)[0]; m = corregir.cejas(cab.estadistica, corregir.medir(cab, rgb, fr, pool.map), m)
    return m


def _con_imagen(F):
    """Abre solo las que tienen chance de usarse para pintar."""
    c = sorted(F, key=lambda f: -f["nitidez"]); fr = [f for f in c if abs(f["cam"].angulos()[0]) < 20][:8] or c[:3]; la = [f for f in c if 20 < f["cam"].angulos()[0] < 58][:3] + [f for f in c if -58 < f["cam"].angulos()[0] < -20][:3]
    for f in fr + la:
        if "im" not in f: im = leer(f["ruta"], 1600); f["im"] = ((im[:, ::-1] if f["espejada"] else im) * 255 + .5).astype("u1")
    return fr + la


def _color_pelo(im, z):
    m = z[..., 1] > .85
    return np.median(im[m], 0) / 255 if m.sum() > 400 else None


def carpeta_base(b):
    """La base puede ser un ID o una carpeta."""
    if os.path.isdir(str(b)): return str(b)
    c = juego.carpeta_cara(b, destino=False)
    if not c: raise RuntimeError(f"El jugador base {b} no tiene cara propia en el juego. Elegí otro.")
    return c


if __name__ == "__main__":
    try: armar(sys.argv[1])
    except RuntimeError as e: decir(str(e), None, error=True); sys.exit(1)
    except Exception as e:
        import traceback; traceback.print_exc(); decir(f"Algo falló: {e}", None, error=True); sys.exit(1)
