"""El juego y su Sider: donde estan, de que carpetas salen las caras, donde se instalan, y lo poco que hay que sacarle al juego
la primera vez. No usa numpy salvo en preparar(): la ventana lo importa directamente."""
import glob, json, os, re, shutil, sys, time
from . import ajustes

EXES = ("fl_2027.exe", "fl_2026.exe", "fl_2025.exe", "fl_2024.exe", "pes2021.exe", "fl_*.exe")
NUESTRA = "Monzabj Faces"                                  # carpeta de livecpk donde se instala si no hay otra mejor
_raices = {}


# ---------- encontrar el juego ----------
def _es_juego(c):
    try: n = {x.lower() for x in os.listdir(c)}
    except OSError: return False
    return any(re.fullmatch(e.replace(".", r"\.").replace("*", ".*"), x) for e in EXES for x in n)


def carpeta_sider(juego):
    """Carpeta que tiene sider.ini, adentro del juego o al lado."""
    for p in ("SiderAddons", "sider*", "Sider*", "*/sider*", "*/Sider*", "."):
        for c in sorted(glob.glob(os.path.join(glob.escape(juego), p))):
            if os.path.isfile(os.path.join(c, "sider.ini")): return os.path.normpath(c)
    return ""


def buscar():
    """Busca el juego en los lugares de siempre (discos, Steam, Lutris, Heroic, Bottles). Devuelve una lista de carpetas."""
    h = os.path.expanduser("~"); u = os.path.basename(h); lugares = [h, *(os.path.join(h, x) for x in ("Games", "Juegos", "games", "Downloads", "Descargas", ".wine/drive_c", ".wine/drive_c/Program Files", ".wine/drive_c/Program Files (x86)", ".local/share/Steam/steamapps/common", ".steam/steam/steamapps/common", ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common")), *glob.glob(f"/run/media/{u}/*"), *glob.glob("/run/media/system/*"), *glob.glob(f"/media/{u}/*"), *glob.glob("/media/*"), *glob.glob("/mnt/*"), *glob.glob(h + "/Games/*/drive_c"), *glob.glob(h + "/.var/app/com.usebottles.bottles/data/bottles/bottles/*/drive_c")]
    if os.name == "nt": lugares = [f"{d}:\\" for d in "CDEFGH"] + [f"{d}:\\{x}" for d in "CDEFGH" for x in ("Games", "Juegos", "Program Files (x86)", "Program Files", "Program Files (x86)\\Steam\\steamapps\\common")]
    r, vistos = [], set()
    for l in lugares:
        for p in (l, *(glob.glob(os.path.join(glob.escape(l), "*")) if os.path.isdir(l) else []), *(glob.glob(os.path.join(glob.escape(l), "*", "*")) if l != h and os.path.isdir(l) else [])):
            q = os.path.realpath(p)
            if q in vistos: continue
            vistos.add(q)
            if os.path.isdir(p) and _es_juego(p): r.append(p)
    return sorted(r, key=lambda c: (not carpeta_sider(c), c))


def listo():
    """None si esta todo, o que falta: 'juego', 'sider' o 'preparar'."""
    a = ajustes.leer()
    if not a["juego"] or not os.path.isdir(a["juego"]): return "juego"
    if not os.path.isfile(os.path.join(sider(), "sider.ini")): return "sider"
    return None if all(os.path.exists(os.path.join(ajustes.DEL_JUEGO, x)) for x in ("mouth.fmdl", "piel.npy", "jugadores.tsv")) else "preparar"


def elegir(carpeta):
    """Usar esta carpeta como juego. Devuelve lo que falta (ver listo)."""
    ajustes.cambiar(juego=carpeta, sider=carpeta_sider(carpeta)); _raices.clear(); return listo()


def sider(): a = ajustes.leer(); return a["sider"] or carpeta_sider(a["juego"] or "/no/existe")


# ---------- carpetas de Sider ----------
def _sin_mayusculas(base, ruta):
    """Encuentra una ruta de Windows dentro de base sin importar mayusculas. None si no existe."""
    c = base
    for p in [x for x in re.split(r"[\\/]+", ruta) if x not in ("", ".")]:
        if p == "..": c = os.path.dirname(c); continue
        d = os.path.join(c, p)
        if not os.path.exists(d):
            try: d = next((os.path.join(c, x) for x in os.listdir(c) if x.lower() == p.lower()), None)
            except OSError: d = None
            if d is None: return None
        c = d
    return c


def raices():
    """Carpetas cpk.root activas de sider.ini, en orden: la primera gana. [(texto, carpeta real)]"""
    s = sider(); f = os.path.join(s, "sider.ini")
    try: m = os.stat(f).st_mtime_ns
    except OSError: return []
    if _raices.get("m") != (f, m):
        r = []
        with open(f, encoding="utf8", errors="replace") as x:
            for l in x:
                e = re.match(r'\s*cpk\.root\s*=\s*"?([^"\r\n]+)"?', l)
                if e:
                    t = e[1].strip(); c = _sin_mayusculas(s, t) if not re.match(r"[A-Za-z]:", t) else (t if os.path.isdir(t) else None)
                    if c and os.path.isdir(c): r.append((t, c))
        _raices.clear(); _raices.update(m=(f, m), r=r, caras=[(t, q) for t, c in r if (q := _sin_mayusculas(c, ajustes.REAL))], minis=[(t, q) for t, c in r if (q := _sin_mayusculas(c, ajustes.MINI))])
    return _raices["r"]


def _donde(que): raices(); return _raices.get(que, [])


def destino():
    """(carpeta de livecpk donde se instala, si ya esta primera en sider.ini). Si la primera carpeta es de caras sueltas, se usa esa."""
    r = raices()
    if r:
        n = os.path.basename(os.path.normpath(r[0][1])); q = _sin_mayusculas(r[0][1], ajustes.REAL)
        if n.lower() in (NUESTRA.lower(), "ai-faces") or (q and len(os.listdir(q)) < 60): return r[0][1], True
    c = _sin_mayusculas(sider(), "livecpk") or os.path.join(sider(), "livecpk"); return os.path.join(c, NUESTRA), False


def activar_destino():
    """Pone nuestra carpeta como la primera de sider.ini, con respaldo del original. Devuelve la carpeta."""
    c, ya = destino()
    if ya: return c
    f = os.path.join(sider(), "sider.ini"); r = os.path.join(ajustes.RESPALDOS, "sider"); os.makedirs(r, exist_ok=True); shutil.copy2(f, os.path.join(r, "sider_" + time.strftime("%Y-%m-%d_%H-%M-%S") + ".ini"))
    with open(f, "rb") as x: b = x.read()
    fin = b"\r\n" if b"\r\n" in b else b"\n"; linea = b'cpk.root = ".\\livecpk\\' + NUESTRA.encode() + b'"' + fin; e = re.search(rb"(?m)^[ \t]*cpk\.root\s*=", b) or re.search(rb"(?mi)^[ \t]*\[sider\][^\n]*\n", b)
    p = 0 if not e else e.start() if b"cpk.root" in e[0] else e.end(); n = b[:p] + linea + b[p:]; os.makedirs(os.path.join(c, *ajustes.REAL.split("/")), exist_ok=True)
    with open(f + ".tmp", "wb") as x: x.write(n)
    os.replace(f + ".tmp", f); _raices.clear(); return c


def carpeta_cara(id_, destino=True):
    """Carpeta de la cara de un jugador. destino=False: la que usa hoy el juego (la primera en el orden de Sider)."""
    if destino: return os.path.join(globals()["destino"]()[0], *ajustes.REAL.split("/"), str(id_))
    for _, c in _donde("caras"):
        p = os.path.join(c, str(id_))
        if os.path.exists(os.path.join(p, "#Win", "face.fpk")): return p
    return None


def carpeta_mini(): return os.path.join(destino()[0], *ajustes.MINI.split("/"))


def mini_actual(id_):
    """La miniface que muestra hoy el juego para ese jugador: la del primer mod que la tenga o, si no, la que trae el juego. Devuelve (bytes del .dds o None, de donde sale)."""
    n = f"{int(id_)}.dds"
    for _, c in raices():
        d = _sin_mayusculas(c, ajustes.MINI); f = d and _sin_mayusculas(d, n)
        if f:
            with open(f, "rb") as x: return x.read(), "instalada" if os.path.normpath(c) == os.path.normpath(destino()[0]) else os.path.basename(os.path.normpath(c))
    from . import modelo
    from pes_file_tools.cpk import CpkReader
    for c, hay in _indice_minis():
        if n not in hay: continue
        r = CpkReader()
        try: r.open(c); return modelo.sin_comprimir(r.readFile(next(e for e in r.files if e.name.lower().replace("\\", "/").endswith("render/symbol/player/" + n)))), "la que trae el juego"
        finally: _cerrar(r)
    return None, ""


def _indice_minis():
    """[(cpk del juego, {sus minifaces})], el que manda primero. Revisar todos lleva unos segundos: queda anotado y solo se vuelven a mirar los que cambian."""
    from pes_file_tools.cpk import CpkReader
    j = ajustes.leer()["juego"]; todos = [f for d in ("download", "Data") if (q := _sin_mayusculas(j, d)) for f in sorted(glob.glob(os.path.join(glob.escape(q), "*.cpk")), reverse=True)]; anotado = os.path.join(ajustes.DEL_JUEGO, "minis.json")
    try:
        with open(anotado, encoding="utf8") as x: v = json.load(x)
    except (OSError, ValueError): v = {}
    nuevo = {}
    for c in todos:
        e = os.stat(c); k = [e.st_size, int(e.st_mtime)]; nuevo[c] = v[c] if c in v and v[c][0] == k else [k, _minis_de(c, CpkReader())]
    if nuevo != v:
        os.makedirs(ajustes.DEL_JUEGO, exist_ok=True)
        with open(anotado + ".tmp", "w", encoding="utf8") as x: json.dump(nuevo, x)
        os.replace(anotado + ".tmp", anotado)
    return [(c, set(nuevo[c][1])) for c in todos]


def _minis_de(c, r):
    try: r.open(c); return [x.rsplit("/", 1)[-1] for e in r.files if "render/symbol/player/" in (x := e.name.lower().replace("\\", "/"))]
    except Exception: return []      # hay cpk con otro formato
    finally: _cerrar(r)


def _cerrar(r):
    try: r.close()
    except Exception: pass


def abierto():
    """¿Esta corriendo el juego o Sider?"""
    if os.name == "nt":
        import subprocess; t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower(); return any(x in t for x in ('"sider.exe"', '"pes2021.exe"', '"fl_20'))
    for p in glob.glob("/proc/[0-9]*/comm"):
        try:
            with open(p) as f: n = f.read().strip().lower()
        except OSError: continue
        if re.match(r"(fl_20\d\d|pes2021|sider)", n): return True
    return False


# ---------- lo que se saca del juego una sola vez ----------
def preparar(aviso=lambda t, x: None):
    """Saca del juego lo que la app necesita y no se puede repartir con ella: la boca, la lista de jugadores y una piel promedio."""
    from . import jugadores
    os.makedirs(ajustes.DEL_JUEGO, exist_ok=True); aviso("Leyendo la lista de jugadores", .05); jugadores.armar_indice(); aviso("Buscando la boca del juego", .3); _boca(); aviso("Armando una piel promedio", .45); _piel(aviso); aviso("Listo", 1.)


def _boca():
    from . import modelo
    from pes_file_tools.cpk import CpkReader
    d = _sin_mayusculas(ajustes.leer()["juego"], "Data") or ajustes.leer()["juego"]; archivos = sorted(glob.glob(os.path.join(glob.escape(d), "*.cpk")), key=lambda p: ("dt00" not in p.lower(), os.path.getsize(p)))
    for c in archivos:
        r = CpkReader()
        try:
            r.open(c)
            for e in r.files:
                if e.name.lower().replace("\\", "/").endswith("model/character/common/mouth.fmdl"):
                    b = modelo.sin_comprimir(r.readFile(e)); modelo.Modelo(b); f = os.path.join(ajustes.DEL_JUEGO, "mouth.fmdl")
                    with open(f + ".tmp", "wb") as x: x.write(b)
                    os.replace(f + ".tmp", f); return
        except Exception: pass      # hay cpk con otro formato: se prueba el siguiente
        finally:
            try: r.close()
            except Exception: pass
    raise RuntimeError("No encontré la boca del juego en la carpeta Data. ¿Es una instalación completa?")


def ids_con_cara():
    """Todos los jugadores que tienen cara propia, en el orden que usa el juego."""
    v = {}
    for _, c in _donde("caras"):
        for i in os.listdir(c):
            if i.isdigit(): v.setdefault(i, c)
    return v


def _piel(aviso):
    """Textura de una cara cualquiera, sin rasgos de nadie: la mediana de 25 jugadores."""
    import numpy as np
    from . import pes
    ids = sorted(ids_con_cara(), key=int)
    if len(ids) < 25: raise RuntimeError("Tu juego casi no tiene caras en Sider. Hace falta un pack de caras (Football Life ya trae uno): de ahí salen cabezas y pelos.")
    q = []
    for k, i in enumerate(np.random.default_rng(21).permutation(ids)):
        try:
            p = pes.Paquete(carpeta_cara(i, destino=False), True); a = pes.ftex_a_imagen(p.textura("face_bsm_alp"), "rgb", 1024)
            if p.cuero is not None and a.shape[:2] == (1024, 1024) and .22 < a[230:300, 400:620].mean() < .72: q.append((a * 255).astype("u1")); aviso("Armando una piel promedio", .45 + .5 * len(q) / 25)
        except Exception: pass
        if len(q) == 25 or k > 400: break
    if len(q) < 9: raise RuntimeError("No pude leer las caras de tu juego.")
    f = os.path.join(ajustes.DEL_JUEGO, "piel.npy"); np.save(f + ".tmp.npy", np.median(q, 0).astype("u1")); os.replace(f + ".tmp.npy", f)


if __name__ == "__main__":
    dec = lambda t, x: print(json.dumps(dict(texto=t, avance=x), ensure_ascii=False), flush=True)
    try: preparar(dec); print(json.dumps(dict(texto="Listo", avance=1., fin=True)), flush=True)
    except Exception as e: import traceback; traceback.print_exc(); print(json.dumps(dict(texto=str(e), error=True), ensure_ascii=False), flush=True); sys.exit(1)
