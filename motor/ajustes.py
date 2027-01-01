"""Carpetas y opciones. El programa y los datos de cada uno van separados: actualizar no toca proyectos ni respaldos."""
import json, os, sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS, TERCEROS = os.path.join(RAIZ, "datos"), os.path.join(RAIZ, "terceros")


def _casa():
    if os.environ.get("MFE_DATOS"): return os.path.abspath(os.path.expanduser(os.environ["MFE_DATOS"]))
    if os.name == "nt": return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "Monzabj Face Editor")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "monzabj-face-editor")


CASA = _casa()                                                       # lo que es de cada persona
PROYECTOS, RESPALDOS = os.path.join(CASA, "proyectos"), os.path.join(CASA, "respaldos")
DEL_JUEGO = os.path.join(CASA, "del-juego")                          # lo que se saca del juego la primera vez (ver juego.preparar)
ARCHIVO = os.path.join(CASA, "ajustes.json")
FIJOS = dict(juego="", sider="", apodos={}, base="142470", idioma="", buscar_version=True)      # base: cabeza de tamaño promedio y sin barba
REAL, MINI = "Asset/model/character/face/real", "common/render/symbol/player"
_leido = [None, None]


def leer():
    try: m = os.stat(ARCHIVO).st_mtime_ns
    except OSError: m = None
    if _leido[0] != m or _leido[1] is None:
        d = json.loads(json.dumps(FIJOS))
        try:
            with open(ARCHIVO, encoding="utf8") as f: d.update(json.load(f))
        except (OSError, ValueError): pass
        _leido[:] = [m, d]
    return json.loads(json.dumps(_leido[1]))


def guardar(d):
    os.makedirs(CASA, exist_ok=True); tmp = ARCHIVO + ".tmp"
    with open(tmp, "w", encoding="utf8") as f: json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, ARCHIVO); _leido[:] = [None, None]


def cambiar(**k): d = leer(); d.update(k); guardar(d)


def version():
    try:
        with open(os.path.join(RAIZ, "VERSION"), encoding="utf8") as f: return f.read().strip()
    except OSError: return "0"


def motor_marca():
    """Huella de lo que pide el motor de detalle en esta version: si cambia, hay que bajarlo de nuevo."""
    import hashlib
    return hashlib.sha256(b"".join(open(os.path.join(RAIZ, "detalle", f), "rb").read() for f in ("archivos.txt", "requisitos.txt"))).hexdigest()[:16]


def motor_puesto():
    try: return open(os.path.join(CASA, "motor-de-detalle", "listo")).read() == motor_marca()
    except OSError: return False
