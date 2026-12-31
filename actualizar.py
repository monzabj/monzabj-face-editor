"""Buscar y poner la ultima version. El trabajo lo hace instalar.sh, que es el mismo instalador de la primera vez."""
import json, os, re, subprocess, sys, time, urllib.request
from motor import ajustes

REPO = "monzabj/monzabj-face-editor"
PAGINA = f"https://github.com/{REPO}"


def _numeros(v): return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def ultima(espera=8):
    """Numero de la ultima version publicada. No usa la API de GitHub (que tiene limite): mira a donde lleva /releases/latest."""
    r = urllib.request.Request(f"{PAGINA}/releases/latest", method="HEAD", headers={"User-Agent": "monzabj-face-editor"})
    with urllib.request.urlopen(r, timeout=espera) as x: e = re.search(r"/tag/v?([\d.]+)", x.geturl())
    return e[1] if e else None


def hay_nueva():
    """La version nueva, o None si esta es la ultima (o no hay internet)."""
    try: v = ultima()
    except Exception: return None
    return v if v and _numeros(v) > _numeros(ajustes.version()) else None


def instalada():
    """¿Es una copia puesta por el instalador? (y no una carpeta de codigo suelta)"""
    return os.path.isfile(os.path.join(ajustes.RAIZ, "instalar.sh")) and os.path.basename(os.path.dirname(ajustes.RAIZ)) == "programa"


def toca_buscar():
    """Una vez por dia, si no se desactivo."""
    a = ajustes.leer(); return a.get("buscar_version", True) and time.time() - a.get("ultima_busqueda", 0) > 20 * 3600


def actualizar(aviso=lambda t: None):
    """Baja e instala la ultima. Devuelve None si salio bien o el texto del error."""
    p = subprocess.Popen(["bash", os.path.join(ajustes.RAIZ, "instalar.sh"), "--actualizar"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, MFE_DATOS=ajustes.CASA)); ult = ""
    for l in p.stdout:
        l = l.strip()
        if l: ult = l; aviso(l)
    return None if p.wait() == 0 else ult or "Falló la actualización."


def reabrir():
    """Cierra esta ventana y abre la version recien puesta."""
    c = os.path.join(ajustes.CASA, "abrir"); os.execv("/bin/bash", ["bash", c]) if os.path.exists(c) else os.execv(sys.executable, [sys.executable, os.path.join(ajustes.RAIZ, "ventana.py")])
