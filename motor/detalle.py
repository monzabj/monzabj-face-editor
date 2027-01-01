"""Motor de detalle (opcional): arma la cara en 3D con HRN, de Biwen Lei y otros (Alibaba), licencia Apache 2.0.

No viene con la app. Si se pide, se baja de las paginas de sus autores y queda en una carpeta aparte, con su propio Python.
Anda con el procesador, sin placa de video. Incluye el Basel Face Model, que es solo para uso personal y de investigacion."""
import concurrent.futures as cf, hashlib, os, shutil, subprocess, sys, urllib.request
import numpy as np
from . import ajustes, detector, forma, registro
from .imagen import leer

AQUI = os.path.join(ajustes.RAIZ, "detalle"); DONDE = os.path.join(ajustes.CASA, "motor-de-detalle"); CODIGO = os.path.join(DONDE, "codigo"); PYTHON = os.path.join(DONDE, "python", "bin", "python"); PAGINA = "https://github.com/youngLBW/HRN"
M68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
TOPE = 7      # fotos: con mas tarda mucho y no mejora


def _lista(): return [l.split() for l in open(os.path.join(AQUI, "archivos.txt")) if l.strip()]


instalado = ajustes.motor_puesto


def megas(): return round(sum(int(x[1]) for x in _lista()) / 1e6)


def borrar(): shutil.rmtree(DONDE, ignore_errors=True)


def _huella(f):
    h = hashlib.sha256()
    with open(f, "rb") as a:
        while b := a.read(1 << 20): h.update(b)
    return h.hexdigest()


def _uv():
    d = os.path.join(ajustes.CASA, "herramientas"); c = [os.path.join(d, x) for x in sorted(os.listdir(d)) if x.startswith("uv-")] if os.path.isdir(d) else []; u = c[-1] if c else shutil.which("uv")
    if not u: raise RuntimeError("Para esto hace falta la app instalada con el instalador (trae lo que arma el Python aparte).")
    return u


def instalar(aviso=lambda t, x: None, parar=lambda: False):
    """Baja todo a una carpeta aparte y revisa que cada archivo sea el original. Si se corta, la proxima sigue de donde iba."""
    lista = _lista(); total = sum(int(x[1]) for x in lista); hecho = [0]; libre = shutil.disk_usage(ajustes.CASA).free
    if libre < 4e9: raise RuntimeError(f"Hacen falta 4 GB libres en el disco y quedan {libre / 1e9:.1f}.")
    bajados = os.path.join(DONDE, "bajados"); os.makedirs(bajados, exist_ok=True)

    def uno(x):
        h, peso, nombre, url = x; d = os.path.join(bajados, nombre); os.makedirs(os.path.dirname(d), exist_ok=True)
        for _ in range(3):
            if not (os.path.exists(d) and os.path.getsize(d) == int(peso)):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "monzabj-face-editor"}), timeout=60) as r, open(d + ".parte", "wb") as f:
                        while b := r.read(1 << 18):
                            if parar(): return
                            f.write(b); hecho[0] += len(b); aviso(f"Bajando el motor: {hecho[0] / 1e6:.0f} de {total / 1e6:.0f} MB", min(.75 * hecho[0] / total, .75))
                    os.replace(d + ".parte", d)
                except OSError: continue
            if _huella(d) == h: return True
            os.remove(d)
        raise RuntimeError(f"No pude bajar {os.path.basename(nombre)}. Probá de nuevo: sigue desde donde quedó.")
    with cf.ThreadPoolExecutor(4) as e: list(e.map(uno, lista))
    if parar(): raise RuntimeError("Cancelado. Lo que ya bajó queda para la próxima.")
    aviso("Armando el Python del motor (unos 250 MB más)", .78); uv = _uv(); amb = os.path.join(DONDE, "python"); cache = os.path.join(DONDE, "cache"); shutil.rmtree(amb, ignore_errors=True); env = dict(os.environ, UV_CACHE_DIR=cache, UV_NO_CONFIG="1", UV_PYTHON_INSTALL_DIR=os.path.join(ajustes.CASA, "python"))
    for c in (["venv", "-q", "--python", os.path.realpath(sys.executable), amb], ["pip", "install", "-q", "--require-hashes", "--only-binary", ":all:", "--python", PYTHON, "-r", os.path.join(AQUI, "requisitos.txt")]):
        r = subprocess.run([uv, *c], env=env, capture_output=True, text=True)
        if r.returncode: raise RuntimeError("No pude armar el Python del motor: " + (r.stderr.strip().splitlines() or ["sin detalle"])[-1])
    shutil.rmtree(cache, ignore_errors=True); aviso("Terminando", .97); _preparar_codigo(bajados)
    with open(os.path.join(DONDE, "listo"), "w") as f: f.write(ajustes.motor_marca())
    aviso("Listo", 1.)


def _preparar_codigo(bajados):
    """Deja el codigo listo para andar sin placa de video. Los archivos grandes se enlazan, no se copian."""
    import re
    shutil.rmtree(CODIGO, ignore_errors=True)
    for _, _, n, _ in _lista():
        o, d = os.path.join(bajados, n), os.path.join(CODIGO, n); os.makedirs(os.path.dirname(d), exist_ok=True)
        if n.endswith(".py"):
            s = open(o, encoding="utf8").read(); s = re.sub(r"torch\.cuda\.set_device\([^)]*\)", "pass", s); s = re.sub(r"['\"]cuda(:0)?['\"]", "'cpu'", s).replace("torch.device(0)", "torch.device('cpu')").replace(".cuda()", ".cpu()"); open(d, "w", encoding="utf8").write(s)
        else: os.symlink(os.path.relpath(o, os.path.dirname(d)), d)


def elegir(fotos):
    """Las mas utiles: casi de frente, con la boca cerrada y nitidas, y una de cada costado."""
    def nota(f): P = f["P"]; i = np.linalg.norm(P[468, :2] - P[473, :2]) + 1e-6; return min(f.get("nitidez", 1), 5) / 5 + .8 * min(i / 160, 1.) - 6 * max(np.linalg.norm(P[13, :2] - P[14, :2]) / i - .03, 0)
    g = lambda f: f["cam"].angulos()[0]; fr = sorted([f for f in fotos if abs(g(f)) < 20], key=lambda f: -nota(f) + abs(g(f)) / 40)[:TOPE - 2]
    return fr, [max(c, key=nota) for c in ([f for f in fotos if 22 < s * g(f) < 48] for s in (1, -1)) if c]


def cara(fotos, p0, trabajo, aviso=lambda t, x: None, parar=lambda: False):
    """Devuelve dict(p, H, T) con la cabeza nueva, o None si no se pudo (queda la de siempre)."""
    frente, lados = elegir(fotos)
    if not frente: return None
    shutil.rmtree(trabajo, ignore_errors=True); os.makedirs(trabajo); puntos = []
    for i, f in enumerate(frente + lados):
        im = leer(f["ruta"], 2048); ch = leer(f["ruta"], 1600)
        if f["espejada"]: im, ch = im[:, ::-1], ch[:, ::-1]
        k = max(im.shape[:2]) / max(f["wh"]); P = f["P"][:, :2] * k; puntos.append(P); z = detector.zonas(np.ascontiguousarray(ch), f["P"])[..., 3]; h, w = im.shape[:2]; from PIL import Image; m = np.asarray(Image.fromarray((np.clip(z, 0, 1) * 255).astype("u1")).resize((w, h), Image.BILINEAR))
        np.savez(os.path.join(trabajo, f"f{i}.npz"), im=(np.clip(im, 0, 1) * 255 + .5).astype("u1"), p5=np.stack([(P[33] + P[133]) / 2, (P[362] + P[263]) / 2, P[1], P[61], P[291]]), p68=P[M68], masc=m)
    q = subprocess.Popen([PYTHON, "-I", os.path.join(AQUI, "correr.py"), CODIGO, trabajo], stdout=subprocess.PIPE, stderr=open(os.path.join(trabajo, "errores.txt"), "w"), text=True, env={k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "PYTHONPATH", "PYTHONHOME")})
    for l in q.stdout:
        if l.startswith("avance"): aviso("Motor de detalle: mirando la cara en 3D", float(l.split()[1]))
        if parar(): q.kill(); break
    if q.wait() or not os.path.exists(os.path.join(trabajo, "cara.npz")): return None
    with np.load(os.path.join(trabajo, "cara.npz")) as z: r = {k: z[k] for k in z.files}
    n = len(frente); r = dict(r, caras=r["caras"][:n], proy=r["proy"][:n], M=r["M"][:n]); p, H, T = registro.unir(p0, r, puntos[:n]); shutil.rmtree(trabajo, ignore_errors=True); return dict(p=p, H=H, T=T, fotos=len(puntos))


if __name__ == "__main__":      # lo llama la ventana:  python -m motor.detalle instalar
    import json
    try: instalar(lambda t, x: print(json.dumps(dict(texto=t, avance=round(x, 3)), ensure_ascii=False), flush=True)); print(json.dumps(dict(fin=True)), flush=True)
    except Exception as e: print(json.dumps(dict(error=str(e)), ensure_ascii=False), flush=True); sys.exit(1)
