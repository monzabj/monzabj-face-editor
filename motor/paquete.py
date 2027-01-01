"""Escribe la cara en el formato del juego, la instala en el ID elegido y guarda respaldo de lo que habia."""
import json, os, shutil, time
from pathlib import Path
import numpy as np
from . import ajustes, dds, juego, pes, rapido
from .imagen import borroso, brillo, escalon as esc
from .piel import Lienzo, _a

N = pes.N; RESPALDOS = ajustes.RESPALDOS


u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype("u1")


def dds_color(rgb, alfa): return dds.crear(np.concatenate([u8(rgb), u8(alfa)[..., None]], -1), 3)


def dds_liso(rgb): return dds.crear(u8(rgb), 1)


def dds_relieve(nx, ny):
    """BC5 (rojo, verde), como la usa el juego para face_nrm."""
    return dds.crear(np.stack([u8(nx * .5 + .5), u8(ny * .5 + .5), np.zeros_like(u8(nx))], -1), 5)


def _poner(destino, original, dds, espacio):
    """Convierte a .ftex conservando los datos del original (tipo de uso e identificador)."""
    o = open(original, "rb").read(); c = bytearray(N.dds_a_ftex(dds, espacio)); c[17:64] = N.sin_comprimir(o)[17:64]; open(destino, "wb").write(N.como_estaba(bytes(c), o))


def relieve(capas, fondo, original):
    """Poros parejos + lo que se ve en las fotos. Orejas y cuero, los del jugador base."""
    T = 1024; li = Lienzo(T); g = lambda a, s: borroso(np.asarray(a, "f4"), s); act = _a(pes.relieve_a_imagen(original), T) * 2 - 1; nx, ny = act[..., 0], act[..., 1]; x, y, z, ax = li.x, li.y, li.z, li.ax
    rel, W = _a(capas["rel"], T), _a(capas["W"], T); L = np.where(W > .02, brillo(rel), 1); br = _a(capas["ceja_a"], T); nocej = 1 - np.clip(g(br, 3) * 1.6, 0, 1); signo = 1 if np.corrcoef(np.gradient(nx - g(nx, 3), axis=0)[::3, ::3].ravel(), np.gradient(ny - g(ny, 3), axis=1)[::3, ::3].ravel())[0, 1] > 0 else -1
    alt = (np.clip(L - g(L, 2.2), -.06, .06) * 2.6 * (1 + .8 * (1 - nocej)) + np.clip(g(L, 1.6) - g(L, 7), -.08, .08) * 3.4 * nocej + np.clip(g(L, 4) - g(L, 18), -.06, .06) * 3 * nocej) * np.clip(W, 0, 1); alt *= 1 - .9 * np.clip(g((ax < .0105) & (y > 1.704) & (y < 1.738) & (z > .12), 4), 0, 1)
    po = np.random.default_rng(7).standard_normal((T, T)).astype("f4"); po = g(po, 1.) - g(po, 2.4); po /= po.std(); po = np.where(po < -.6, po * 1.5, po * .6); boca = np.clip(g(li.labio, 3), 0, 1); hit = li.hit.astype("f4"); alfa = _a(fondo.alfa, T)
    zona = hit * (1 - np.clip(alfa * 2, 0, 1)) * (1 - li.oreja); nar = np.exp(-((ax / .022) ** 2 + ((y - 1.668) / .018) ** 2)) * (z > .13); mej = np.exp(-(((ax - .040) / .020) ** 2 + ((y - 1.665) / .020) ** 2)) * (z > .10); fre = np.exp(-(((y - 1.735) / .014) ** 2)) * (z > .10); alt += po * .035 * zona * (.55 + .9 * nar + .55 * mej + .45 * fre) * (1 - .8 * boca)
    gy, gx = np.gradient(alt); mx, my = -gx * 1.35, -gy * 1.35 * signo; mo = capas.get("motor")
    if mo is not None: mx, my = mx + _a(mo["nx"] * mo["W"], T), my + _a(mo["ny"] * mo["W"], T) * signo
    hx, hy = nx - g(nx, 5), ny - g(ny, 5); cons = np.clip(g(np.maximum(li.oreja, 1 - hit), 3), 0, 1); fx = hx * .45 * (1 - cons) * (1 - W) + nx * cons; fy = hy * .45 * (1 - cons) * (1 - W) + ny * cons; fx, fy = fx * (1 - boca) + hx * boca, fy * (1 - boca) + hy * boca
    X, Y = np.clip(mx * (1 - cons) + fx, -.75, .75), np.clip(my * (1 - cons) + fy, -.75, .75); return X, Y, np.stack([X, Y * signo, np.sqrt(np.clip(1 - X * X - Y * Y, .05, 1))], -1).astype("f4")


def _normales_soldadas(blob, base, P):
    """La piel viene en dos mallas que se tocan alrededor de un ojo: la luz se calcula con las dos juntas. Por separado queda una medialuna marcada debajo del ojo."""
    M = N.Modelo(bytes(blob)); n = pes.normales(np.asarray(P, float), base.F, base.sold); n = n if n[np.asarray(P)[:, 2].argmax(), 2] > 0 else -n; ok = np.linalg.norm(n, axis=1) > .5
    for i, o, c in base.tramos:
        f = pes.campo(blob, M, i); v = f[:, :3].astype(float); L = np.linalg.norm(v, axis=1, keepdims=True); k = ok[o:o + c]; f[k, :3] = (n[o:o + c] * np.where(L > .1, L, 1))[k]
    del f


def _normales_borde(blob, base):
    """En la union con el cuero y el cuello la piel toma el mismo angulo: si no, la luz marca una linea."""
    M = N.Modelo(bytes(blob)); H = base.paquete.pelo; nh = pes.campo(bytearray(H.raw), H, base.paquete.cuero)[:, :3].astype(float); nh /= np.linalg.norm(nh, axis=1, keepdims=True) + 1e-9; B, NB = base.hP[base.hborde], nh[base.hborde]
    for i in base.piel:
        f = pes.campo(blob, M, i); n = f[:, :3].astype(float); L = np.linalg.norm(n, axis=1, keepdims=True); n /= L + 1e-9; d = np.sqrt(((M.positions[i][:, None] - B[None]) ** 2).sum(2)); w = 1 / (d ** 2 + 1e-7) * np.clip((n @ NB.T - .35) / .25, 0, 1); s = w.sum(1, keepdims=True); t = (w @ NB) / np.maximum(s, 1e-9)
        ok = (s[:, 0] > 1) & (np.linalg.norm(t, axis=1) > .5); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; k = ((1 - esc(.0015, .016, d.min(1))) * ok)[:, None]; m = n * (1 - k) + t * k; m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9; f[:, :3] = m * L
    del f


def _escribible(c):
    """Las caras copiadas del juego pueden venir de solo lectura."""
    for raiz, ds, fs in os.walk(c):
        for x in [raiz] + [os.path.join(raiz, f) for f in fs]: os.chmod(x, os.stat(x).st_mode | 0o200)


def escribir(destino, id_, cabeza, rgb, alfa, nx, ny, capas, sin_barba=False, pelo=None):
    """Genera la carpeta completa de la cara en 'destino' para el jugador id_."""
    b = cabeza.base; p = b.paquete; T = Path(destino); id_ = str(id_); shutil.rmtree(T, ignore_errors=True); shutil.copytree(p.carpeta, T); _escribible(T)
    archivo = T / pes.WIN; orig = archivo.read_bytes(); a = N.abrir_fpk(orig); blob = bytearray(p.cara.editado(id_, cabeza.mallas())); _normales_soldadas(blob, b, cabeza.P); _normales_borde(blob, b); a.entries["face_high.fmdl"] = bytes(blob)
    pos = [q.copy() for q in p.pelo.positions]
    if sin_barba:
        for i, m in enumerate(p.pelo.meshes):      # chivita y bigote van en el modelo del pelo
            if m.materialInstance.name.startswith("fox_hair_transfer") and pos[i][:, 1].max() < 1.665 and np.median(pos[i][:, 2]) > .08: pos[i][:] = [0, 1.62, .06]
    a.entries["hair_high.fmdl"] = p.pelo.editado(id_, pos); h = cabeza.huesos().astype("<f4").tobytes(); assert len(h) == len(bytes(a.entries["face_diff.bin"])); a.entries["face_diff.bin"] = h
    w = a.write(False); archivo.write_bytes(N.como_estaba(w, orig)); color, rel = dds_color(rgb, alfa), dds_relieve(nx, ny); srm = None
    for raiz, _, fs in os.walk(T):
        for f in fs:
            r = os.path.join(raiz, f); n = f.lower()
            if n == "face_bsm_alp.ftex": _poner(r, r, color, "SRGB")
            elif n == "face_nrm.ftex": _poner(r, r, rel, "NORMAL")
            elif pelo is not None and n.startswith("hair") and "bsm" in n:      # pelo del color de la persona
                t = pes.ftex_a_imagen(r); q = t.shape
                if all(x >= 4 and x & (x - 1) == 0 for x in q[:2]): _poner(r, r, dds_color(np.clip(t[..., :3] * pelo, 0, 1), t[..., 3]), "SRGB")
            elif n == "face_srm.ftex": srm = srm or _brillo_cejas(r, capas, rgb); _poner(r, r, srm, "SPECULAR")
    return N.validar(T, id_)


def _brillo_cejas(srm, capas, rgb):
    """El mapa de brillo del base tiene las cejas en otro lado: donde esta la ceja nueva se pone mate."""
    im = pes.ftex_a_imagen(srm, "rgb"); T = im.shape[0]; li = Lienzo(T if T in (512, 1024, 2048) else 1024); im = _a(im, li.T); L = brillo(_a(rgb, li.T)); piel = np.median(L[li.hit & (li.ax > .02) & (li.ax < .05) & (li.y > 1.65) & (li.y < 1.68) & (li.z > .1)])
    zona = li.hit & (li.ax > .006) & (li.ax < .066) & (li.y > 1.7010) & (li.y < 1.728) & (li.z > .09); m = np.clip(borroso((np.clip((.86 * piel - L) / (.2 * piel), 0, 1) * zona).astype("f4"), 3) * 1.8, 0, 1)[..., None]; c = li.hit & (li.ax > .018) & (li.ax < .036) & (li.y > 1.709) & (li.y < 1.716) & (li.z > .1)
    return dds_liso(im * (1 - m) + np.median(im[c], 0) * m)


# ---------- instalar ----------
def instalar(carpeta, id_, mini=None):
    """Copia al juego la cara, la miniface o las dos (lo que venga en None no se toca). Lo que habia antes va a respaldos/ID/fecha."""
    if juego.abierto(): raise RuntimeError("El juego está abierto. Cerralo y volvé a instalar.")
    juego.activar_destino(); id_ = str(int(id_)); dest = juego.carpeta_cara(id_); dm = os.path.join(juego.carpeta_mini(), id_ + ".dds"); hubo = []
    while os.path.exists(r := os.path.join(RESPALDOS, id_, time.strftime("%Y-%m-%d_%H-%M-%S"))): time.sleep(.1)      # dos instalaciones en el mismo segundo
    os.makedirs(r)
    if carpeta is not None and os.path.isdir(dest): shutil.copytree(dest, os.path.join(r, "cara")); hubo.append("cara")
    if mini is not None and os.path.exists(dm): shutil.copy2(dm, os.path.join(r, "mini.dds")); hubo.append("mini")
    json.dump(dict(id=id_, habia=hubo, puso=["cara"] * (carpeta is not None) + ["mini"] * (mini is not None)), open(os.path.join(r, "info.json"), "w"))
    if carpeta is not None: _reemplazar(carpeta, dest)
    if mini is not None:
        os.makedirs(os.path.dirname(dm), exist_ok=True); open(dm + ".tmp", "wb").write(mini); os.replace(dm + ".tmp", dm)
    return dest


def _reemplazar(origen, dest):
    """Copia al lado y despues cambia los nombres: nunca queda una cara a medias."""
    os.makedirs(os.path.dirname(dest), exist_ok=True); nuevo, viejo = dest + ".nuevo", dest + ".viejo"; shutil.rmtree(nuevo, ignore_errors=True); shutil.rmtree(viejo, ignore_errors=True); shutil.copytree(origen, nuevo)
    if os.path.isdir(dest): os.rename(dest, viejo)
    os.rename(nuevo, dest); shutil.rmtree(viejo, ignore_errors=True)


def respaldos(id_):
    d = os.path.join(RESPALDOS, str(id_)); return sorted((x for x in os.listdir(d) if os.path.exists(os.path.join(d, x, "info.json"))), reverse=True) if os.path.isdir(d) else []


def restaurar(id_, marca):
    """Vuelve a lo que habia antes de esa instalacion."""
    if juego.abierto(): raise RuntimeError("El juego está abierto. Cerralo y volvé a probar.")
    id_ = str(int(id_)); r = os.path.join(RESPALDOS, id_, marca); i = json.load(open(os.path.join(r, "info.json"))); dest = juego.carpeta_cara(id_); dm = os.path.join(juego.carpeta_mini(), id_ + ".dds")
    if "cara" not in i["puso"]: pass
    elif "cara" in i["habia"]: _reemplazar(os.path.join(r, "cara"), dest)
    elif os.path.isdir(dest): shutil.move(dest, os.path.join(r, "cara_sacada_" + time.strftime("%H%M%S")))
    if "mini" in i["puso"]:
        if "mini" in i["habia"]: shutil.copy2(os.path.join(r, "mini.dds"), dm)
        elif os.path.exists(dm): shutil.move(dm, os.path.join(r, "mini_sacada_" + time.strftime("%H%M%S") + ".dds"))
