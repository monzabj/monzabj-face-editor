"""Pruebas que no necesitan el juego:  python pruebas/probar.py"""
import os, struct, sys, tempfile
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.environ["MFE_DATOS"] = tempfile.mkdtemp(prefix="mfe-"); sys.path.insert(0, RAIZ)
import numpy as np
import actualizar
from motor import ajustes, camara, dds, forma, imagen, juego, rapido

r = np.random.default_rng(0); fallas = 0


def ver(nombre, ok, detalle=""):
    global fallas; fallas += not ok; print(("bien   " if ok else "FALLA  ") + nombre, detalle)


# texturas
a = imagen.borroso(r.random((128, 256, 4)).astype("f4"), 4); a = (a - a.min()) / np.ptp(a)
for tipo, c, piso in ((1, 3, 30), (3, 4, 30), (5, 2, 38)):
    d = dds.crear(a, tipo); b = dds.abrir(d); e = -20 * np.log10(np.sqrt(((a - b)[..., :c] ** 2).mean())); ver(f"textura BC{tipo}", e > piso and dds.cabecera(d)[2] == 9, f"{e:.1f} dB"); ver(f"textura BC{tipo} reducida", dds.abrir(d, 64).shape == (32, 64, 4))
# imagenes
t = os.path.join(os.environ["MFE_DATOS"], "a.jpg"); imagen.guardar(a[..., :3], t); ver("guardar y abrir jpg", abs(imagen.leer(t) - a[..., :3]).mean() < .02); ver("abrir achicada", max(imagen.leer(t, 100).shape) == 100)
# camara: encontrar la posicion a partir de puntos
X = r.normal(0, .07, (300, 3)) + [0, 1.7, .04]; c = camara.vista(30, 5, 540, 960, 1000, .9, (0, 1.7, .03)); xy = c.proyectar(X)[0] + r.normal(0, .5, (300, 2)); q, _ = camara.ubicar(X, xy, np.ones(300), c.movida(np.r_[.05, -.04, .03, .01, .01, .02]), 25, 1.5); g = np.degrees(np.arccos(np.clip((np.trace(q.R @ c.R.T) - 1) / 2, -1, 1))); ver("ubicar camara", g < .3, f"{g:.2f} grados")
ver("forma", forma.malla(np.zeros(100)).shape == forma.MU.shape)
# Sider de mentira
j = os.path.join(os.environ["MFE_DATOS"], "Juego"); s = os.path.join(j, "SiderAddons"); os.makedirs(os.path.join(s, "livecpk", "Pack", "Asset", "Model", "character", "face", "real", "77", "#Win")); open(os.path.join(j, "PES2021.exe"), "w").close(); open(os.path.join(s, "livecpk", "Pack", "Asset", "Model", "character", "face", "real", "77", "#Win", "face.fpk"), "w").close()
[os.makedirs(os.path.join(s, "livecpk", "Pack", "Asset", "Model", "character", "face", "real", str(i))) for i in range(100, 170)]
ini = b'[sider]\r\ndebug = 0\r\n; cpk.root = ".\\livecpk\\Vieja"\r\n   cpk.root = ".\\livecpk\\pack"\r\nlua.enabled = 1\r\n'
with open(os.path.join(s, "sider.ini"), "wb") as f: f.write(ini)
ver("falta el juego", juego.listo() == "juego"); ver("elegir juego", juego.elegir(j) == "preparar" and juego.sider() == s); ver("raices sin importar mayusculas", [os.path.basename(x) for _, x in juego.raices()] == ["Pack"]); ver("cara de un jugador", juego.carpeta_cara("77", destino=False) is not None and juego.carpeta_cara("78", destino=False) is None); ver("destino sin activar", juego.destino()[1] is False)
juego.activar_destino(); b = open(os.path.join(s, "sider.ini"), "rb").read(); ver("activar en sider.ini", b == ini.replace(b'   cpk.root = ".\\livecpk\\pack"', b'cpk.root = ".\\livecpk\\Monzabj Faces"\r\n   cpk.root = ".\\livecpk\\pack"') and juego.destino()[1], ""); n = os.listdir(os.path.join(ajustes.RESPALDOS, "sider")); ver("respaldo de sider.ini", len(n) == 1 and open(os.path.join(ajustes.RESPALDOS, "sider", n[0]), "rb").read() == ini); juego.activar_destino(); ver("activar dos veces no duplica", open(os.path.join(s, "sider.ini"), "rb").read() == b)
# versiones
ver("comparar versiones", actualizar._numeros("1.10.0") > actualizar._numeros("1.9.3") and not actualizar._numeros("1.0") > actualizar._numeros("1.0"))
print("todo bien" if not fallas else f"{fallas} fallas"); sys.exit(bool(fallas))
