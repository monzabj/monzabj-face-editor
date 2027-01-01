"""Pruebas que no necesitan el juego:  python pruebas/probar.py"""
import os, struct, sys, tempfile
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.environ["MFE_DATOS"] = tempfile.mkdtemp(prefix="mfe-"); sys.path.insert(0, RAIZ)
import numpy as np
import actualizar
from motor import ajustes, camara, compartir, dds, detalle, forma, imagen, juego, luz, mini, paquete, pes, piel, proyecto, rapido, registro, textura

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
# instalar y volver atras: cara y miniface por separado
c1, c2 = (os.path.join(os.environ["MFE_DATOS"], n) for n in ("c1", "c2")); [(os.makedirs(c), open(os.path.join(c, "x"), "w").write(c)) for c in (c1, c2)]; hoy = lambda: (open(f).read() if os.path.exists(f := os.path.join(juego.carpeta_cara("77"), "x")) else None, open(f, "rb").read() if os.path.exists(f := os.path.join(juego.carpeta_mini(), "77.dds")) else None)
pasos = [hoy()]; ver("sin miniface en ningun lado", juego.mini_actual("77") == (None, ""))
for c, m in ((None, b"m1"), (c1, None), (None, b"m2"), (c2, b"m3")): paquete.instalar(c, "77", m); pasos.append(hoy())
ver("instalar solo la miniface no toca la cara, y al reves", pasos == [(None, None), (None, b"m1"), (c1, b"m1"), (c1, b"m2"), (c2, b"m3")], pasos); ver("la miniface que se ve hoy", juego.mini_actual("77") == (b"m3", "instalada")); vuelta = []
for x in paquete.respaldos("77"): paquete.restaurar("77", x); vuelta.append(hoy())
ver("volver atras de a un paso", vuelta == pasos[-2::-1], vuelta)
# caras compartidas
import zipfile
z = os.path.join(os.environ["MFE_DATOS"], "cara.zip")
with zipfile.ZipFile(z, "w") as q: [q.writestr(n, b"x") for n in ("Mi cara/55/#Win/face.fpk", "Mi cara/55/#Win/face.fpkd", "Mi cara/55/sourceimages/#windx11/face_bsm_alp.ftex", "Mi cara/55/../../../../afuera.ftex", "../../afuera.txt", "Mi cara/leeme.txt")]
d = compartir.mirar(z); ver("abrir una cara ajena", d["id"] == "55" and not d["mini"]); ver("de un .zip ajeno sale solo la cara", sorted(compartir._abrir(zipfile.ZipFile(z))[1].values()) == ["#Win/face.fpk", "#Win/face.fpkd", "sourceimages/#windx11/face_bsm_alp.ftex"])
with zipfile.ZipFile(z, "w") as q: q.writestr("a.txt", b"x")
try: compartir.mirar(z); ver("un .zip sin caras avisa", False)
except ValueError: ver("un .zip sin caras avisa", True)
# proyectos
p = proyecto.Proyecto.crear("Prueba"); ver("persona nueva con su version", p.d["version"] in p.d["versiones"] and proyecto.Proyecto(p.carpeta).d["versiones"].keys() == p.d["versiones"].keys())
# miniface: una imagen ya recortada se respeta, sin halo en el borde; y cada origen se acuerda de su ajuste
from PIL import Image
Y, X = np.mgrid[:600, :600]; q = np.zeros((600, 600, 4), "u1"); q[((X - 300) / 150) ** 2 + ((Y - 340) / 300) ** 2 < 1] = [200, 120, 80, 255]; t = os.path.join(os.environ["MFE_DATOS"], "recortada.png"); Image.fromarray(q).save(t); k = mini.abrir(t); a = k.ver(); d = dds.abrir(mini.a_dds(a)); b = (d[..., 3] > .05) & (d[..., 3] < .95)
ver("miniface de una imagen recortada", a.shape == (160, 160, 4) and d[0, 0, 3] == 0 and d[100, 80, 3] == 1 and abs(d[b][:, :3] - np.array([200, 120, 80]) / 255).max() < .06, f"borde {abs(d[b][:, :3] - np.array([200, 120, 80]) / 255).max():.3f}"); ver("agrandar y correr la miniface", k.ver(dict(zoom=1.5))[..., 3].mean() > 1.3 * a[..., 3].mean() and k.ver(dict(x=.2))[:, 130, 3].mean() > a[:, 130, 3].mean() + .3)
p.d.update(mini="foto", mini_foto="a.jpg"); p.ajustar_mini(zoom=1.2, x=.1); p.imagen_mini(t); p.ajustar_mini(luz=30); i = p.miniface(); p.d["mini"] = "foto"; ver("cada miniface con su ajuste", i["mini_ajuste"] == dict(luz=30) and i["mini_foto"] == "miniface.png" and p.miniface()["mini_ajuste"] == dict(zoom=1.2, x=.1)); p.d["mini"] = "no"; p.guardar(); i = proyecto.Proyecto(p.carpeta).d; ver("los proyectos viejos sin miniface siguen sin tocarla", i["instalar"] == "cara" and i["mini"] == "foto")
# textura del pelo: lo mismo con otra luz queda cerca; rayas y manchas, lejos
Y, X = np.mgrid[:120, :120]; m = np.ones((120, 120), bool); rayas = (.4 + .2 * np.sin(X * 1.1 + np.sin(Y / 30))).astype("f4"); man = imagen.borroso(r.random((120, 120)).astype("f4"), 2.5); man = .4 + (man - man.mean()) * 2; f = textura.rasgo
ver("textura del pelo", textura.distancia(f(rayas, m), f(rayas * .6 + .02 * X.astype("f4") / 120, m)) < .5 * textura.distancia(f(rayas, m), f(man.astype("f4"), m)))
# sacarle la luz a una foto: una piel pareja con un lunar, iluminada de costado, tiene que volver pareja y con su lunar
li = piel.Lienzo(512); nn = luz._un(li.mapa(forma.UV, forma.F, pes.normales(forma.MU, forma.F, forma.SOLD).astype("f4"))[0].astype(float)); Y = luz._armonicos(nn); pz = np.array([.45, .28, .20]); X = np.zeros((9, 3)); X[0], X[1], X[2], X[3] = .55 * pz, .30 * pz, .12 * pz, .35 * pz
lunar = np.exp(-(((li.x - .040) / .0016) ** 2 + ((li.y - 1.670) / .0016) ** 2)) * (li.z > .05); C = (np.clip(Y @ X, .02, 1) * (1 - .6 * lunar[..., None])) ** (1 / 2.2); cara = li.hit & (li.y > 1.60) & (li.y < 1.74) & (li.ax < .06) & (li.z > .05); al = luz._sacar_luz(li, Y, C.astype("f4"), li.hit, np.ones_like(li.x), cara, li.ojo | li.ceja | li.labio | li.agujero)[0]; z = cara & (lunar < .01) & ~li.ojo & ~li.ceja & ~li.labio & ~li.agujero; L0, L = imagen.brillo(C.astype("f4")), imagen.brillo(al)
ver("sacar la luz deja la piel pareja", L[z].std() / L[z].mean() < .25 * L0[z].std() / L0[z].mean(), f"{L0[z].std() / L0[z].mean():.3f} -> {L[z].std() / L[z].mean():.3f}"); ver("sacar la luz no borra lunares", L[lunar > .9].mean() < .85 * np.median(L[z]))
# unir con el motor de detalle: el punto mas cercano de una esfera esta en la misma direccion
t = np.linspace(.02, np.pi - .02, 40); u = np.linspace(0, 2 * np.pi, 80, endpoint=False); V = np.stack([np.outer(np.sin(t), np.cos(u)), np.outer(np.cos(t), np.ones(80)), np.outer(np.sin(t), np.sin(u))], -1).reshape(-1, 3) * .1; T = np.array([q for i in range(39) for j in range(80) for a, b, c, d in [(i * 80 + j, i * 80 + (j + 1) % 80, (i + 1) * 80 + j, (i + 1) * 80 + (j + 1) % 80)] for q in ((a, b, c), (b, d, c))]); Q = r.normal(size=(200, 3)); Q = Q[abs(Q[:, 1]) < .95 * np.linalg.norm(Q, axis=1)]; Q = Q / np.linalg.norm(Q, axis=1, keepdims=True) * .105; o, _, d = registro._cercano(Q, V, T)
ver("punto mas cercano de una superficie", abs(d - .005).max() < .0006 and abs(o - Q / 1.05).max() < .002, f"{d.min() * 1e3:.2f} a {d.max() * 1e3:.2f} mm")
l = detalle._lista(); q = open(os.path.join(RAIZ, "detalle", "requisitos.txt")).read(); ver("lista del motor de detalle", len(l) > 20 and all(len(x) == 4 and len(x[0]) == 64 and x[3].startswith("https://") and ".." not in x[2] and not x[2].startswith("/") for x in l) and all("--hash=sha256:" in b for b in q.split("\n\n")[0].replace("\\\n", " ").splitlines() if b.strip() and not b.startswith("#"))); ver("sin bajarlo, el motor de detalle no esta", not detalle.instalado())
# un comentario puesto en el medio de una linea se come lo que sigue
import glob, re, tokenize
mal = [f"{os.path.basename(f)}:{t.start[0]}" for f in glob.glob(os.path.join(RAIZ, "*.py")) + glob.glob(os.path.join(RAIZ, "motor", "*.py")) + glob.glob(os.path.join(RAIZ, "detalle", "*.py")) for t in tokenize.generate_tokens(open(f, encoding="utf8").readline) if t.type == tokenize.COMMENT and re.search(r"; *(return\b|[A-Za-z_][\w.]*(\[[^\]]*\])? *([-+*/]?=|\()[^=])", t.string)]
ver("nada de codigo adentro de comentarios", not mal, " ".join(mal))
# versiones
ver("comparar versiones", actualizar._numeros("1.10.0") > actualizar._numeros("1.9.3") and not actualizar._numeros("1.0") > actualizar._numeros("1.0"))
print("todo bien" if not fallas else f"{fallas} fallas"); sys.exit(bool(fallas))
