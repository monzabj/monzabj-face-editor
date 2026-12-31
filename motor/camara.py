"""Camara de cada foto. v = R(p-O)+T, x = w/2 + f*vx/z, y = h/2 - f*vy/z, z = -vz. Unidades: metros del juego."""
import numpy as np

O = np.array([0, 1.675, .10])


def giro(r):
    a = np.linalg.norm(r) + 1e-12; k = np.asarray(r) / a; M = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * M + (1 - np.cos(a)) * M @ M


def giro_y(g):
    a = np.radians(g); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


class Camara:
    def __init__(s, R, T, f, wh):
        s.R, s.T, s.f, s.wh = np.asarray(R, float), np.asarray(T, float), float(f), (int(wh[0]), int(wh[1]))

    def proyectar(s, p):
        v = (p - O) @ s.R.T + s.T; z = -v[..., 2]
        return np.stack([s.wh[0] / 2 + s.f * v[..., 0] / z, s.wh[1] / 2 - s.f * v[..., 1] / z], -1), z

    def movida(s, d, lf=0.):
        """Cambio chico: d = giro (3) y traslado (3)."""
        return Camara(giro(d[:3]) @ s.R, s.T + d[3:6], s.f * np.exp(lf), s.wh)

    def ojo(s): return O - s.R.T @ s.T

    def angulos(s):
        """giro (derecha/izquierda), cabeceo e inclinacion, en grados."""
        R = s.R; return tuple(np.degrees([np.arctan2(R[0, 2], R[2, 2]), np.arcsin(np.clip(-R[1, 2], -1, 1)), np.arctan2(R[1, 0], R[1, 1])]))

    def recorte(s, cx, cy, escala, w, h):
        """La misma camara mirando un pedazo de la foto centrado en (cx,cy), a otra escala."""
        c = CamaraRecorte(s.R, s.T, s.f, s.wh); c.r = (cx, cy, escala, w, h); return c

    def transformada(s, A, esc, b):
        """Camara equivalente despues de mover los puntos con p' = esc*A(p) + b (A giro)."""
        R = s.R @ A.T; return Camara(R, esc * s.T + R @ (O - b) - esc * s.R @ O, s.f, s.wh)

    def a_dic(s): return dict(R=s.R.tolist(), T=s.T.tolist(), f=s.f, wh=list(s.wh))

    @staticmethod
    def de_dic(d): return Camara(d["R"], d["T"], d["f"], d["wh"])


class CamaraRecorte(Camara):
    r = None

    def proyectar(s, p):
        xy, z = Camara.proyectar(s, p); cx, cy, e, w, h = s.r
        return (xy - [cx, cy]) * e + [w / 2, h / 2], z


def vista(yaw, cabeceo=0, w=620, h=760, f=2500, dist=1.15, centro=(0, 1.69, .08)):
    """Camara libre para mirar el modelo."""
    b = np.radians(cabeceo); R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ giro_y(yaw)
    return Camara(R, R @ (O - np.array(centro)) + [0, 0, -dist], f, (w, h))


def _derivada(X, xy, peso, cam, corte):
    """Cuanto se mueve cada punto en la imagen al girar (3) y trasladar (3) la camara."""
    g = (X - O) @ cam.R.T; v = g + cam.T; z = -v[:, 2]; a, b = v[:, 0] / z, v[:, 1] / z; w = peso * cam.f / z
    if corte: n = np.hypot((cam.wh[0] / 2 + cam.f * a - xy[:, 0]) * peso, (cam.wh[1] / 2 - cam.f * b - xy[:, 1]) * peso); w = w * np.sqrt(np.where(n > corte, corte / np.maximum(n, 1e-9), 1))
    o = np.zeros(len(X)); dx = np.stack([o, g[:, 2], -g[:, 1], o + 1, o, o], 1); dy = np.stack([-g[:, 2], o, g[:, 0], o, o + 1, o], 1); dz = np.stack([g[:, 1], -g[:, 0], o, o, o, o + 1], 1)
    return np.stack([(dx + a[:, None] * dz) * w[:, None], -(dy + b[:, None] * dz) * w[:, None]], 1).reshape(-1, 6)


def ubicar(X, xy, peso, cam, vueltas=25, corte=None):
    """Ajusta giro y traslado de la camara para que los puntos X caigan en xy."""
    lam = 1e-2

    def res(c):
        r = (c.proyectar(X)[0] - xy) * peso[:, None]
        if corte: n = np.linalg.norm(r, axis=1); r = r * np.sqrt(np.where(n > corte, corte / np.maximum(n, 1e-9), 1))[:, None]
        return r.ravel()
    r = res(cam)
    for _ in range(vueltas):
        J = _derivada(X, xy, peso, cam, corte); H = J.T @ J
        try: d = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), J.T @ r)
        except np.linalg.LinAlgError: break
        c = cam.movida(d); rn = res(c)
        if np.isfinite(rn).all() and rn @ rn < r @ r:
            fin = (r @ r - rn @ rn) < 1e-7 * (r @ r); cam, r, lam = c, rn, lam / 3
            if fin: break
        else:
            lam *= 5
            if lam > 1e8: break
    return cam, float(np.sqrt((r @ r) / max(1, (peso > 0).sum())))
