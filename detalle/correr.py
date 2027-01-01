"""Corre el motor de detalle (HRN) con las fotos ya preparadas. Lo llama motor/detalle.py con su propio Python:
    python correr.py CARPETA_DEL_CODIGO CARPETA_DE_TRABAJO
Lee f0.npz, f1.npz... (im, p5, p68, masc) y deja cara.npz."""
import glob, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); CODIGO, TRABAJO = map(os.path.abspath, sys.argv[1:3]); sys.path[:0] = [os.path.join(AQUI, "shim"), CODIGO]; sys.argv = sys.argv[:1]
import compat  # noqa: F401  (nombres viejos de numpy)
import contextlib, io
import numpy as np
import torch
from scipy.io import loadmat
os.chdir(CODIGO); torch.set_num_threads(max(2, (os.cpu_count() or 4) - 3)); _cargar = torch.load


def _solo_numeros(*a, **k): k["weights_only"] = True; return _cargar(*a, **k)      # nada de codigo adentro de los archivos


torch.load = _solo_numeros
from ali import alinear, lm5, pasar
from models import create_model
from options.base_options import BaseOptions
from options.test_options import TestOptions
BaseOptions.print_options = lambda s, o: None


def main():
    t = time.time(); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32); mudo = lambda: contextlib.redirect_stdout(io.StringIO()); archivos = sorted(glob.glob(os.path.join(TRABAJO, "f*.npz")), key=lambda f: int(os.path.basename(f)[1:-4])); n = len(archivos)
    with mudo(): op = TestOptions().parse(["--checkpoints_dir", "assets/pretrained_models", "--name", "hrn_v1.1", "--epoch", "10"]); m = create_model(op); m.setup(op); m.eval()
    for x in ("mid_net", "high_net", "net_recon"): getattr(m, x).eval()
    L = lm5(loadmat("assets/3dmm_assets/BFM/similarity_Lm3D_all.mat")); m.init_mvhrn_input(); M = []; print("avance", .12, flush=True)
    with torch.no_grad():
        for i, a in enumerate(archivos):
            z = np.load(a); im = z["im"]; c, A = alinear(im, z["p5"], L); h, B = alinear(im, z["p5"], L, 512, 102 * 512 / 224); k, _ = alinear(z["masc"], z["p5"], L); lm = pasar(A, z["p68"]); lm[:, 1] = 223 - lm[:, 1]; lh = pasar(B, z["p68"]); lh[:, 1] = 511 - lh[:, 1]
            m.set_input_base(dict(imgs=T(c / 255.).permute(2, 0, 1)[None], imgs_hd=T(h / 255.).permute(2, 0, 1)[None], lms=T(lm)[None], lms_hd=T(lh)[None], img_name=str(i), face_mask=T(k / 255.)[None, None])); o = m.predict_results_base(); o["input_img_for_tex"] = torch.nn.functional.interpolate(o["input_img_hd"], (224, 224), mode="area")
            q = {k: o[k] for k in ("input_img", "input_img_for_tex", "input_img_hd", "face_mask", "gt_lm", "coeffs", "position_map", "texture_map", "tex_valid_mask", "de_retouched_albedo_map")}; m.set_input_hrn(q); m.get_edge_points_horizontal(); m.forward_hrn(visualize=False); q["deformation_map"] = m.deformation_map; q["displacement_map"] = m.displacement_map; m.add_input_mvhrn(q); M.append(A); print("avance", round(.12 + .2 * (i + 1) / n, 3), flush=True)
    # el ajuste con todas las fotos juntas: se guarda la expresion de cada una al pasar, y de paso se cuenta el avance
    f = m.facemodel_front; medio = f.compute_for_render_hierarchical_mid; coef = []; van = [0]; salida = sys.stdout

    def mirar(c, *a, **k):
        if isinstance(c, dict):
            coef.append(c); van[0] += 1
            if len(coef) > n: coef.pop(0)
            if van[0] % (2 * n) == 0: print("avance", round(min(.32 + .66 * van[0] / (51 * n), .98), 3), file=salida, flush=True)
        return medio(c, *a, **k)
    f.compute_for_render_hierarchical_mid = mirar; m.get_edge_points_horizontal_list()
    with mudo(): m.forward_mvhrn(visualize=False)
    with torch.no_grad():
        i = m.pred_coeffs_dict["id"].detach(); d = m.canonical_deformation_map.detach().permute(0, 2, 3, 1); caras = [f.add_nonlinear_offset(f.compute_shape(i, c["exp"].detach()), d, m.bfm_UVs)[0].cpu().numpy()[0] for c in coef]
    s = os.path.join(TRABAJO, "cara.npz"); np.savez(s + ".tmp.npz", caras=np.stack(caras), tri=f.face_buf.cpu().numpy(), proy=np.stack([x.detach().cpu().numpy()[0] for x in m.verts_proj_list]), M=np.stack(M)); os.replace(s + ".tmp.npz", s); print("listo", round(time.time() - t), flush=True)


main()
