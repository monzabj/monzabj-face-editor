# Cosas de otros autores

El código de este repositorio es MIT (ver `LICENSE`). Además usa:

| Qué | De quién | Cómo llega |
| --- | --- | --- |
| `datos/face_detector.tflite`, `datos/face_landmarks_detector.tflite`, `datos/recorte.tflite` | Google, MediaPipe (Face Landmarker y Selfie Multiclass Segmentation), licencia [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Vienen en el repositorio, sin cambios. Los corre un lector propio (`motor/detector.py`) |
| `FmdlFile.py` | [the4chancup/pes-fmdl-blender](https://github.com/the4chancup/pes-fmdl-blender) | No está acá: el instalador lo baja de su repositorio |
| `pes_file_tools` | [the4chancup/pes-file-tools](https://github.com/the4chancup/pes-file-tools) | Igual que el anterior |
| Python, NumPy, Pillow, pillow-heif, imageio-ffmpeg | Sus autores, cada uno con su licencia | Los baja el instalador de sus páginas oficiales |
| HRN, el motor de detalle (opcional) | Biwen Lei, Jianqiang Ren, Mengyang Feng, Miaomiao Cui y Xuansong Xie, de Alibaba: [código](https://github.com/youngLBW/HRN) Apache 2.0, [modelo](https://modelscope.cn/models/damo/cv_resnet50_face-reconstruction) | No está acá: si se pide, la app lo baja de sus páginas y lo cambia para que ande sin placa de video |
| Basel Face Model, adentro de lo anterior | Universidad de Basilea | Igual. **Solo para uso personal y de investigación, no comercial** |
| PyTorch y otras librerías que usa HRN | Sus autores, cada uno con su licencia | Igual, a una carpeta aparte |
| uv | Astral, MIT o Apache 2.0 | Lo baja el instalador para armar el Python |

`motor/bin/*.so` es `motor/rapido.c` compilado con `herramientas/compilar.sh`; `libgomp.so.1` es de GCC (GPL 3 con la excepción de biblioteca de GCC), sin cambios.

## Sobre el juego

PES 2021 es de Konami; Football Life es un mod de sus autores. Este repositorio **no trae modelos, texturas ni archivos del juego**. Lo que hace falta (la boca, la lista de jugadores y una piel promedio) se saca del juego de cada uno la primera vez que se abre la app.

En `datos/` hay medidas estadísticas hechas a partir de caras del juego: la forma promedio y cuánto varía (`base.npz`, `cuero.npz`), dónde cae cada punto de la cara (`puntos_uv.npz`), y para buscar cortes, cuánto pelo se ve de cada lado en cuadritos de 34×34 (`cortes.npz`, `vistas_cortes.npz`). Con eso no se puede reconstruir la cara de ningún jugador.
