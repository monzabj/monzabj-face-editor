/* Partes pesadas: dibujar triangulos, tomar muestras de una imagen, desenfocar y las capas de la red.
   Se compila solo la primera vez (ver rapido.py). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define MIN(a,b) ((a)<(b)?(a):(b))
#define MAX(a,b) ((a)>(b)?(a):(b))

/* z-buffer. I: triangulo por pixel (-1 = nada), B: baricentricas, Z: profundidad (chico = cerca) */
void triangulos(const double *xy, const double *z, const int *F, int nf, int h, int w, int *I, float *B, float *Z) {
    #pragma omp parallel
    {
        int nh = omp_get_num_threads(), id = omp_get_thread_num();
        int y_ini = (long)h * id / nh, y_fin = (long)h * (id + 1) / nh;
        for (long i = (long)y_ini * w; i < (long)y_fin * w; i++) { I[i] = -1; Z[i] = 1e9f; }
        for (int t = 0; t < nf; t++) {
            const int *f = F + 3 * t;
            double ax = xy[2*f[0]], ay = xy[2*f[0]+1], bx = xy[2*f[1]], by = xy[2*f[1]+1], cx = xy[2*f[2]], cy = xy[2*f[2]+1];
            double D = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
            if (!(fabs(D) > 1e-9)) continue;
            double loy = floor(MIN(ay, MIN(by, cy))), hiy = ceil(MAX(ay, MAX(by, cy)));
            double lox = floor(MIN(ax, MIN(bx, cx))), hix = ceil(MAX(ax, MAX(bx, cx)));
            if (hiy < y_ini || loy >= y_fin || hix < 0 || lox >= w) continue;
            int y0 = MAX(loy, y_ini), y1 = MIN(hiy, y_fin - 1), x0 = MAX(lox, 0), x1 = MIN(hix, w - 1);
            double za = z[f[0]], zb = z[f[1]], zc = z[f[2]];
            for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
                double l0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / D, l1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / D, l2 = 1 - l0 - l1;
                if (l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4) continue;
                float zz = l0 * za + l1 * zb + l2 * zc; long p = (long)y * w + x;
                if (zz < Z[p]) { Z[p] = zz; I[p] = t; B[3*p] = l0; B[3*p+1] = l1; B[3*p+2] = l2; }
            }
        }
    }
}

static inline void bil(const float *im, int h, int w, int c, float x, float y, float *o) {
    x = MIN(MAX(x, 0.f), w - 1.001f); y = MIN(MAX(y, 0.f), h - 1.001f);
    int a = (int)x, b = (int)y; float fx = x - a, fy = y - b;
    const float *p = im + ((long)b * w + a) * c, *q = p + (long)w * c;
    for (int k = 0; k < c; k++) o[k] = (p[k] * (1 - fx) + p[k + c] * fx) * (1 - fy) + (q[k] * (1 - fx) + q[k + c] * fx) * fy;
}
void muestras(const float *im, int h, int w, int c, const float *x, const float *y, long n, float *out) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) bil(im, h, w, c, x[i], y[i], out + i * c);
}

/* pelo: triangulos con transparencia, ya ordenados de atras para adelante, encima de una imagen */
void pelo(const double *xy, const double *z, const float *uv, const int *F, int nf, const float *tex, int th, int tw, int h, int w, float *im, const float *Z) {
    #pragma omp parallel
    {
        int nh = omp_get_num_threads(), id = omp_get_thread_num();
        int y_ini = (long)h * id / nh, y_fin = (long)h * (id + 1) / nh;
        for (int t = 0; t < nf; t++) {
            const int *f = F + 3 * t;
            double ax = xy[2*f[0]], ay = xy[2*f[0]+1], bx = xy[2*f[1]], by = xy[2*f[1]+1], cx = xy[2*f[2]], cy = xy[2*f[2]+1];
            double D = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
            if (!(fabs(D) > 1e-6)) continue;
            int y0 = MAX(floor(MIN(ay, MIN(by, cy))), y_ini), y1 = MIN(ceil(MAX(ay, MAX(by, cy))), y_fin - 1);
            int x0 = MAX(floor(MIN(ax, MIN(bx, cx))), 0), x1 = MIN(ceil(MAX(ax, MAX(bx, cx))), w - 1);
            for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
                float l0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / D, l1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / D, l2 = 1 - l0 - l1;
                if (l0 < 0 || l1 < 0 || l2 < 0) continue;
                long p = (long)y * w + x;
                if (l0 * z[f[0]] + l1 * z[f[1]] + l2 * z[f[2]] >= Z[p]) continue;
                float u = l0 * uv[2*f[0]] + l1 * uv[2*f[1]] + l2 * uv[2*f[2]], v = l0 * uv[2*f[0]+1] + l1 * uv[2*f[1]+1] + l2 * uv[2*f[2]+1], q[4];
                u -= floorf(u); v -= floorf(v);
                bil(tex, th, tw, 4, u * tw - .5f, v * th - .5f, q);
                for (int k = 0; k < 3; k++) im[3*p+k] = im[3*p+k] * (1 - q[3]) + q[k] * q[3];
            }
        }
    }
}

/* desenfoque de caja repetido, bordes estirados */
static void caja1(const float *a, float *b, int n, int paso, int r) {
    double s = 0; float inv = 1.f / (2 * r + 1);
    #define EN(i) a[(long)MIN(MAX(i, 0), n - 1) * paso]
    for (int i = -r; i <= r; i++) s += EN(i);
    for (int i = 0; i < n; i++) { b[i] = s * inv; s += EN(i + r + 1) - EN(i - r); }
}
void caja(float *a, int h, int w, int c, int r, int veces) {
    #pragma omp parallel
    {
        float *t = malloc(sizeof(float) * MAX(h, w));
        for (int v = 0; v < veces; v++) {
            #pragma omp for schedule(static)
            for (int y = 0; y < h; y++) for (int k = 0; k < c; k++) { float *p = a + (long)y * w * c + k; caja1(p, t, w, c, r); for (int x = 0; x < w; x++) p[(long)x * c] = t[x]; }
        }
        for (int v = 0; v < veces; v++) {
            #pragma omp for schedule(static)
            for (int x = 0; x < w * c; x++) { caja1(a + x, t, h, w * c, r); for (int y = 0; y < h; y++) a[(long)y * w * c + x] = t[y]; }
        }
        free(t);
    }
}

/* capas de la red. La entrada ya viene con el borde agregado */
void convolucion(const float *in, int ih, int iw, int ci, const float *k, const float *bias, int kh, int kw, int co, int sy, int sx, int oh, int ow, float *out) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < oh; y++) for (int x = 0; x < ow; x++) {
        float *o = out + ((long)y * ow + x) * co;
        for (int c = 0; c < co; c++) {
            float s = bias[c];
            for (int j = 0; j < kh; j++) {
                const float *p = in + ((long)(y * sy + j) * iw + x * sx) * ci, *q = k + ((long)c * kh + j) * kw * ci;
                float t = 0;
                #pragma omp simd reduction(+:t)
                for (int i = 0; i < kw * ci; i++) t += p[i] * q[i];
                s += t;
            }
            o[c] = s;
        }
    }
}
void convolucion_canal(const float *in, int ih, int iw, int c, const float *k, const float *bias, int kh, int kw, int sy, int sx, int oh, int ow, float *out) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < oh; y++) for (int x = 0; x < ow; x++) {
        float *o = out + ((long)y * ow + x) * c;
        for (int i = 0; i < c; i++) o[i] = bias[i];
        for (int j = 0; j < kh; j++) for (int m = 0; m < kw; m++) {
            const float *p = in + ((long)(y * sy + j) * iw + x * sx + m) * c, *q = k + ((long)j * kw + m) * c;
            #pragma omp simd
            for (int i = 0; i < c; i++) o[i] += p[i] * q[i];
        }
    }
}

/* Parecido (0 a 1) de cada pedacito con la imagen, corriendolo por una grilla de pasos x pasos.
   A: n pedacitos de m muestras ya centrados y normalizados; qx,qy: donde cae cada muestra; peso: suma 1 */
void parecido(const float *A, const float *peso, int n, int m, const float *qx, const float *qy, const float *im, int h, int w, const float *d, int pasos, float *S) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < n; k++) {
        float v[512];
        for (int i = 0; i < pasos; i++) for (int j = 0; j < pasos; j++) {
            double s = 0, ss = 0, ab = 0;
            for (int t = 0; t < m; t++) { bil(im, h, w, 1, qx[(long)k * m + t] + d[j], qy[(long)k * m + t] + d[i], v + t); s += v[t] * peso[t]; }
            for (int t = 0; t < m; t++) { float b = v[t] - s; ss += b * b * peso[t]; ab += b * A[(long)k * m + t] * peso[t]; }
            S[((long)k * pasos + i) * pasos + j] = ab / (sqrt(ss) + 1e-5);
        }
    }
}

/* ---------- texturas comprimidas del juego (BC1, BC3 y BC5) ---------- */
#include <stdint.h>
#include <string.h>
static inline int c565(const float *c) { int r = c[0] * 31 / 255 + .5f, g = c[1] * 63 / 255 + .5f, b = c[2] * 31 / 255 + .5f; r = r < 0 ? 0 : r > 31 ? 31 : r; g = g < 0 ? 0 : g > 63 ? 63 : g; b = b < 0 ? 0 : b > 31 ? 31 : b; return r << 11 | g << 5 | b; }
static inline void d565(int v, float *c) { int r = v >> 11, g = v >> 5 & 63, b = v & 31; c[0] = r << 3 | r >> 2; c[1] = g << 2 | g >> 4; c[2] = b << 3 | b >> 2; }

/* error de usar esos dos extremos; deja los indices */
static float prueba(const float p[16][3], int a, int b, uint32_t *ix) {
    float q[4][3], e = 0; d565(a, q[0]); d565(b, q[1]);
    for (int k = 0; k < 3; k++) { q[2][k] = (2 * q[0][k] + q[1][k]) / 3; q[3][k] = (q[0][k] + 2 * q[1][k]) / 3; }
    uint32_t m = 0;
    for (int i = 0; i < 16; i++) {
        float mejor = 1e30f; int j = 0;
        for (int k = 0; k < 4; k++) { float x = p[i][0] - q[k][0], y = p[i][1] - q[k][1], z = p[i][2] - q[k][2], d = .9f * x * x + 1.6f * y * y + .5f * z * z; if (d < mejor) { mejor = d; j = k; } }
        e += mejor; m |= (uint32_t)j << 2 * i;
    }
    *ix = m; return e;
}

static void bloque_color(const float p[16][3], uint8_t *o) {
    float m[3] = {0}, C[6] = {0}, v[3] = {.6f, .8f, .4f}, lo = 1e30f, hi = -1e30f, A[3], B[3];
    for (int i = 0; i < 16; i++) for (int k = 0; k < 3; k++) m[k] += p[i][k] / 16;
    for (int i = 0; i < 16; i++) { float x = p[i][0] - m[0], y = p[i][1] - m[1], z = p[i][2] - m[2]; C[0] += x * x; C[1] += x * y; C[2] += x * z; C[3] += y * y; C[4] += y * z; C[5] += z * z; }
    for (int r = 0; r < 6; r++) { float x = C[0] * v[0] + C[1] * v[1] + C[2] * v[2], y = C[1] * v[0] + C[3] * v[1] + C[4] * v[2], z = C[2] * v[0] + C[4] * v[1] + C[5] * v[2], n = sqrtf(x * x + y * y + z * z); if (n < 1e-6f) break; v[0] = x / n; v[1] = y / n; v[2] = z / n; }
    for (int i = 0; i < 16; i++) { float t = (p[i][0] - m[0]) * v[0] + (p[i][1] - m[1]) * v[1] + (p[i][2] - m[2]) * v[2]; if (t < lo) lo = t; if (t > hi) hi = t; }
    int ma = 0, mb = 0; uint32_t mi = 0; float me = 1e30f;
    for (int e = 0; e < 3; e++) {      /* los extremos exactos y dos apenas metidos hacia adentro */
        float r = e * .06f; for (int k = 0; k < 3; k++) { A[k] = m[k] + v[k] * (hi - (hi - lo) * r); B[k] = m[k] + v[k] * (lo + (hi - lo) * r); }
        int a = c565(A), b = c565(B); uint32_t ix; float er = prueba(p, a, b, &ix); if (er < me) { me = er; ma = a; mb = b; mi = ix; }
    }
    for (int r = 0; r < 3; r++) {      /* minimos cuadrados con los indices que quedaron */
        static const float w[4] = {1, 0, 2 / 3.f, 1 / 3.f}; float aa = 0, bb = 0, ab = 0, xa[3] = {0}, xb[3] = {0};
        for (int i = 0; i < 16; i++) { float s = w[mi >> 2 * i & 3], t = 1 - s; aa += s * s; bb += t * t; ab += s * t; for (int k = 0; k < 3; k++) { xa[k] += s * p[i][k]; xb[k] += t * p[i][k]; } }
        float D = aa * bb - ab * ab; if (fabsf(D) < 1e-4f) break;
        for (int k = 0; k < 3; k++) { A[k] = (xa[k] * bb - xb[k] * ab) / D; B[k] = (xb[k] * aa - xa[k] * ab) / D; }
        int a = c565(A), b = c565(B); uint32_t ix; float er = prueba(p, a, b, &ix); if (er >= me) break; me = er; ma = a; mb = b; mi = ix;
    }
    if (ma < mb) { int t = ma; ma = mb; mb = t; mi ^= 0x55555555u; } else if (ma == mb) mi = 0;      /* siempre el modo de 4 colores */
    o[0] = ma; o[1] = ma >> 8; o[2] = mb; o[3] = mb >> 8; memcpy(o + 4, &mi, 4);
}

static void bloque_gris(const uint8_t *p, int salto, uint8_t *o) {
    int lo = 255, hi = 0; for (int i = 0; i < 16; i++) { int v = p[i * salto]; if (v < lo) lo = v; if (v > hi) hi = v; }
    int ma = hi, mb = lo; long me = 1L << 40; uint64_t mi = 0;
    for (int e = 0; e < 3 && (e == 0 || hi - lo > 12); e++) {
        int a = hi - (hi - lo) * e / 24, b = lo + (hi - lo) * e / 24, q[8] = {a, b}; for (int k = 1; k < 7; k++) q[k + 1] = ((7 - k) * a + k * b + 3) / 7;
        long er = 0; uint64_t ix = 0;
        for (int i = 0; i < 16; i++) { int v = p[i * salto], j = 0, m = 1 << 30; for (int k = 0; k < 8; k++) { int d = v - q[k]; d *= d; if (d < m) { m = d; j = k; } } er += m; ix |= (uint64_t)j << 3 * i; }
        if (er < me) { me = er; ma = a; mb = b; mi = ix; }
    }
    if (ma == mb) mi = 0;
    o[0] = ma; o[1] = mb; for (int k = 0; k < 6; k++) o[2 + k] = mi >> 8 * k;
}

/* im: RGBA de 8 bits. tipo 1, 3 o 5. Escribe todos los niveles seguidos y devuelve cuantos bytes ocupo */
long comprimir(const uint8_t *im, int h, int w, int tipo, int mips, uint8_t *sal) {
    int B = tipo == 1 ? 8 : 16; long pos = 0; uint8_t *nivel = malloc((size_t)h * w * 4); memcpy(nivel, im, (size_t)h * w * 4);
    for (int k = 0; k < mips; k++) {
        int bh = (h + 3) / 4, bw = (w + 3) / 4;
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) {
            uint8_t q[64]; float p[16][3]; uint8_t *o = sal + pos + ((long)y * bw + x) * B;
            for (int i = 0; i < 16; i++) { int yy = y * 4 + i / 4, xx = x * 4 + i % 4; memcpy(q + 4 * i, nivel + 4 * ((long)(yy < h ? yy : h - 1) * w + (xx < w ? xx : w - 1)), 4); for (int c = 0; c < 3; c++) p[i][c] = q[4 * i + c]; }
            if (tipo == 5) { bloque_gris(q, 4, o); bloque_gris(q + 1, 4, o + 8); }
            else if (tipo == 3) { bloque_gris(q + 3, 4, o); bloque_color(p, o + 8); }
            else bloque_color(p, o);
        }
        pos += (long)bh * bw * B; int nh = h > 1 ? h / 2 : 1, nw = w > 1 ? w / 2 : 1;
        if (k < mips - 1) {
            uint8_t *s = malloc((size_t)nh * nw * 4);
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) { int y0 = h > 1 ? 2 * y : 0, y1 = h > 1 ? 2 * y + 1 : 0, x0 = w > 1 ? 2 * x : 0, x1 = w > 1 ? 2 * x + 1 : 0; for (int c = 0; c < 4; c++) s[4 * ((long)y * nw + x) + c] = (nivel[4 * ((long)y0 * w + x0) + c] + nivel[4 * ((long)y0 * w + x1) + c] + nivel[4 * ((long)y1 * w + x0) + c] + nivel[4 * ((long)y1 * w + x1) + c] + 2) / 4; }
            free(nivel); nivel = s; h = nh; w = nw;
        }
    }
    free(nivel); return pos;
}
