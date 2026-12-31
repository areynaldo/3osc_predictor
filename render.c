/* Fast version of data.render(): one note per example, peak-normalised.
 *   zig cc -O3 -ffast-math -mcpu=native -shared -o render.dll render.c
 *
 * params, one row of 27 doubles per example:
 *   freq_dt, wave, level, pw, phase0   for each of 3 oscillators (15)
 *   cutoff, res, env_amt, keytrack_oct,
 *   amp a d s r, filt a d s r          (12)
 */
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define PI 3.14159265358979323846

typedef struct { double level, ca, cd, cr, s; int stage; } Env;

static Env env_new(const double *p, double sr) {
    double a = p[0] * sr, d = p[1] * sr, r = p[3] * sr;
    Env e = {0.0, exp(log(0.2 / 1.2) / (a > 1 ? a : 1)), exp(log(0.01) / (d > 1 ? d : 1)),
             exp(log(0.001) / (r > 1 ? r : 1)), p[2], 0};
    return e;
}

static inline double env_next(Env *e) {       /* stage: 0 attack, 1 decay, 2 release */
    if (e->stage == 0) {
        e->level = 1.2 + (e->level - 1.2) * e->ca;
        if (e->level >= 1.0) { e->level = 1.0; e->stage = 1; }
    } else if (e->stage == 1) {
        e->level = e->s + (e->level - e->s) * e->cd;
    } else {
        e->level *= e->cr;
    }
    return e->level;
}

static inline double polyblep(double t, double dt) {
    if (t < dt) { double x = t / dt; return x + x - x * x - 1.0; }
    if (t > 1.0 - dt) { double x = (t - 1.0) / dt; return x * x + x + x + 1.0; }
    return 0.0;
}

static inline double osc(int wave, double ph, double dt, double pw) {
    switch (wave) {
    case 0: return 2.0 * ph - 1.0 - polyblep(ph, dt);
    case 1: {
        double q = ph - pw;
        if (q < 0) q += 1.0;
        return (ph < pw ? 1.0 : -1.0) + polyblep(ph, dt) - polyblep(q, dt) - (2.0 * pw - 1.0);
    }
    case 2: return 1.0 - 4.0 * fabs(ph - 0.5);
    default: return sin(2.0 * PI * ph);
    }
}

API void render(const double *params, int count, int n, int gate, double sr, float *out) {
    for (int b = 0; b < count; b++) {
        const double *p = params + 27 * b, *g = p + 15;
        float *y = out + (long long)b * n;
        Env amp = env_new(g + 4, sr), fenv = env_new(g + 8, sr);
        double k = 2.0 - 1.95 * g[1], ic1 = 0, ic2 = 0, peak = 0;
        for (int i = 0; i < n; i++) {
            if (i == gate) amp.stage = fenv.stage = 2;
            double x = 0;
            for (int j = 0; j < 3; j++) {
                const double *o = p + 5 * j;
                double ph = o[4] + o[0] * (i + 1);
                ph -= floor(ph);
                x += o[2] * osc((int)o[1], ph, o[0], o[3]);
            }
            x *= 0.7071067811865476;
            double fc = g[0] * exp2(g[2] * env_next(&fenv) + g[3]);
            fc = fc < 20.0 ? 20.0 : fc > 0.45 * sr ? 0.45 * sr : fc;
            double w = tan(PI * fc / sr);
            double a1 = 1.0 / (1.0 + w * (w + k)), a2 = w * a1, a3 = w * a2;
            double v3 = x - ic2;
            double v1 = a1 * ic1 + a2 * v3;
            double v2 = ic2 + a2 * ic1 + a3 * v3;
            ic1 = 2.0 * v1 - ic1;
            ic2 = 2.0 * v2 - ic2;
            double s = tanh(v2 * env_next(&amp) * 0.25);
            y[i] = (float)s;
            if (fabs(s) > peak) peak = fabs(s);
        }
        float scale = (float)(1.0 / (peak + 1e-9));
        for (int i = 0; i < n; i++) y[i] *= scale;
    }
}
