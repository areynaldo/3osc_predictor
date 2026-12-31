/* WASM build: the training renderer plus the same log-mel as model.logmel. */
#include <math.h>
#include <emscripten.h>
#include "../render.c"

#define N_FFT 2048
#define HOP 256
#define N_MELS 128
#define BINS (N_FFT / 2 + 1)
#define RATE 22050.0

static double bank[N_MELS][BINS];
static int have_bank = 0;

static double mel_of(double f) { return 2595.0 * log10(1.0 + f / 700.0); }

static void make_bank(void) {
    double lo = mel_of(30.0), hi = mel_of(RATE / 2), hz[N_MELS + 2];
    for (int i = 0; i < N_MELS + 2; i++)
        hz[i] = 700.0 * (pow(10.0, (lo + (hi - lo) * i / (N_MELS + 1)) / 2595.0) - 1.0);
    for (int m = 0; m < N_MELS; m++)
        for (int k = 0; k < BINS; k++) {
            double f = (RATE / 2) * k / (BINS - 1);
            double up = (f - hz[m]) / (hz[m + 1] - hz[m]);
            double down = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1]);
            double v = up < down ? up : down;
            bank[m][k] = v > 0 ? v : 0;
        }
    have_bank = 1;
}

static void fft(double *re, double *im) {
    for (int i = 1, j = 0; i < N_FFT; i++) {
        int bit = N_FFT >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= N_FFT; len <<= 1) {
        double ang = -2.0 * PI / len;
        for (int k = 0; k < len / 2; k++) {
            double wr = cos(ang * k), wi = sin(ang * k);
            for (int i = k; i < N_FFT; i += len) {
                int j = i + len / 2;
                double xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
                re[j] = re[i] - xr; im[j] = im[i] - xi;
                re[i] += xr; im[i] += xi;
            }
        }
    }
}

/* out: N_MELS rows of 1 + n / HOP frames, scaled to -1..1 as the model expects */
EMSCRIPTEN_KEEPALIVE void logmel(const float *audio, int n, float *out) {
    static double re[N_FFT], im[N_FFT], mag[BINS];
    int frames = 1 + n / HOP;
    if (!have_bank) make_bank();
    for (int t = 0; t < frames; t++) {
        for (int i = 0; i < N_FFT; i++) {
            int s = t * HOP - N_FFT / 2 + i;           /* centred, reflect pad */
            if (s < 0) s = -s;
            if (s >= n) s = 2 * (n - 1) - s;
            float q = truncf(audio[s] * 32767.0f * 1.000001f) / 32767.0f;
            re[i] = q * (0.5 - 0.5 * cos(2.0 * PI * i / N_FFT));
            im[i] = 0;
        }
        fft(re, im);
        for (int k = 0; k < BINS; k++) mag[k] = sqrt(re[k] * re[k] + im[k] * im[k]);
        for (int m = 0; m < N_MELS; m++) {
            double sum = 0;
            for (int k = 0; k < BINS; k++) sum += mag[k] * bank[m][k];
            double v = (log10(sum + 1e-5) + 5.0) / 8.0;
            v = v < 0 ? 0 : v > 1 ? 1 : v;
            out[m * frames + t] = (float)(rint(v * 255.0) / 127.5 - 1.0);
        }
    }
}

EMSCRIPTEN_KEEPALIVE void render_one(const double *params, float *out) {
    render(params, 1, 2 * (int)RATE, (int)(1.5 * RATE), RATE, out);
}
