// Compares two BENCH_RAW files: rawdiff a b width height
#include <stdio.h>
#include <stdlib.h>
int main(int c, char** v) {
    if (c < 5) return 2;
    FILE *a = fopen(v[1], "rb"), *b = fopen(v[2], "rb"); size_t n = (size_t)atoi(v[3]) * atoi(v[4]) * 4; unsigned char *x = malloc(n), *y = malloc(n);
    if (!a || !b) return 2;
    unsigned long long hist[256] = {0}, px = 0, bad = 0; int f = 0, fb = 0;
    for (; fread(x, 1, n, a) == n && fread(y, 1, n, b) == n; f++) { unsigned long long k = 0; for (size_t i = 0; i < n; i += 4) { int m = 0; for (int j = 0; j < 4; j++) { int d = abs(x[i + j] - y[i + j]); if (d > m) m = d; } hist[m]++; k += m > 0; } px += n / 4; bad += k; fb += k > 0; }
    printf("%d frames, %d differ; %llu of %llu pixels differ;", f, fb, bad, px); for (int i = 1; i < 256; i++) if (hist[i]) printf(" by %d: %llu", i, hist[i]); puts("");
}
