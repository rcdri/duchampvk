// Runs the shader rewrites on a .spv file: pulltest in.spv [out.spv]
#include <stdio.h>
#include "../src/rgss.h"
int main(int c, char** v) {
    static uint32_t b[1 << 18]; FILE* f = fopen(v[1], "rb"); size_t n = fread(b, 4, 1 << 18, f), m; pull_t p;
    uint32_t* q = rgss_rewrite(b, n, &m);
    if (q) { printf("%s: RGSS rewritten, %zu -> %zu words\n", v[1], n, m); if (c > 2) { f = fopen(v[2], "wb"); fwrite(q, 4, m, f); fclose(f); } return 0; }
    bool ok = pull_scan(b, n, &p); printf("%s: %s var %u img %u vec %u uint %u set %u binding %u fetches %u\n", v[1], ok ? "match" : "no match", p.var, p.img, p.vec, p.uint_t, p.set, p.binding, p.fetches);
    if (!ok) return 1;
    uint32_t* o = pull_rewrite(b, n, &p, 9, &m); if (!o) return 2;
    if (c > 2) { f = fopen(v[2], "wb"); fwrite(o, 4, m, f); fclose(f); }
    return 0;
}
