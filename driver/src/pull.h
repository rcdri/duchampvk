// Terrain vertex fetch through a storage buffer.
//
// Minecraft 26.4's terrain vertex shader reads vertices with texelFetch() on a uniform texel buffer, which goes through
// Mali's slow typed-fetch path, four times per vertex. The same bytes read from a storage buffer give identical
// results faster. We rewrite the shader's SPIR-V when its pipeline is created and mirror the texel buffer descriptor
// into an extra storage buffer binding. Anything unexpected leaves the original shader in place.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { OpName = 5, OpEntryPoint = 15, OpTypeInt = 21, OpTypeVector = 23, OpTypeImage = 25, OpTypeSampledImage = 27, OpTypeRuntimeArray = 29,
       OpTypeStruct = 30, OpTypePointer = 32, OpConstant = 43, OpFunction = 54, OpVariable = 59, OpLoad = 61, OpAccessChain = 65,
       OpDecorate = 71, OpMemberDecorate = 72, OpImageFetch = 95, OpImage = 100 };
#define SPV_NAME "TerrainVertexBuffer"

typedef struct { uint32_t var, img, vec, uint_t, set, binding, fetches; } pull_t;

// Is this a vertex shader with exactly one "usamplerBuffer TerrainVertexBuffer" whose fetches we can replace?
static bool pull_scan(const uint32_t* w, size_t n, pull_t* o) {
    memset(o, 0, sizeof *o);
    if (n < 6 || w[0] != 0x07230203 || w[1] < 0x10300 || w[3] > 1 << 20) return false;
    uint32_t bound = w[3], simg = 0, vars = 0; bool vertex = false, ok = true, hs = false, hb = false;
    uint32_t* type = calloc(bound, sizeof *type);   // pointer type -> pointee, value -> its type
    if (!type) return false;
#define ID(x) ((x) < bound ? (x) : (ok = false, 0))
    for (size_t i = 5; ok && i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t* a = w + i;
        if (!len || i + len > n) { ok = false; break; }
        switch (op) {
        case OpEntryPoint: vertex = len > 2 && a[1] == 0; if (!vertex) ok = false; break;
        case OpName: if (len == 2 + sizeof(SPV_NAME) / 4 + (sizeof(SPV_NAME) % 4 != 0) && !strncmp((const char*)(a + 2), SPV_NAME, sizeof(SPV_NAME))) o->var = a[1]; break;
        case OpTypeInt: if (len == 4 && a[2] == 32 && a[3] == 0) o->uint_t = a[1]; break;
        case OpTypeImage: if (len >= 9 && a[2] == o->uint_t && o->uint_t && a[3] == 5 && a[7] == 1) { if (o->img) ok = false; o->img = a[1]; } break;   // Dim Buffer, sampled
        case OpTypeSampledImage: if (o->img && a[2] == o->img) simg = a[1]; break;
        case OpTypePointer: if (len == 4) { if (a[2] == 12) ok = false; type[ID(a[1])] = a[3]; } break;   // 12: already uses storage buffers
        case OpVariable: if (len >= 4 && a[3] == 0) { uint32_t t = type[ID(a[1])]; if (t && (t == simg || t == o->img)) { vars++; if (a[2] != o->var) ok = false; } } break;
        case OpImage: if (len == 4) type[ID(a[2])] = a[1]; break;
        case OpLoad: if (len >= 4) type[ID(a[2])] = a[1]; break;
        case OpImageFetch: if ((len != 5 && !(len == 6 && !(a[5] & ~0x3000u))) ||   // 0x3000: SignExtend, ZeroExtend
                            !o->img || type[ID(a[3])] != o->img || (o->vec && o->vec != a[1])) ok = false; else { o->vec = a[1]; o->fetches++; } break;
        default: break;
        }
        i += len;
    }
    free(type);
    if (!ok || !vertex || !o->var || vars != 1 || !o->fetches) return false;
    for (size_t i = 5; i < n; i += w[i] >> 16) if ((w[i] & 0xffff) == OpDecorate && w[i + 1] == o->var) {
        if (w[i + 2] == 34) { o->set = w[i + 3]; hs = true; } else if (w[i + 2] == 33) { o->binding = w[i + 3]; hb = true; }
    }
    return hs && hb;
#undef ID
}

// Returns a rewritten copy that reads the storage buffer at (p->set, mirror), or NULL.
static uint32_t* pull_rewrite(const uint32_t* w, size_t n, const pull_t* p, uint32_t mirror, size_t* out_n) {
    uint32_t* o = malloc((n + 64 + p->fetches * 5) * 4);
    if (!o) return NULL;
    uint32_t id = w[3], rta = id++, st = id++, pst = id++, pv = id++, var = id++, zero = id++;
    size_t k = 5; bool deco = false, types = false;
    memcpy(o, w, 20);
#define PUT(...) do { const uint32_t t_[] = {__VA_ARGS__}; memcpy(o + k, t_, sizeof t_); k += sizeof t_ / 4; } while (0)
#define OP(op, len) ((uint32_t)(len) << 16 | (op))
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!deco && (op == OpDecorate || op == OpMemberDecorate)) {
            deco = true;
            PUT(OP(OpDecorate, 4), rta, 6, 16, OP(OpDecorate, 3), st, 2, OP(OpMemberDecorate, 5), st, 0, 35, 0, OP(OpMemberDecorate, 4), st, 0, 24,
                OP(OpDecorate, 4), var, 34, p->set, OP(OpDecorate, 4), var, 33, mirror);
        }
        if (!types && op == OpFunction) {
            types = true;
            PUT(OP(OpTypeRuntimeArray, 3), rta, p->vec, OP(OpTypeStruct, 3), st, rta, OP(OpTypePointer, 4), pst, 12, st, OP(OpTypePointer, 4), pv, 12, p->vec,
                OP(OpVariable, 4), pst, var, 12, OP(OpConstant, 4), p->uint_t, zero, 0);
        }
        if (op == OpImageFetch) {   // the scan guarantees every fetch in the module is ours
            PUT(OP(OpAccessChain, 6), pv, id, var, zero, w[i + 4], OP(OpLoad, 4), w[i + 1], w[i + 2], id); id++;
            continue;
        }
        memcpy(o + k, w + i, len * 4);
        if (op == OpEntryPoint && w[1] >= 0x10400) { o[k] = OP(op, len + 1); o[k + len] = var; k++; }   // 1.4+ lists every global here
        k += len;
    }
    o[3] = id;
    *out_n = k;
    if (deco && types) return o;
    free(o); return NULL;
#undef PUT
#undef OP
}
