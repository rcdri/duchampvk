// Cheaper RGSS texture filtering (what Minecraft's Fancy preset selects).
//
// sampleRGSS() in texture_sampling.glsl ends with   return mix(nearestColor, rgssColor, blendFactor);
// and always pays for both sides: one gradient sample plus eight explicit-LOD samples per pixel. blendFactor is a
// smoothstep, so for most pixels it is exactly 0 or 1 and one side is multiplied by zero. We add two early returns:
//   after blendFactor is computed:   if (blendFactor <= 0) return sampleNearest(...);
//   before the sampleNearest call:   if (blendFactor >= 1) return rgssColor;
// Not bit-exact: on this GPU 3 of 72.8 million pixels came out 1/255 different, all from the first return (rounding).
// The function is only touched if it has exactly this shape.
#pragma once
#include "pull.h"

enum { OpExtInst = 12, OpTypeBool = 20, OpFunctionParameter = 55, OpFunctionEnd = 56, OpFunctionCall = 57, OpStore = 62, OpCompositeConstruct = 80,
       OpFOrdLessThanEqual = 188, OpFOrdGreaterThanEqual = 190, OpPhi = 245, OpSelectionMerge = 247, OpLabel = 248, OpBranchConditional = 250, OpReturnValue = 254 };
#define RGSS_ARGS 8

static uint32_t* rgss_rewrite(const uint32_t* w, size_t n, size_t* out_n) {
    if (n < 6 || w[0] != 0x07230203) return NULL;
    // Find the function by its debug name, then its instruction range.
    uint32_t fn = 0, boolean = 0; size_t types = 0, f0 = 0, f1 = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return NULL;
        if (op == OpName && len > 5 && !strncmp((const char*)(w + i + 2), "sampleRGSS(", 11)) { if (fn) return NULL; fn = w[i + 1]; }
        if (op == OpTypeBool) boolean = w[i + 1];
        if (op == OpFunction && !types) types = i;
        if (op == OpFunction && fn && w[i + 2] == fn) f0 = i;
        if (op == OpFunctionEnd && f0 && !f1) f1 = i;
    }
    if (!f0 || !f1) return NULL;
    // The tail, read backwards without debug lines: call, store, load, load, load, construct, mix, return.
    size_t at[8], prev[4096]; int np = 0;
    for (size_t i = f0; i < f1; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if (op == OpPhi || np == 4096) return NULL;
        if (op != 8 && op != 317) prev[np++] = i;   // OpLine, OpNoLine
    }
    if (np < 24) return NULL;
    for (int k = 0; k < 8; k++) at[k] = prev[np - 8 + k];
    const uint32_t *call = w + at[0], *st = w + at[1], *ln = w + at[2], *lr = w + at[3], *lb = w + at[4], *cc = w + at[5], *mx = w + at[6], *rt = w + at[7];
#define IS(p, o, l) ((p)[0] == ((uint32_t)(l) << 16 | (o)))
    uint32_t nargs = (call[0] >> 16) - 4;
    if ((call[0] & 0xffff) != OpFunctionCall || (call[0] >> 16) < 6 || nargs > RGSS_ARGS || !IS(st, OpStore, 3) || st[2] != call[2] || !IS(ln, OpLoad, 4) || ln[3] != st[1] || !IS(lr, OpLoad, 4) || !IS(lb, OpLoad, 4)
        || !IS(cc, OpCompositeConstruct, 7) || cc[3] != lb[2] || cc[4] != lb[2] || cc[5] != lb[2] || cc[6] != lb[2]
        || !IS(mx, OpExtInst, 8) || mx[4] != 46 || mx[5] != ln[2] || mx[6] != lr[2] || mx[7] != cc[2] || !IS(rt, OpReturnValue, 2) || rt[1] != mx[2]) return NULL;   // 46: FMix
    uint32_t blend = lb[3], rgss = lr[3], flt = lb[1], vec = call[1];
    // The call's arguments: the sampler is passed through, everything else is "load variable, store to temporary".
    uint32_t var[RGSS_ARGS] = {0}, vty[RGSS_ARGS] = {0}; int first = np - 8;
    for (int a = (int)nargs - 1; a > 0; a--) {
        first -= 2; const uint32_t *l = w + prev[first], *s = w + prev[first + 1];
        if (!IS(l, OpLoad, 4) || !IS(s, OpStore, 3) || s[2] != l[2] || s[1] != call[4 + a]) return NULL;
        var[a] = l[3]; vty[a] = l[1];
    }
    size_t cut2 = prev[first], cut1 = 0; uint32_t value = 0;
    // blendFactor must be stored exactly once, in the entry block, and the arguments must not change afterwards.
    int seen = 0;
    for (int k = 0; k < np; k++) {
        const uint32_t* p = w + prev[k]; seen += (p[0] & 0xffff) == OpLabel;
        if ((p[0] & 0xffff) != OpStore) continue;
        if (p[1] == blend) { if (cut1 || seen != 1 || !IS(p, OpStore, 3)) return NULL; cut1 = prev[k] + 3; value = p[2]; continue; }
        for (uint32_t a = 1; cut1 && a < nargs; a++) if (p[1] == var[a]) return NULL;
    }
    if (!cut1 || cut1 > cut2) return NULL;

    uint32_t* o = malloc((n + 128) * 4), id = w[3]; if (!o) return NULL;
    size_t k = 5; memcpy(o, w, 20);
    uint32_t zero = id++, one = id++; bool newbool = !boolean; if (newbool) boolean = id++;
#define PUT(...) do { const uint32_t t_[] = {__VA_ARGS__}; memcpy(o + k, t_, sizeof t_); k += sizeof t_ / 4; } while (0)
#define OP(op, len) ((uint32_t)(len) << 16 | (op))
    for (size_t i = 5; i < n;) {
        if (i == types) { if (newbool) PUT(OP(OpTypeBool, 2), boolean); PUT(OP(OpConstant, 4), flt, zero, 0, OP(OpConstant, 4), flt, one, 0x3f800000); }
        if (i == cut1) {
            uint32_t c = id++, yes = id++, no = id++, r;
            PUT(OP(OpFOrdLessThanEqual, 5), boolean, c, value, zero, OP(OpSelectionMerge, 3), no, 0, OP(OpBranchConditional, 4), c, yes, no, OP(OpLabel, 2), yes);
            for (uint32_t a = 1; a < nargs; a++) { uint32_t t = id++; PUT(OP(OpLoad, 4), vty[a], t, var[a], OP(OpStore, 3), call[4 + a], t); }
            r = id++; memcpy(o + k, call, (4 + nargs) * 4); o[k + 2] = r; k += 4 + nargs;
            PUT(OP(OpReturnValue, 2), r, OP(OpLabel, 2), no);
        }
        if (i == cut2) {
            uint32_t b = id++, c = id++, yes = id++, no = id++, r = id++;
            PUT(OP(OpLoad, 4), flt, b, blend, OP(OpFOrdGreaterThanEqual, 5), boolean, c, b, one, OP(OpSelectionMerge, 3), no, 0, OP(OpBranchConditional, 4), c, yes, no,
                OP(OpLabel, 2), yes, OP(OpLoad, 4), vec, r, rgss, OP(OpReturnValue, 2), r, OP(OpLabel, 2), no);
        }
        uint32_t len = w[i] >> 16; memcpy(o + k, w + i, len * 4); k += len; i += len;
    }
    o[3] = id; *out_n = k;
    return o;
#undef PUT
#undef OP
#undef IS
}
