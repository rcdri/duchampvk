// duchampvk - Vulkan HAL layer for Mali-G615 (POCO X6 Pro / duchamp), tuned for Minecraft Java 26.4+.
//
// Loaded by the Android Vulkan loader as if it were the GPU driver. It forwards to a real driver
// (ARM's vendor blob, or a bundled Mesa PanVK) and adds:
//   1. VK_EXT_vertex_attribute_divisor when the driver lacks it (divisor 1 == core instancing).
//   2. A persistent pipeline cache (the game passes VK_NULL_HANDLE).
//   3. Terrain vertex fetch through a storage buffer (pull.h).
//   4. Waiting for a swapchain image only where it is written (the final blit), not before all GPU work.
//   5. Renaming of small uniform buffers, so overwriting them needs neither a GPU copy nor a wait.
//   6. RGSS texture filtering without the samples that are multiplied by zero (rgss.h).
//   7. Barrier narrowing. The game emits ALL_COMMANDS->ALL_COMMANDS after every pass and copy, which
//      stops a tile-based GPU overlapping vertex work of one pass with fragment work of another.
//
// Settings: env DUCHAMPVK_<NAME>, else Android property debug.duchampvk.<name>.
//   backend = vendor | panvk | /path/to/driver.so      sync = narrow | full
//   cache   = 1 | 0                                    stats = 0 | 1
//   rename  = 1 | 0          (uniform buffer renaming)
//   copies  = 1 | 0          (buffer copies that do not overlap do not wait for each other)
//   prio    = 1 | nice | 0   (render thread: higher priority than the chunk builders and kept on the big cores; nice: priority only)
//   blur    = 1 | 0          (menu background blur: shade blocks of 2x2 pixels)
//   vstore  = 1 | 0          (report vertexPipelineStoresAndAtomics, which Iris requires; see fake_vstore)
//   rgss    = 1 | 0          (skip zero-weight samples in RGSS filtering, see rgss.h)
//   pull    = ssbo | texel   (how terrain vertices are fetched, see pull.h)
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_ANDROID_KHR
#include <vulkan/vulkan.h>
#include <android/dlext.h>
#include <android/log.h>
#include <sys/system_properties.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
#include "pull.h"
#include "rgss.h"

#define LOG(...) do { __android_log_print(ANDROID_LOG_INFO, "duchampvk", __VA_ARGS__); \
                      if (g_stderr) { fprintf(stderr, "duchampvk: " __VA_ARGS__); fputc('\n', stderr); } } while (0)
static bool g_stderr;

// ---------------------------------------------------------------- Android HAL ABI (hardware/hwvulkan.h)
struct hw_module; struct hw_device;
struct hw_methods { int (*open)(const struct hw_module*, const char*, struct hw_device**); };
struct hw_module {
    uint32_t tag; uint16_t module_api_version, hal_api_version;
    const char *id, *name, *author; struct hw_methods* methods; void* dso; uint64_t reserved[32 - 7];
};
struct hw_device { uint32_t tag, version; struct hw_module* module; uint64_t reserved[12]; int (*close)(struct hw_device*); };
struct hwvulkan_device {
    struct hw_device common;
    PFN_vkEnumerateInstanceExtensionProperties EnumerateInstanceExtensionProperties;
    PFN_vkCreateInstance CreateInstance;
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
};
#define HW_TAG(a, b, c, d) (((a) << 24) | ((b) << 16) | ((c) << 8) | (d))

// ---------------------------------------------------------------- settings
static bool setting(const char* name, char out[PROP_VALUE_MAX]) {
    char key[64];
    snprintf(key, sizeof key, "DUCHAMPVK_%s", name);
    for (char* c = key; *c; c++) if (*c >= 'a' && *c <= 'z') *c -= 32;
    const char* e = getenv(key);
    if (e && *e) { snprintf(out, PROP_VALUE_MAX, "%s", e); return true; }
    snprintf(key, sizeof key, "debug.duchampvk.%s", name);
    char v[PROP_VALUE_MAX];
    if (__system_property_get(key, v) <= 0) return false;   // leaves the caller's default in place
    memcpy(out, v, sizeof v);
    return true;
}
static bool setting_is(const char* name, const char* value, bool dflt) {
    char v[PROP_VALUE_MAX];
    return setting(name, v) ? !strcmp(v, value) : dflt;
}

static struct { bool narrow, cache, stats, broken, pull, rename, rgss, copies, prio, pin, vstore, blur; } cfg;   // broken: test-only, drops a needed dependency

// ---------------------------------------------------------------- real driver
static struct hwvulkan_device* real_dev;
static VkInstance real_inst;
static PFN_vkGetInstanceProcAddr real_gipa;
static PFN_vkGetDeviceProcAddr real_gdpa;
static bool fake_divisor;   // the driver has no divisor extension, so we provide it

#define INSTANCE_FNS(X) X(GetPhysicalDeviceFeatures) X(EnumerateDeviceExtensionProperties) X(GetPhysicalDeviceFeatures2) \
    X(GetPhysicalDeviceProperties2) X(CreateDevice) X(DestroyInstance)
#define DEVICE_FNS(X) X(DestroyDevice) X(CreateGraphicsPipelines) X(CreatePipelineCache) X(DestroyPipelineCache) \
    X(GetPipelineCacheData) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
    X(CreateDescriptorSetLayout) X(CreateFramebuffer) X(DestroyFramebuffer) X(CreateImageView) X(DestroyImageView) \
    X(CreateImage) X(DestroyImage) X(CmdPipelineBarrier) X(CmdPipelineBarrier2) X(CmdBeginRenderPass2) \
    X(CmdEndRenderPass2) X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdBeginRendering) X(CmdEndRendering) \
    X(CmdCopyBuffer) X(CmdCopyImage) X(CmdBlitImage) X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) \
    X(CmdUpdateBuffer) X(CmdFillBuffer) X(CmdClearColorImage) X(CmdClearDepthStencilImage) X(CmdResolveImage) \
    X(CmdDispatch) X(CmdDispatchIndirect) X(CmdExecuteCommands) X(CmdWriteTimestamp2) X(QueueSubmit) X(QueueSubmit2) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(DestroyDescriptorSetLayout) X(CreateDescriptorPool) \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateBuffer) X(CreateBufferView) X(DestroyBufferView) X(GetDeviceBufferMemoryRequirements) X(DestroySemaphore) X(DestroyBuffer) X(MapMemory) X(UnmapMemory) \
    X(FreeMemory) X(BindBufferMemory) X(BindBufferMemory2) X(AllocateMemory) X(GetBufferMemoryRequirements) X(CreateDescriptorUpdateTemplate) X(CreateSemaphore) X(GetSemaphoreCounterValue) X(WaitSemaphores) X(WaitForFences) \
    X(CmdCopyQueryPoolResults) X(CmdSetEvent2) X(CmdWaitEvents2) X(CmdResetEvent2) \
    X(CmdCopyBuffer2) X(CmdCopyImage2) X(CmdBlitImage2) X(CmdCopyBufferToImage2) X(CmdCopyImageToBuffer2) X(CmdResolveImage2)
#define DECL(n) static PFN_vk##n r_##n;
INSTANCE_FNS(DECL) DEVICE_FNS(DECL)

// ---------------------------------------------------------------- handle map (locked; nothing on a per-draw path uses it more than once)
typedef struct { uint64_t k, v[3]; } ent_t;
typedef struct { ent_t* e; uint32_t cap, n; pthread_mutex_t m; atomic_uint gen; } map_t;
static uint32_t hash64(uint64_t k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; return (uint32_t)k; }
static ent_t* map_slot(ent_t* e, uint32_t cap, uint64_t k) { uint32_t i = hash64(k) & (cap - 1); while (e[i].k && e[i].k != k) i = (i + 1) & (cap - 1); return e + i; }
static bool map_put3(map_t* m, uint64_t k, uint64_t a, uint64_t b, uint64_t c) {
    bool ok = true;
    pthread_mutex_lock(&m->m);
    if ((m->n + 1) * 2 > m->cap) {
        uint32_t cap = m->cap ? m->cap * 2 : 256; ent_t* e = calloc(cap, sizeof *e);
        if (e) { for (uint32_t i = 0; i < m->cap; i++) if (m->e[i].k) *map_slot(e, cap, m->e[i].k) = m->e[i]; free(m->e); m->e = e; m->cap = cap; }
        else ok = m->cap && m->n + 1 < m->cap;
    }
    if (ok) { ent_t* s = map_slot(m->e, m->cap, k); if (!s->k) m->n++; *s = (ent_t){k, {a, b, c}}; atomic_fetch_add_explicit(&m->gen, 1, memory_order_release); }
    pthread_mutex_unlock(&m->m);
    return ok;
}
static bool map_put(map_t* m, uint64_t k, uint64_t v) { return map_put3(m, k, v, 0, 0); }
static bool map_get3(map_t* m, uint64_t k, uint64_t v[3]) {
    pthread_mutex_lock(&m->m);
    ent_t* s = m->cap ? map_slot(m->e, m->cap, k) : NULL; bool ok = s && s->k;
    if (ok) memcpy(v, s->v, sizeof s->v);
    pthread_mutex_unlock(&m->m);
    return ok;
}
static uint64_t map_get(map_t* m, uint64_t k) { uint64_t v[3]; return map_get3(m, k, v) ? v[0] : 0; }   // 0 = unknown, always the conservative answer
static uint64_t map_del(map_t* m, uint64_t k) {
    uint64_t old = 0;
    pthread_mutex_lock(&m->m);
    ent_t* s = m->cap && k ? map_slot(m->e, m->cap, k) : NULL;
    if (s && s->k) {
        old = s->v[0]; m->n--; atomic_fetch_add_explicit(&m->gen, 1, memory_order_release);
        uint32_t mask = m->cap - 1, i = (uint32_t)(s - m->e), j = i;
        for (;;) {   // backward-shift deletion keeps probe chains intact
            j = (j + 1) & mask;
            if (!m->e[j].k) break;
            uint32_t h = hash64(m->e[j].k) & mask;
            if (((j - h) & mask) >= ((j - i) & mask)) { m->e[i] = m->e[j]; i = j; }
        }
        m->e[i].k = 0;
    }
    pthread_mutex_unlock(&m->m);
    return old;
}
// Per-thread cache in front of a map that changes rarely but is read for every draw. Any change to the map empties it.
typedef struct { uint64_t k, v; uint64_t gen; } hot_t;
#define HOT 128
static inline uint64_t map_hot(map_t* m, hot_t* cache, uint64_t k) {
    uint64_t g = (uint64_t)atomic_load_explicit(&m->gen, memory_order_acquire) + 1;   // +1: a zeroed entry never matches
    hot_t* h = &cache[(k >> 4 ^ k >> 11 ^ k >> 17) & (HOT - 1)];
    if (__builtin_expect(h->k != k || h->gen != g, 0)) *h = (hot_t){k, map_get(m, k), g};
    return h->v;
}
#define MAP {.m = PTHREAD_MUTEX_INITIALIZER}
static map_t m_cmd = MAP, m_view = MAP, m_image = MAP, m_fb = MAP, m_module = MAP, m_dsl = MAP, m_layout = MAP, m_set = MAP, m_bview = MAP, m_acquire = MAP,
             m_map = MAP, m_bind = MAP;
enum { IMG_KNOWN = 1, IMG_SMALL = 2, IMG_SWAP = 4 };

// ---------------------------------------------------------------- barrier narrowing
// Work already recorded, by what it may have touched:
enum { W_ATT = 1,    // render pass: attachment writes and fragment reads, large targets only
       W_SMALL = 2,  // render pass into a small target (e.g. the 16x16 lightmap, sampled by vertex shaders)
       W_GEOM = 4,   // render pass: vertex, index, indirect and vertex-shader reads
       W_XFER = 8,   // copies, blits, clears
       W_OTHER = 16  // anything not modelled: always fully synchronised
};
enum { D_GEOM, D_FRAG, D_XFER, D_COUNT };
#define ST_GEOM (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT)
#define ST_FRAG (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | \
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
#define ST_XFER VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define ST_ALL VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define ACC_RW (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)

typedef struct {
    uint8_t seen;            // work since the application's last full barrier
    uint8_t pend[D_COUNT];   // work the application asked to order before later work of class D
    uint8_t rp_kind;         // W_ATT or W_SMALL for the open render pass
    // Buffer ranges touched by copies since the last barrier between transfers. xany: some transfer is not in the list.
    bool xany; uint16_t nr;
    struct { uint64_t buf, lo, hi; bool write; } r[128];
} cb_t;

// Set when something appears that this model does not cover (storage writes, compute): every barrier is full from then on.
static atomic_bool g_strict;
static struct { atomic_uint in, out, passes, copies, pipelines, renamed; atomic_ullong bytes, gpu_ns, alloc_ns; } st;

static void go_strict(const char* why) {
    if (!atomic_exchange(&g_strict, true)) LOG("sync: %s in use, keeping full barriers", why);
}
static VkPipelineStageFlags2 src_stages(uint8_t w) {
    if (w & W_OTHER) return ST_ALL;
    VkPipelineStageFlags2 s = 0;
    if (w & (W_ATT | W_SMALL)) s |= ST_FRAG;
    if (w & W_GEOM) s |= ST_GEOM;
    if (w & W_XFER) s |= ST_XFER;
    return s;
}
static cb_t* cb_of(VkCommandBuffer c) { return cfg.narrow ? (cb_t*)map_get(&m_cmd, (uint64_t)c) : NULL; }

static void emit(VkCommandBuffer c, uint32_t n, const VkMemoryBarrier2* b) {
    if (!n) return;
    VkDependencyInfo d = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = n, .pMemoryBarriers = b};
    r_CmdPipelineBarrier2(c, &d);
    if (cfg.stats) atomic_fetch_add_explicit(&st.out, 1, memory_order_relaxed);
}
#define MB(s, d) (VkMemoryBarrier2){VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, (s), ACC_RW, (d), ACC_RW}

static void before_pass(VkCommandBuffer c, cb_t* s) {
    if (!s) return;
    VkMemoryBarrier2 b[2]; uint32_t n = 0;
    // Vertex work needs earlier copies and small render targets. It never reads large attachments, and read-after-read needs nothing.
    uint8_t g = s->pend[D_GEOM] & (W_XFER | W_SMALL | W_OTHER);
    if (cfg.broken) g = 0;
    if (g) b[n++] = MB(src_stages(g), ST_GEOM);
    if (s->pend[D_FRAG]) b[n++] = MB(src_stages(s->pend[D_FRAG]), ST_FRAG);
    emit(c, n, b);
    s->pend[D_GEOM] = s->pend[D_FRAG] = 0;
}
static void xfer_barrier(VkCommandBuffer c, cb_t* s) {
    uint8_t p = s->pend[D_XFER];
    if (!p) return;
    VkMemoryBarrier2 b = MB(src_stages(p), ST_XFER); emit(c, 1, &b); s->pend[D_XFER] = 0;
    if (p & (W_XFER | W_OTHER)) { s->nr = 0; s->xany = false; }   // everything in the list is ordered before what follows
}
static void before_xfer(VkCommandBuffer c, cb_t* s) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.copies, 1, memory_order_relaxed);
    if (!s) return;
    if (cfg.broken) s->pend[D_XFER] = 0;
    xfer_barrier(c, s);
    s->seen |= W_XFER; s->xany = true;
}
static bool overlaps(const cb_t* s, uint64_t buf, uint64_t lo, uint64_t hi, bool write) {
    for (int k = s->nr - 1; k >= 0; k--) if (s->r[k].buf == buf && lo < s->r[k].hi && s->r[k].lo < hi && (write || s->r[k].write)) return true;
    return false;
}
static void touch(cb_t* s, uint64_t buf, uint64_t lo, uint64_t hi, bool write) {
    for (int k = s->nr - 1; k >= 0 && k >= s->nr - 4; k--)   // staging memory is handed out front to back: grow the last range
        if (s->r[k].buf == buf && s->r[k].write == write && lo >= s->r[k].hi && lo - s->r[k].hi <= 256) { s->r[k].hi = hi; return; }
    if (s->nr == sizeof s->r / sizeof *s->r) { s->xany = true; return; }
    s->r[s->nr].buf = buf; s->r[s->nr].lo = lo; s->r[s->nr].hi = hi; s->r[s->nr++].write = write;
}
// The game puts a full barrier after every single copy, so the copies of a frame run one after another. Order only matters
// between copies that share bytes. New terrain arrives as many small copies into different places.
static void before_copy(VkCommandBuffer c, cb_t* s, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* r) {
    if (cfg.stats) {
        atomic_fetch_add_explicit(&st.copies, 1, memory_order_relaxed);
        for (uint32_t k = 0; k < n; k++) atomic_fetch_add_explicit(&st.bytes, r[k].size, memory_order_relaxed);
    }
    if (!s) return;
    if (cfg.broken) s->pend[D_XFER] = 0;
    if (s->pend[D_XFER]) {
        bool wait = !cfg.copies || s->pend[D_XFER] != W_XFER || s->xany;
        for (uint32_t k = 0; k < n && !wait; k++)
            wait = overlaps(s, (uint64_t)src, r[k].srcOffset, r[k].srcOffset + r[k].size, false) || overlaps(s, (uint64_t)dst, r[k].dstOffset, r[k].dstOffset + r[k].size, true);
        if (wait) xfer_barrier(c, s);   // otherwise the barrier stays owed to the next transfer that needs it
    }
    for (uint32_t k = 0; k < n; k++) {
        touch(s, (uint64_t)src, r[k].srcOffset, r[k].srcOffset + r[k].size, false);
        touch(s, (uint64_t)dst, r[k].dstOffset, r[k].dstOffset + r[k].size, true);
    }
    s->seen |= W_XFER;
}
// Before anything that is not modelled, and at the end of a command buffer: release everything still owed.
static void flush(VkCommandBuffer c, cb_t* s) {
    if (!s) return;
    uint8_t all = s->pend[D_GEOM] | s->pend[D_FRAG] | s->pend[D_XFER];
    VkMemoryBarrier2 b[2]; uint32_t n = 0;
    uint8_t g = s->pend[D_GEOM] & (W_XFER | W_SMALL | W_OTHER);
    if (g) b[n++] = MB(src_stages(g), ST_GEOM);
    if (all) b[n++] = MB(src_stages(all), ST_FRAG | ST_XFER | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    emit(c, n, b);
    if (all & (W_XFER | W_OTHER)) { s->nr = 0; s->xany = false; }
    memset(s->pend, 0, sizeof s->pend);
}
static void unmodelled(VkCommandBuffer c, cb_t* s) { if (s) { flush(c, s); s->seen |= W_OTHER; } }

static bool is_full_barrier(const VkDependencyInfo* d) {
    if (d->pNext || d->memoryBarrierCount != 1 || d->bufferMemoryBarrierCount || d->imageMemoryBarrierCount) return false;
    const VkMemoryBarrier2* m = d->pMemoryBarriers;
    return !m->pNext && (m->srcStageMask & ST_ALL) && (m->dstStageMask & ST_ALL);
}

static VKAPI_ATTR void VKAPI_CALL h_CmdPipelineBarrier2(VkCommandBuffer c, const VkDependencyInfo* d) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.in, 1, memory_order_relaxed);
    cb_t* s = cb_of(c);
    if (s && is_full_barrier(d)) {
        if (atomic_load_explicit(&g_strict, memory_order_relaxed)) {
            r_CmdPipelineBarrier2(c, d);
            memset(s, 0, sizeof *s);
            return;
        }
        for (int i = 0; i < D_COUNT; i++) s->pend[i] |= s->seen;   // emitted lazily, once the consumer is known
        s->seen = 0;
        return;
    }
    if (s && d->imageMemoryBarrierCount == 1 && !d->bufferMemoryBarrierCount && (map_get(&m_image, (uint64_t)d->pImageMemoryBarriers->image) & IMG_SWAP)
          && !(d->pImageMemoryBarriers->srcStageMask & ~ST_XFER)) {
        // Swapchain transition around the final blit. The acquire wait now happens at the transfer stage, so the first
        // transition (source stage NONE) has to start from there.
        VkImageMemoryBarrier2 ib = *d->pImageMemoryBarriers; VkDependencyInfo di = *d; di.pImageMemoryBarriers = &ib;
        ib.srcStageMask |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        before_xfer(c, s);
        r_CmdPipelineBarrier2(c, &di);
        return;
    }
    if (s) unmodelled(c, s);
    r_CmdPipelineBarrier2(c, d);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags f,
        uint32_t mn, const VkMemoryBarrier* m, uint32_t bn, const VkBufferMemoryBarrier* bb, uint32_t in, const VkImageMemoryBarrier* ib) {
    unmodelled(c, cb_of(c));
    r_CmdPipelineBarrier(c, a, b, f, mn, m, bn, bb, in, ib);
}

static void pass_begin(VkCommandBuffer c, bool small) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.passes, 1, memory_order_relaxed);
    cb_t* s = cb_of(c);
    if (!s) return;
    before_pass(c, s);
    s->rp_kind = small ? W_SMALL : W_ATT;
}
static void pass_end(VkCommandBuffer c) { cb_t* s = cb_of(c); if (s) s->seen |= s->rp_kind | W_GEOM; }
static bool fb_small(const VkRenderPassBeginInfo* i) {
    // Unknown and imageless framebuffers count as small, which is the conservative choice.
    return !i->framebuffer || !(map_get(&m_fb, (uint64_t)i->framebuffer) & IMG_KNOWN) || (map_get(&m_fb, (uint64_t)i->framebuffer) & IMG_SMALL);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRenderPass2(VkCommandBuffer c, const VkRenderPassBeginInfo* i, const VkSubpassBeginInfo* b) { pass_begin(c, fb_small(i)); r_CmdBeginRenderPass2(c, i, b); }
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRenderPass(VkCommandBuffer c, const VkRenderPassBeginInfo* i, VkSubpassContents b) { pass_begin(c, fb_small(i)); r_CmdBeginRenderPass(c, i, b); }
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRenderPass2(VkCommandBuffer c, const VkSubpassEndInfo* e) { r_CmdEndRenderPass2(c, e); pass_end(c); }
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRenderPass(VkCommandBuffer c) { r_CmdEndRenderPass(c); pass_end(c); }
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRendering(VkCommandBuffer c, const VkRenderingInfo* i) {
    pass_begin(c, i->renderArea.extent.width <= 256 || i->renderArea.extent.height <= 256);
    r_CmdBeginRendering(c, i);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRendering(VkCommandBuffer c) { r_CmdEndRendering(c); pass_end(c); }

#define XFER(name, params, args) static VKAPI_ATTR void VKAPI_CALL h_##name params { before_xfer(c, cb_of(c)); r_##name args; }
XFER(CmdCopyImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageCopy* r), (c, a, al, b, bl, n, r))
XFER(CmdBlitImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageBlit* r, VkFilter f), (c, a, al, b, bl, n, r, f))
XFER(CmdCopyBufferToImage, (VkCommandBuffer c, VkBuffer a, VkImage b, VkImageLayout bl, uint32_t n, const VkBufferImageCopy* r), (c, a, b, bl, n, r))
XFER(CmdCopyImageToBuffer, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkBuffer b, uint32_t n, const VkBufferImageCopy* r), (c, a, al, b, n, r))
XFER(CmdClearColorImage, (VkCommandBuffer c, VkImage a, VkImageLayout l, const VkClearColorValue* v, uint32_t n, const VkImageSubresourceRange* r), (c, a, l, v, n, r))
XFER(CmdClearDepthStencilImage, (VkCommandBuffer c, VkImage a, VkImageLayout l, const VkClearDepthStencilValue* v, uint32_t n, const VkImageSubresourceRange* r), (c, a, l, v, n, r))
XFER(CmdResolveImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageResolve* r), (c, a, al, b, bl, n, r))
XFER(CmdCopyImage2, (VkCommandBuffer c, const VkCopyImageInfo2* i), (c, i))
XFER(CmdBlitImage2, (VkCommandBuffer c, const VkBlitImageInfo2* i), (c, i))
XFER(CmdCopyBufferToImage2, (VkCommandBuffer c, const VkCopyBufferToImageInfo2* i), (c, i))
XFER(CmdCopyImageToBuffer2, (VkCommandBuffer c, const VkCopyImageToBufferInfo2* i), (c, i))
XFER(CmdResolveImage2, (VkCommandBuffer c, const VkResolveImageInfo2* i), (c, i))
XFER(CmdCopyQueryPoolResults, (VkCommandBuffer c, VkQueryPool q, uint32_t f, uint32_t n, VkBuffer b, VkDeviceSize o, VkDeviceSize s, VkQueryResultFlags fl), (c, q, f, n, b, o, s, fl))

static VKAPI_ATTR void VKAPI_CALL h_CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { go_strict("compute"); unmodelled(c, cb_of(c)); r_CmdDispatch(c, x, y, z); }
static VKAPI_ATTR void VKAPI_CALL h_CmdDispatchIndirect(VkCommandBuffer c, VkBuffer b, VkDeviceSize o) { go_strict("compute"); unmodelled(c, cb_of(c)); r_CmdDispatchIndirect(c, b, o); }
static VKAPI_ATTR void VKAPI_CALL h_CmdExecuteCommands(VkCommandBuffer c, uint32_t n, const VkCommandBuffer* p) { unmodelled(c, cb_of(c)); r_CmdExecuteCommands(c, n, p); }
static VKAPI_ATTR void VKAPI_CALL h_CmdSetEvent2(VkCommandBuffer c, VkEvent e, const VkDependencyInfo* d) { unmodelled(c, cb_of(c)); r_CmdSetEvent2(c, e, d); }
static VKAPI_ATTR void VKAPI_CALL h_CmdWaitEvents2(VkCommandBuffer c, uint32_t n, const VkEvent* e, const VkDependencyInfo* d) { unmodelled(c, cb_of(c)); r_CmdWaitEvents2(c, n, e, d); }

static VKAPI_ATTR VkResult VKAPI_CALL h_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* i, VkCommandBuffer* out) {
    VkResult r = r_AllocateCommandBuffers(d, i, out);
    if (r == VK_SUCCESS && cfg.narrow) for (uint32_t k = 0; k < i->commandBufferCount; k++) {
        cb_t* s = (cb_t*)map_get(&m_cmd, (uint64_t)out[k]);
        if (s) { memset(s, 0, sizeof *s); continue; }
        s = calloc(1, sizeof *s);
        if (s && !map_put(&m_cmd, (uint64_t)out[k], (uint64_t)s)) free(s);   // out of memory: this buffer is passed through untouched
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_BeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo* i) {
    cb_t* s = cb_of(c); if (s) memset(s, 0, sizeof *s);
    return r_BeginCommandBuffer(c, i);
}
static VKAPI_ATTR VkResult VKAPI_CALL h_EndCommandBuffer(VkCommandBuffer c) { flush(c, cb_of(c)); return r_EndCommandBuffer(c); }

// The acquire semaphore is waited on at ALL_COMMANDS, which holds back the whole next frame until the compositor returns a
// buffer. If swapchain images are only ever copied to, only transfers have to wait.
#define STYPE_NATIVE_BUFFER ((VkStructureType)1000010000)
static atomic_bool g_swap_draws;
static PFN_vkVoidFunction r_AcquireImageANDROID;
static VKAPI_ATTR VkResult VKAPI_CALL h_AcquireImageANDROID(VkDevice d, VkImage i, int fd, VkSemaphore s, VkFence f) {
    if (s) map_put(&m_acquire, (uint64_t)s, 1);
    return ((VkResult (VKAPI_PTR*)(VkDevice, VkImage, int, VkSemaphore, VkFence))r_AcquireImageANDROID)(d, i, fd, s, f);
}
static VKAPI_ATTR void VKAPI_CALL h_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) { map_del(&m_acquire, (uint64_t)s); r_DestroySemaphore(d, s, a); }

// A layout's texel buffer binding and the storage buffer binding that mirrors it; never 0.
#define MIRROR(from, to) ((uint64_t)1 << 63 | (uint64_t)(to) << 16 | (from))
#define MIRROR_FROM(m) ((uint32_t)((m) & 0xffff))
#define MIRROR_TO(m) ((uint32_t)((m) >> 16 & 0xffff))

// Which render targets are small enough that a vertex shader plausibly samples them?
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateImage(VkDevice d, const VkImageCreateInfo* i, const VkAllocationCallbacks* a, VkImage* out) {
    if (i->usage & VK_IMAGE_USAGE_STORAGE_BIT) go_strict("storage image");
    VkResult r = r_CreateImage(d, i, a, out);
    for (const VkBaseInStructure* p = i->pNext; r == VK_SUCCESS && p; p = p->pNext) if (p->sType == STYPE_NATIVE_BUFFER) {
        if (i->usage & ~(VkImageUsageFlags)(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) atomic_store(&g_swap_draws, true);
        map_put(&m_image, (uint64_t)*out, IMG_SWAP); return r;
    }
    if (r == VK_SUCCESS && (i->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
        map_put(&m_image, (uint64_t)*out, IMG_KNOWN | (i->extent.width <= 256 || i->extent.height <= 256 ? IMG_SMALL : 0));
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks* a) { map_del(&m_image, (uint64_t)i); r_DestroyImage(d, i, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateImageView(VkDevice d, const VkImageViewCreateInfo* i, const VkAllocationCallbacks* a, VkImageView* out) {
    VkResult r = r_CreateImageView(d, i, a, out);
    uint64_t k = map_get(&m_image, (uint64_t)i->image);
    if (r == VK_SUCCESS && k) map_put(&m_view, (uint64_t)*out, k);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks* a) { map_del(&m_view, (uint64_t)v); r_DestroyImageView(d, v, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo* i, const VkAllocationCallbacks* a, VkFramebuffer* out) {
    VkResult r = r_CreateFramebuffer(d, i, a, out);
    if (r != VK_SUCCESS || (i->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)) return r;
    uint64_t k = IMG_KNOWN;
    for (uint32_t n = 0; n < i->attachmentCount; n++) {
        uint64_t v = map_get(&m_view, (uint64_t)i->pAttachments[n]);
        if (!(v & IMG_KNOWN) || (v & IMG_SMALL)) k |= IMG_SMALL;
    }
    map_put(&m_fb, (uint64_t)*out, k);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyFramebuffer(VkDevice d, VkFramebuffer f, const VkAllocationCallbacks* a) { map_del(&m_fb, (uint64_t)f); r_DestroyFramebuffer(d, f, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* i, const VkAllocationCallbacks* a, VkDescriptorSetLayout* out) {
    for (uint32_t k = 0; k < i->bindingCount; k++) switch (i->pBindings[k].descriptorType) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: go_strict("storage descriptor"); break;
        default: break;
    }
    // Every layout with a vertex-stage texel buffer gets a storage buffer binding after its last one (pull.h).
    const VkDescriptorSetLayoutBinding* t = NULL; uint32_t top = 0;
    for (uint32_t k = 0; k < i->bindingCount; k++) {
        const VkDescriptorSetLayoutBinding* b = &i->pBindings[k];
        if (b->binding > top) top = b->binding;
        if (!t && b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && b->descriptorCount == 1 && (b->stageFlags & VK_SHADER_STAGE_VERTEX_BIT)) t = b;
    }
    if (!cfg.pull || !t || i->pNext || i->flags || top > 1000) return r_CreateDescriptorSetLayout(d, i, a, out);
    VkDescriptorSetLayoutBinding* b = malloc((i->bindingCount + 1) * sizeof *b);
    if (!b) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memcpy(b, i->pBindings, i->bindingCount * sizeof *b);
    b[i->bindingCount] = (VkDescriptorSetLayoutBinding){top + 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo ci = *i; ci.bindingCount++; ci.pBindings = b;
    VkResult r = r_CreateDescriptorSetLayout(d, &ci, a, out);
    if (r == VK_SUCCESS) map_put(&m_dsl, (uint64_t)*out, MIRROR(t->binding, top + 1));
    free(b);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* a) { map_del(&m_dsl, (uint64_t)l); r_DestroyDescriptorSetLayout(d, l, a); }

// ---------------------------------------------------------------- terrain vertex fetch: resource side
static VKAPI_ATTR VkResult VKAPI_CALL h_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* i, const VkAllocationCallbacks* a, VkPipelineLayout* out) {
    VkResult r = r_CreatePipelineLayout(d, i, a, out);
    uint64_t v[3] = {0}; bool any = false;   // mirrors of sets 0..2; the game uses one set
    for (uint32_t k = 0; r == VK_SUCCESS && k < i->setLayoutCount && k < 3; k++) any |= (v[k] = map_get(&m_dsl, (uint64_t)i->pSetLayouts[k])) != 0;
    if (any) map_put3(&m_layout, (uint64_t)*out, v[0], v[1], v[2]);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks* a) { map_del(&m_layout, (uint64_t)l); r_DestroyPipelineLayout(d, l, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo* i, const VkAllocationCallbacks* a, VkDescriptorPool* out) {
    uint32_t n = 0;
    for (uint32_t k = 0; k < i->poolSizeCount; k++) if (i->pPoolSizes[k].type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) n += i->pPoolSizes[k].descriptorCount;
    VkDescriptorPoolSize* s = n ? malloc((i->poolSizeCount + 1) * sizeof *s) : NULL;
    if (!s) return r_CreateDescriptorPool(d, i, a, out);
    memcpy(s, i->pPoolSizes, i->poolSizeCount * sizeof *s);
    s[i->poolSizeCount] = (VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n};
    VkDescriptorPoolCreateInfo ci = *i; ci.poolSizeCount++; ci.pPoolSizes = s;
    VkResult r = r_CreateDescriptorPool(d, &ci, a, out);
    free(s);
    return r;
}
static _Thread_local hot_t hot_dsl[HOT], hot_ren[HOT];
static VKAPI_ATTR VkResult VKAPI_CALL h_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* i, VkDescriptorSet* out) {
    VkResult r = r_AllocateDescriptorSets(d, i, out);
    // Sets without a texel buffer are not recorded: they never see a texel buffer write, so a stale entry cannot be used.
    for (uint32_t k = 0; r == VK_SUCCESS && k < i->descriptorSetCount; k++) { uint64_t m = map_hot(&m_dsl, hot_dsl, (uint64_t)i->pSetLayouts[k]); if (m) map_put(&m_set, (uint64_t)out[k], m); }
    return r;
}
static map_t m_ren;
static inline bool ren_descriptor(VkDescriptorBufferInfo* b, hot_t* cache);
static VKAPI_ATTR void VKAPI_CALL h_UpdateDescriptorSets(VkDevice d, uint32_t n, const VkWriteDescriptorSet* w, uint32_t cn, const VkCopyDescriptorSet* cp) {
    enum { MAXD = 24, MAXI = 48 };
    if (n > MAXD) { h_UpdateDescriptorSets(d, MAXD, w, 0, NULL); h_UpdateDescriptorSets(d, n - MAXD, w + MAXD, cn, cp); return; }
    VkWriteDescriptorSet nw[MAXD * 2]; VkDescriptorBufferInfo nb[MAXI]; uint32_t used = 0, total = n; bool changed = false; hot_t* cache = hot_ren;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t m = w[k].descriptorCount;
        if (w[k].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || w[k].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
            bool any = false;
            for (uint32_t j = 0; j < m; j++) any |= map_hot(&m_ren, cache, (uint64_t)w[k].pBufferInfo[j].buffer) != 0;
            if (!any || m > MAXI - used) continue;
            any = false;
            for (uint32_t j = 0; j < m; j++) { nb[used + j] = w[k].pBufferInfo[j]; any |= ren_descriptor(&nb[used + j], cache); }
            if (!any) continue;
            if (!changed) { memcpy(nw, w, n * sizeof *w); changed = true; }
            nw[k].pBufferInfo = nb + used; used += m;
        } else if (w[k].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && m == 1 && used < MAXI) {
            uint64_t t = map_get(&m_set, (uint64_t)w[k].dstSet), v[3];
            if (!t || MIRROR_FROM(t) != w[k].dstBinding || !map_get3(&m_bview, (uint64_t)*w[k].pTexelBufferView, v)) continue;
            if (!changed) { memcpy(nw, w, n * sizeof *w); changed = true; }
            nb[used] = (VkDescriptorBufferInfo){(VkBuffer)v[0], v[1], v[2]};
            nw[total++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = w[k].dstSet, .dstBinding = MIRROR_TO(t), .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nb[used++]};
        }
    }
    r_UpdateDescriptorSets(d, total, changed ? nw : w, cn, cp);
}
static void ren_track(VkBuffer b, const VkBufferCreateInfo* i);
static VkBufferCreateInfo pull_buffer(const VkBufferCreateInfo* i) {
    VkBufferCreateInfo c = *i;
    if (cfg.pull && (c.usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT)) c.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    return c;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateBuffer(VkDevice d, const VkBufferCreateInfo* i, const VkAllocationCallbacks* a, VkBuffer* out) { 
    VkBufferCreateInfo c = pull_buffer(i); VkResult r = r_CreateBuffer(d, &c, a, out);
    if (r == VK_SUCCESS) ren_track(*out, &c);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_GetDeviceBufferMemoryRequirements(VkDevice d, const VkDeviceBufferMemoryRequirements* i, VkMemoryRequirements2* m) {
    VkBufferCreateInfo c = pull_buffer(i->pCreateInfo); VkDeviceBufferMemoryRequirements x = *i; x.pCreateInfo = &c; r_GetDeviceBufferMemoryRequirements(d, &x, m);
}
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* i, const VkAllocationCallbacks* a, VkBufferView* out) {
    VkResult r = r_CreateBufferView(d, i, a, out);
    if (r == VK_SUCCESS && i->format == VK_FORMAT_R32G32B32A32_UINT) map_put3(&m_bview, (uint64_t)*out, (uint64_t)i->buffer, i->offset, i->range);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyBufferView(VkDevice d, VkBufferView v, const VkAllocationCallbacks* a) { map_del(&m_bview, (uint64_t)v); r_DestroyBufferView(d, v, a); }

// ---------------------------------------------------------------- menu background blur
// The blur behind menus is six full-screen passes of post/box_blur at full resolution. This GPU can shade blocks of 2x2
// pixels at once, which cuts the six passes from 10.4 to 3.4 ms; the average difference in a blurred picture is below 1/255.
// Only that shader is touched, recognised by the names in it. entity_outline_box_blur is another shader and stays sharp.
static map_t m_blur = MAP;
static bool have_rate;   // the device was created with pipelineFragmentShadingRate
static bool is_menu_blur(const uint32_t* w, size_t n) {
    bool config = false, radius = false;
    for (size_t i = 5; i < n && w[i] >> 16 && i + (w[i] >> 16) <= n && (w[i] & 0xffff) != OpFunction; i += w[i] >> 16) {
        if ((w[i] & 0xffff) != OpName || w[i] >> 16 < 3) continue;
        size_t max = ((w[i] >> 16) - 2) * 4; const char* s = (const char*)(w + i + 2);
        config |= max > 10 && !strncmp(s, "BlurConfig", max); radius |= max > 12 && !strncmp(s, "actualRadius", max);
    }
    return config && radius;
}
static const VkPipelineFragmentShadingRateStateCreateInfoKHR rate_2x2 = {VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR, NULL, {2, 2},
    {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR}};

// ---------------------------------------------------------------- terrain vertex fetch: shader side
typedef struct { pull_t p; size_t n; uint32_t code[]; } mod_t;
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* i, const VkAllocationCallbacks* a, VkShaderModule* out) {
    VkShaderModuleCreateInfo ci = *i; size_t n; pull_t p;
    uint32_t* code = cfg.rgss ? rgss_rewrite(i->pCode, i->codeSize / 4, &n) : NULL;
    if (code) {
        ci.pCode = code; ci.codeSize = n * 4;
        static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("RGSS filtering: zero-weight samples skipped");
    }
    VkResult r = r_CreateShaderModule(d, &ci, a, out);
    if (code) { free(code); if (r != VK_SUCCESS) r = r_CreateShaderModule(d, i, a, out); return r; }   // a fragment shader: nothing below applies
    if (r == VK_SUCCESS && have_rate && is_menu_blur(i->pCode, i->codeSize / 4)) { map_put(&m_blur, (uint64_t)*out, 1); return r; }
    if (r == VK_SUCCESS && cfg.pull && pull_scan(i->pCode, i->codeSize / 4, &p)) {
        mod_t* m = malloc(sizeof *m + i->codeSize);
        if (m) { m->p = p; m->n = i->codeSize / 4; memcpy(m->code, i->pCode, i->codeSize); if (!map_put(&m_module, (uint64_t)*out, (uint64_t)m)) free(m); }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyShaderModule(VkDevice d, VkShaderModule s, const VkAllocationCallbacks* a) { map_del(&m_blur, (uint64_t)s); free((void*)map_del(&m_module, (uint64_t)s)); r_DestroyShaderModule(d, s, a); }
static VkShaderModule pull_module(VkDevice d, VkShaderModule s, VkPipelineLayout l) {   // VK_NULL_HANDLE: keep the original shader
    mod_t* m = (mod_t*)map_get(&m_module, (uint64_t)s); uint64_t v[3]; VkShaderModule out = VK_NULL_HANDLE;
    if (!m || m->p.set > 2 || !map_get3(&m_layout, (uint64_t)l, v) || !v[m->p.set] || MIRROR_FROM(v[m->p.set]) != m->p.binding) return out;
    VkShaderModuleCreateInfo i = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; size_t n;
    uint32_t* code = pull_rewrite(m->code, m->n, &m->p, MIRROR_TO(v[m->p.set]), &n);
    if (!code) return out;
    i.codeSize = n * 4; i.pCode = code;
    if (r_CreateShaderModule(d, &i, NULL, &out) != VK_SUCCESS) out = VK_NULL_HANDLE;
    const char* dump = getenv("DUCHAMPVK_DUMP"); if (dump) { FILE* f = fopen(dump, "wb"); if (f) { fwrite(code, 4, n, f); fclose(f); } }
    free(code);
    static atomic_bool said; if (out && !atomic_exchange(&said, true)) LOG("terrain vertex fetch: storage buffer (%u fetches rewritten)", m->p.fetches);
    return out;
}

// ---------------------------------------------------------------- persistent pipeline cache
static VkDevice pc_dev;
static VkPipelineCache pc;
static char pc_path[512];
static atomic_uint pc_dirty;
static pthread_mutex_t pc_lock = PTHREAD_MUTEX_INITIALIZER;
struct pc_head { char magic[8]; uint64_t size, sum; };

static uint64_t fnv(const uint8_t* p, size_t n) { uint64_t h = 0xcbf29ce484222325ull; for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull; return h; }
static void pc_save(void) {   // pc_lock held
    size_t n = 0;
    if (!pc || !pc_path[0] || r_GetPipelineCacheData(pc_dev, pc, &n, NULL) != VK_SUCCESS || !n) return;
    uint8_t* b = malloc(n);
    if (!b) return;
    if (r_GetPipelineCacheData(pc_dev, pc, &n, b) == VK_SUCCESS) {
        char tmp[544]; snprintf(tmp, sizeof tmp, "%s.%d", pc_path, getpid());
        struct pc_head h = {{'D', 'U', 'V', 'K', 'P', 'C', '0', '1'}, n, fnv(b, n)};
        int fd = open(tmp, O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
        if (fd >= 0) {
            bool ok = write(fd, &h, sizeof h) == (ssize_t)sizeof h && write(fd, b, n) == (ssize_t)n;
            close(fd);
            if (!ok || rename(tmp, pc_path)) unlink(tmp);
        }
    }
    free(b);
}
static void* pc_thread(void* x) {   // Android may kill the game at any time, so save shortly after new pipelines settle
    (void)x;
    unsigned last = 0;
    for (;;) {
        sleep(4);
        pthread_mutex_lock(&pc_lock);
        if (!pc) { pthread_mutex_unlock(&pc_lock); return NULL; }
        unsigned now = atomic_load(&pc_dirty);
        if (now && now == last) { atomic_fetch_sub(&pc_dirty, now); pc_save(); now = 0; }
        last = now;
        pthread_mutex_unlock(&pc_lock);
    }
}
static void pc_open(VkDevice d, const uint8_t uuid[VK_UUID_SIZE]) {
    if (!cfg.cache || pc) return;
    const char* dir = getenv("DUCHAMPVK_CACHE_DIR"); if (!dir) dir = getenv("TMPDIR"); if (!dir) return;
    int n = snprintf(pc_path, sizeof pc_path - 48, "%s/duchampvk-", dir);
    for (int i = 0; i < VK_UUID_SIZE; i++) n += snprintf(pc_path + n, sizeof pc_path - n, "%02x", uuid[i]);
    snprintf(pc_path + n, sizeof pc_path - n, ".bin");
    uint8_t* b = NULL; struct pc_head h = {0};
    int fd = open(pc_path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        struct stat s;
        bool ok = !fstat(fd, &s) && read(fd, &h, sizeof h) == (ssize_t)sizeof h && !memcmp(h.magic, "DUVKPC01", 8)
               && h.size == (uint64_t)s.st_size - sizeof h && (b = malloc(h.size)) && read(fd, b, h.size) == (ssize_t)h.size && fnv(b, h.size) == h.sum;
        if (!ok) { free(b); b = NULL; }
        close(fd);
    }
    VkPipelineCacheCreateInfo i = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .initialDataSize = b ? h.size : 0, .pInitialData = b};
    if (r_CreatePipelineCache(d, &i, NULL, &pc) != VK_SUCCESS) { i.initialDataSize = 0; if (r_CreatePipelineCache(d, &i, NULL, &pc) != VK_SUCCESS) pc = VK_NULL_HANDLE; }
    LOG("pipeline cache: %s, %llu bytes", b ? "loaded" : "new", (unsigned long long)(b ? h.size : 0));
    free(b);
    pc_dev = d;
    pthread_t t; if (pc && !pthread_create(&t, NULL, pc_thread, NULL)) pthread_detach(t);
}

// ---------------------------------------------------------------- pipelines: drop divisor state, attach the cache
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateGraphicsPipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkGraphicsPipelineCreateInfo* in, const VkAllocationCallbacks* a, VkPipeline* out) {
    enum { MAXS = 5 };
    struct { VkPipelineVertexInputStateCreateInfo vi; VkPipelineShaderStageCreateInfo st[MAXS]; VkShaderModule tmp; VkPipelineFragmentShadingRateStateCreateInfoKHR rate; }* x = calloc(n, sizeof *x);
    VkGraphicsPipelineCreateInfo* ci = malloc(n * sizeof *ci);
    if (!x || !ci) { free(x); free(ci); return VK_ERROR_OUT_OF_HOST_MEMORY; }
    memcpy(ci, in, n * sizeof *ci);
    for (uint32_t i = 0; i < n; i++) {
        const VkBaseInStructure* p = in[i].pVertexInputState ? in[i].pVertexInputState->pNext : NULL;
        if (fake_divisor && p && p->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO) {
            // Unlink the divisor struct. It is the only one the game chains here; anything after it is kept.
            const VkPipelineVertexInputDivisorStateCreateInfo* q = (const void*)p;
            for (uint32_t k = 0; k < q->vertexBindingDivisorCount; k++)
                if (q->pVertexBindingDivisors[k].divisor != 1) LOG("unsupported vertex divisor %u: instanced geometry will be wrong", q->pVertexBindingDivisors[k].divisor);
            x[i].vi = *in[i].pVertexInputState; x[i].vi.pNext = q->pNext; ci[i].pVertexInputState = &x[i].vi;
        }
        for (uint32_t k = 0; have_rate && k < in[i].stageCount; k++) {
            if (in[i].pStages[k].stage != VK_SHADER_STAGE_FRAGMENT_BIT || !in[i].pStages[k].module || !map_get(&m_blur, (uint64_t)in[i].pStages[k].module)) continue;
            x[i].rate = rate_2x2; x[i].rate.pNext = in[i].pNext; ci[i].pNext = &x[i].rate;
            static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("menu blur: shaded in blocks of 2x2 pixels");
        }
        for (uint32_t k = 0; cfg.pull && k < in[i].stageCount && in[i].stageCount <= MAXS; k++) {
            if (in[i].pStages[k].stage != VK_SHADER_STAGE_VERTEX_BIT || !in[i].pStages[k].module || !(x[i].tmp = pull_module(d, in[i].pStages[k].module, in[i].layout))) continue;
            memcpy(x[i].st, in[i].pStages, in[i].stageCount * sizeof x[i].st[0]); x[i].st[k].module = x[i].tmp; ci[i].pStages = x[i].st;
            break;
        }
    }
    bool ours = !c && pc && d == pc_dev;
    VkResult r = r_CreateGraphicsPipelines(d, ours ? pc : c, n, ci, a, out);
    if (ours) atomic_fetch_add(&pc_dirty, 1);
    if (cfg.stats) atomic_fetch_add(&st.pipelines, n);
    for (uint32_t i = 0; i < n; i++) if (x[i].tmp) r_DestroyShaderModule(d, x[i].tmp, NULL);
    free(x); free(ci);
    return r;
}

// ---------------------------------------------------------------- uniform buffer renaming
// The game overwrites small uniform buffers (camera, projection, lighting) with vkCmdCopyBuffer at the start of every
// frame and between passes. On the GPU that means: wait for every shader that may read the old data, copy, and hold back
// the next pass. Instead, each write gets a fresh slot in our own mapped memory and descriptors written afterwards point
// there. The game writes new descriptors for every pass, after the copies that precede it, so recording order is right.
//
// Eligible: at most REN_MAX bytes and usage exactly UNIFORM_BUFFER | TRANSFER_DST, so descriptors are the only way to read
// it. A copy whose source memory we cannot see sends the buffer back to the normal path for good.
enum { REN_MAX = 1024, REN_CLASSES = 5, REN_ARENA = 1 << 20 };   // slot sizes 64 << 0..4
typedef struct slot { struct slot* next; VkBuffer buf; uint32_t off; uint8_t cls; uint8_t* ptr; uint64_t free_at; } slot_t;
typedef struct { uint32_t size; bool off; _Atomic(slot_t*) cur; uint8_t data[]; } ren_t;   // data: CPU copy of the contents
static map_t m_ren = MAP;
static pthread_mutex_t ren_lock = PTHREAD_MUTEX_INITIALIZER;
static struct { slot_t *head[REN_CLASSES], *tail[REN_CLASSES]; VkBuffer buf; uint8_t* ptr; uint32_t used; uint32_t memtype; VkSemaphore done; uint64_t submitted, completed; VkQueue queue; bool on; } ren;

static bool ren_arena(VkDevice d) {   // new block of mapped, coherent memory; old blocks stay alive with their slots
    VkBuffer b; VkDeviceMemory m; void* p;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = REN_ARENA, .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
    if (r_CreateBuffer(d, &bi, NULL, &b) != VK_SUCCESS) return false;
    VkMemoryRequirements q; r_GetBufferMemoryRequirements(d, b, &q);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = ren.memtype};
    if (!(q.memoryTypeBits >> ren.memtype & 1) || r_AllocateMemory(d, &ai, NULL, &m) != VK_SUCCESS) { r_DestroyBuffer(d, b, NULL); return false; }
    if (r_BindBufferMemory(d, b, m, 0) != VK_SUCCESS || r_MapMemory(d, m, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) { r_DestroyBuffer(d, b, NULL); r_FreeMemory(d, m, NULL); return false; }
    ren.buf = b; ren.ptr = p; ren.used = 0;
    return true;
}
static void ren_retire(slot_t* s) {   // lock held; reusable once the submission after the one being recorded has finished
    s->free_at = cfg.broken ? 0 : ren.submitted + 2; s->next = NULL;
    if (ren.tail[s->cls]) ren.tail[s->cls]->next = s; else ren.head[s->cls] = s;
    ren.tail[s->cls] = s;
}
static slot_t* ren_slot(VkDevice d, uint32_t size) {   // lock held
    uint8_t c = 0; while ((64u << c) < size) c++;
    slot_t* s = ren.head[c];
    if (s && s->free_at > ren.completed) r_GetSemaphoreCounterValue(d, ren.done, &ren.completed);
    if (s && s->free_at <= ren.completed) { if (!(ren.head[c] = s->next)) ren.tail[c] = NULL; return s; }
    if ((!ren.buf || ren.used + (64u << c) > REN_ARENA) && !ren_arena(d)) return NULL;
    if (!(s = malloc(sizeof *s))) return NULL;
    *s = (slot_t){.buf = ren.buf, .off = ren.used, .cls = c, .ptr = ren.ptr + ren.used};
    ren.used += 64u << c;
    return s;
}
static VkDevice ren_dev;
static void ren_open(VkDevice d, VkPhysicalDevice p, const VkDeviceCreateInfo* ci) {
    bool timeline = false;
    for (const VkBaseInStructure* s = ci->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) timeline |= ((const VkPhysicalDeviceVulkan12Features*)s)->timelineSemaphore;
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) timeline |= ((const VkPhysicalDeviceTimelineSemaphoreFeatures*)s)->timelineSemaphore;
    }
    PFN_vkGetPhysicalDeviceMemoryProperties gm = (PFN_vkGetPhysicalDeviceMemoryProperties)real_gipa(real_inst, "vkGetPhysicalDeviceMemoryProperties");
    if (!cfg.rename || !timeline || !gm || !r_QueueSubmit2 || !r_GetSemaphoreCounterValue || ren_dev) return;
    VkPhysicalDeviceMemoryProperties mp; gm(p, &mp);
    uint32_t t = 0; while (t < mp.memoryTypeCount && (mp.memoryTypes[t].propertyFlags & 7) != 7) t++;   // device local, visible, coherent
    VkSemaphoreTypeCreateInfo ti = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (t == mp.memoryTypeCount || r_CreateSemaphore(d, &si, NULL, &ren.done) != VK_SUCCESS) return;
    ren.memtype = t; ren.on = true; ren_dev = d;
}
static void ren_disable(const char* why) { if (ren.on) { ren.on = false; LOG("uniform renaming off: %s", why); } }

static ren_t* ren_get(VkBuffer b) { return (ren_t*)map_hot(&m_ren, hot_ren, (uint64_t)b); }
static void ren_track(VkBuffer b, const VkBufferCreateInfo* i) {
    if (!ren.on || i->size > REN_MAX || i->flags || i->usage != (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return;
    ren_t* r = calloc(1, sizeof *r + i->size);
    if (r) { r->size = (uint32_t)i->size; if (!map_put(&m_ren, (uint64_t)b, (uint64_t)r)) free(r); }
}
// Back to the normal path for good: write the contents the real buffer never saw, and stop redirecting descriptors.
static void ren_leave(VkCommandBuffer c, VkBuffer b, ren_t* r) {
    pthread_mutex_lock(&ren_lock);
    slot_t* s = r->cur; r->off = true; r->cur = NULL;
    if (s) ren_retire(s);
    pthread_mutex_unlock(&ren_lock);
    if (!s) return;
    LOG("uniform renaming: buffer returned to the normal path");
    before_xfer(c, cb_of(c)); r_CmdUpdateBuffer(c, b, 0, r->size & ~3u, r->data);
    VkMemoryBarrier2 m = MB(ST_XFER, ST_XFER); emit(c, 1, &m);
}
// Returns true if the copy was absorbed.
static bool ren_copy(VkCommandBuffer c, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* rg) {
    ren_t* r = ren_get(dst); uint64_t bind[3], map[3];
    if (!r || r->off) return false;
    bool ok = ren.on && map_get3(&m_bind, (uint64_t)src, bind) && map_get3(&m_map, bind[0], map);
    for (uint32_t k = 0; ok && k < n; k++) ok = rg[k].dstOffset <= r->size && rg[k].size <= r->size - rg[k].dstOffset && bind[1] + rg[k].srcOffset >= map[1];
    pthread_mutex_lock(&ren_lock);
    slot_t* s = ok ? ren_slot(ren_dev, r->size) : NULL;
    if (!s) { pthread_mutex_unlock(&ren_lock); ren_leave(c, dst, r); return false; }
    for (uint32_t k = 0; k < n; k++) memcpy(r->data + rg[k].dstOffset, (const uint8_t*)map[0] + (bind[1] + rg[k].srcOffset - map[1]), rg[k].size);
    memcpy(s->ptr, r->data, r->size);
    if (r->cur) ren_retire(r->cur);
    r->cur = s;
    pthread_mutex_unlock(&ren_lock);
    if (cfg.stats) atomic_fetch_add_explicit(&st.renamed, 1, memory_order_relaxed);
    static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("uniform renaming: active");
    return true;
}
static inline bool ren_descriptor(VkDescriptorBufferInfo* b, hot_t* cache) {   // point a uniform descriptor at the current slot
    ren_t* r = (ren_t*)map_hot(&m_ren, cache, (uint64_t)b->buffer); slot_t* s = r ? atomic_load_explicit(&r->cur, memory_order_acquire) : NULL;
    if (!s) return false;
    if (b->range == VK_WHOLE_SIZE) b->range = r->size - b->offset;
    b->buffer = s->buf; b->offset += s->off;
    return true;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks* a) {
    map_del(&m_bind, (uint64_t)b);
    ren_t* r = b ? ren_get(b) : NULL;
    if (r) { map_del(&m_ren, (uint64_t)b); pthread_mutex_lock(&ren_lock); if (r->cur) ren_retire(r->cur); pthread_mutex_unlock(&ren_lock); free(r); }
    r_DestroyBuffer(d, b, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL h_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize n, VkMemoryMapFlags f, void** p) {
    VkResult r = r_MapMemory(d, m, o, n, f, p);
    if (r == VK_SUCCESS) map_put3(&m_map, (uint64_t)m, (uint64_t)*p, o, 0);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_UnmapMemory(VkDevice d, VkDeviceMemory m) { map_del(&m_map, (uint64_t)m); r_UnmapMemory(d, m); }
static VKAPI_ATTR void VKAPI_CALL h_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) { map_del(&m_map, (uint64_t)m); r_FreeMemory(d, m, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) { map_put3(&m_bind, (uint64_t)b, (uint64_t)m, o, 0); return r_BindBufferMemory(d, b, m, o); }
static VKAPI_ATTR VkResult VKAPI_CALL h_BindBufferMemory2(VkDevice d, uint32_t n, const VkBindBufferMemoryInfo* i) {
    for (uint32_t k = 0; k < n; k++) map_put3(&m_bind, (uint64_t)i[k].buffer, (uint64_t)i[k].memory, i[k].memoryOffset, 0);
    return r_BindBufferMemory2(d, n, i);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdCopyBuffer(VkCommandBuffer c, VkBuffer a, VkBuffer b, uint32_t n, const VkBufferCopy* r) {
    if (ren_copy(c, a, b, n, r)) return;
    before_copy(c, cb_of(c), a, b, n, r); r_CmdCopyBuffer(c, a, b, n, r);
}
// Other ways to write such a buffer. The game uses none of them.
static void ren_giveup(VkCommandBuffer c, VkBuffer b) { ren_t* r = ren_get(b); if (r) ren_leave(c, b, r); }
static VKAPI_ATTR void VKAPI_CALL h_CmdCopyBuffer2(VkCommandBuffer c, const VkCopyBufferInfo2* i) { ren_giveup(c, i->dstBuffer); before_xfer(c, cb_of(c)); r_CmdCopyBuffer2(c, i); }
static VKAPI_ATTR void VKAPI_CALL h_CmdUpdateBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize n, const void* p) { ren_giveup(c, b); before_xfer(c, cb_of(c)); r_CmdUpdateBuffer(c, b, o, n, p); }
static VKAPI_ATTR void VKAPI_CALL h_CmdFillBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize n, uint32_t v) { ren_giveup(c, b); before_xfer(c, cb_of(c)); r_CmdFillBuffer(c, b, o, n, v); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateDescriptorUpdateTemplate(VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* i, const VkAllocationCallbacks* a, VkDescriptorUpdateTemplate* out) {
    ren_disable("descriptor templates in use"); return r_CreateDescriptorUpdateTemplate(d, i, a, out);
}
// Called for every submission: slots are recycled by watching our own timeline semaphore.
static uint64_t ren_submit(VkQueue q) {
    pthread_mutex_lock(&ren_lock);
    if (ren.queue && ren.queue != q) ren_disable("more than one queue");
    ren.queue = q; uint64_t v = ++ren.submitted;
    pthread_mutex_unlock(&ren_lock);
    return v;
}

// ---------------------------------------------------------------- statistics
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static int cmp_f(const void* a, const void* b) { float x = *(const float*)a, y = *(const float*)b; return (x > y) - (x < y); }
// The game submits once per frame, on its render thread. For every frame: how long it took and where that thread's time
// went. "core": ready to run, but other threads had the CPU. "other": asleep for another reason (GC, locks, display).
typedef struct { float ms, run, core, gpu, alloc, mb, copies; } frame_t;
static void sum(const frame_t* f, int n, float over, frame_t* o, int* cnt) {
    memset(o, 0, sizeof *o); *cnt = 0;
    for (int i = 0; i < n; i++) if (f[i].ms >= over) {
        const float* a = (const float*)&f[i]; float* b = (float*)o; ++*cnt;
        for (size_t k = 0; k < sizeof *o / 4; k++) b[k] += a[k];
    }
    if (*cnt) for (size_t k = 0; k < sizeof *o / 4; k++) ((float*)o)[k] /= *cnt;
}
static void count_submit(void) {
    enum { N = 300 };
    static frame_t f[N]; static int n, fd = -1; static uint64_t t0, run0, core0, gpu0, alloc0, bytes0; static unsigned copies0; static pid_t tid;
    if (!cfg.stats) return;
    pid_t me = gettid(); char b[96]; uint64_t run = 0, core = 0, t = now_ns();
    if (!tid) { tid = me; fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC); }
    if (tid != me) return;
    ssize_t k = fd < 0 ? 0 : pread(fd, b, sizeof b - 1, 0);
    if (k > 0) { char* e; b[k] = 0; run = strtoull(b, &e, 10); core = strtoull(e, NULL, 10); }
    uint64_t gpu = atomic_load(&st.gpu_ns), al = atomic_load(&st.alloc_ns), by = atomic_load(&st.bytes); unsigned cp = atomic_load(&st.copies);
    if (t0) f[n++] = (frame_t){(t - t0) * 1e-6f, (run - run0) * 1e-6f, (core - core0) * 1e-6f, (gpu - gpu0) * 1e-6f, (al - alloc0) * 1e-6f, (by - bytes0) / 1048576.f, cp - copies0};
    t0 = t; run0 = run; core0 = core; gpu0 = gpu; alloc0 = al; bytes0 = by; copies0 = cp;
    if (n < N) return;
    float ms[N]; for (int i = 0; i < N; i++) ms[i] = f[i].ms;
    qsort(ms, N, sizeof *ms, cmp_f);
    frame_t a, w; int na, nw; sum(f, N, 0, &a, &na); sum(f, N, 25, &w, &nw); n = 0;
#define SPLIT "run %.1f, core %.1f, gpu %.1f, alloc %.1f, other %.1f ms, %.0f copies %.2f MB"
#define PARTS(x) (x).run, (x).core, (x).gpu, (x).alloc, fmaxf(0, (x).ms - (x).run - (x).core - (x).gpu), (x).copies, (x).mb
    float ps = atomic_exchange(&st.passes, 0) / (float)N, bo = atomic_exchange(&st.out, 0) / (float)N, bi = atomic_exchange(&st.in, 0) / (float)N, rn = atomic_exchange(&st.renamed, 0) / (float)N;   // LOG may evaluate twice
    LOG("%.0f fps, frame p50 %.1f p95 %.1f p99 %.1f max %.1f ms | all: " SPLIT " | %d over 25 ms: " SPLIT " | %.1f passes, %.1f barriers of %.1f, %.1f renamed, %u pipelines%s",
        1000 / a.ms, ms[N / 2], ms[N * 95 / 100], ms[N * 99 / 100], ms[N - 1], PARTS(a), nw, PARTS(w), ps, bo, bi, rn, atomic_load(&st.pipelines), atomic_load(&g_strict) ? " [strict]" : "");
}
static VKAPI_ATTR VkResult VKAPI_CALL h_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* i, uint64_t to) { uint64_t t = now_ns(); VkResult r = r_WaitSemaphores(d, i, to); atomic_fetch_add(&st.gpu_ns, now_ns() - t); return r; }
static VKAPI_ATTR VkResult VKAPI_CALL h_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t to) { uint64_t t = now_ns(); VkResult r = r_WaitForFences(d, n, f, all, to); atomic_fetch_add(&st.gpu_ns, now_ns() - t); return r; }
static VKAPI_ATTR VkResult VKAPI_CALL h_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* i, const VkAllocationCallbacks* a, VkDeviceMemory* m) { uint64_t t = now_ns(); VkResult r = r_AllocateMemory(d, i, a, m); atomic_fetch_add(&st.alloc_ns, now_ns() - t); return r; }

// ---------------------------------------------------------------- render thread scheduling
// While terrain loads, the game's chunk builders, world generator and garbage collector fill every core at the same priority
// as the render thread. Two things then ruin frames: it queues for a core, and it gets stuck on a small core (A510), where
// the same work takes ten times as long. So raise its priority and keep it on the big cores.
static cpu_set_t cpus_all, cpus_big;
static pid_t render_tid;
static bool find_big_cores(void) {
    int cap[CPU_SETSIZE] = {0}, max = 0, n = sysconf(_SC_NPROCESSORS_CONF);
    for (int i = 0; i < n && i < CPU_SETSIZE; i++) {
        char p[80], b[16] = {0}; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        int fd = open(p, O_RDONLY | O_CLOEXEC); if (fd < 0) return false;
        if (read(fd, b, sizeof b - 1) > 0) cap[i] = atoi(b);
        close(fd); if (cap[i] > max) max = cap[i];
    }
    CPU_ZERO(&cpus_big); CPU_ZERO(&cpus_all);
    for (int i = 0; i < n && i < CPU_SETSIZE; i++) CPU_SET(i, &cpus_all);
    for (int i = 0; i < n && i < CPU_SETSIZE; i++) if (cap[i] * 2 > max) CPU_SET(i, &cpus_big);
    return max && CPU_COUNT(&cpus_big) < n;
}
// Threads inherit the CPU set of the thread that starts them, and the render thread is one of those that start chunk
// builders. Give every other thread that ended up with our set the full one back.
static void* unpin_children(void* unused) {
    pthread_setname_np(pthread_self(), "duchampvk-sched");
    for (;; usleep(500000)) {
        cpu_set_t ours;   // as the kernel reports it, which leaves out cores that are switched off right now
        if (sched_getaffinity(render_tid, sizeof ours, &ours)) continue;
        DIR* d = opendir("/proc/self/task"); struct dirent* e;
        while (d && (e = readdir(d))) {
            pid_t t = atoi(e->d_name); cpu_set_t m;
            if (t > 0 && t != render_tid && !sched_getaffinity(t, sizeof m, &m) && CPU_EQUAL(&m, &ours)) sched_setaffinity(t, sizeof cpus_all, &cpus_all);
        }
        if (d) closedir(d);
    }
    return unused;
}
static void boost(void) {
    static _Thread_local bool done; static atomic_bool taken;
    if (done || !cfg.prio) return;
    done = true;
    if (atomic_exchange(&taken, true)) return;   // the first thread to submit is the render thread
    errno = 0; int old = getpriority(PRIO_PROCESS, 0);   // 0 is the calling thread
    if (errno) return;
    int want = old - 10 < -19 ? -19 : old - 10; struct sched_param sp = {0};
    // RESET_ON_FORK: children start at the normal priority instead of inheriting ours.
    if (sched_getscheduler(0) != SCHED_OTHER || sched_setscheduler(0, SCHED_OTHER | SCHED_RESET_ON_FORK, &sp)) return;
    bool nice_ok = !setpriority(PRIO_PROCESS, 0, want), pinned = false; pthread_t th;
    render_tid = gettid();
    if (cfg.pin && find_big_cores() && !pthread_create(&th, NULL, unpin_children, NULL)) {
        pthread_detach(th);   // started first, so it keeps the full set itself
        pinned = !sched_setaffinity(0, sizeof cpus_big, &cpus_big);
    }
    LOG("render thread: nice %d -> %d%s, %s", old, want, nice_ok ? "" : " failed", pinned ? "kept on the big cores" : "any core");
}
static VKAPI_ATTR VkResult VKAPI_CALL h_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence f) {
    boost(); count_submit();
    VkResult r = r_QueueSubmit(q, n, s, f);
    if (r == VK_SUCCESS && ren.on) {   // old-style submit: signal our semaphore with an empty batch behind it
        VkSemaphoreSubmitInfo x = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ren.done, .value = ren_submit(q), .stageMask = ST_ALL};
        VkSubmitInfo2 e = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &x};
        r_QueueSubmit2(q, 1, &e, VK_NULL_HANDLE);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f) {
    enum { MAXB = 16, MAXW = 16, MAXG = 8 };
    boost(); count_submit();
    VkSubmitInfo2 si[MAXB]; VkSemaphoreSubmitInfo wi[MAXW], gi[MAXG]; uint32_t used = 0;
    bool waits = cfg.narrow && !atomic_load_explicit(&g_swap_draws, memory_order_relaxed), signal = ren.on;
    if (!n || n > MAXB || s[n - 1].signalSemaphoreInfoCount >= MAXG) {
        VkResult r = r_QueueSubmit2(q, n, s, f);
        if (r == VK_SUCCESS && signal && n) {
            gi[0] = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ren.done, .value = ren_submit(q), .stageMask = ST_ALL};
            VkSubmitInfo2 e = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = gi};
            r_QueueSubmit2(q, 1, &e, VK_NULL_HANDLE);
        }
        return r;
    }
    for (uint32_t i = 0; i < n; i++) {
        si[i] = s[i];
        if (!waits || !s[i].waitSemaphoreInfoCount || used + s[i].waitSemaphoreInfoCount > MAXW) continue;
        VkSemaphoreSubmitInfo* w = wi + used; used += s[i].waitSemaphoreInfoCount;
        for (uint32_t k = 0; k < s[i].waitSemaphoreInfoCount; k++) {
            w[k] = s[i].pWaitSemaphoreInfos[k];
            if (w[k].stageMask == ST_ALL && map_get(&m_acquire, (uint64_t)w[k].semaphore)) {
                static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("swapchain wait: only the final copy waits");
                w[k].stageMask = ST_XFER;
            }
        }
        si[i].pWaitSemaphoreInfos = w;
    }
    if (signal) {
        VkSubmitInfo2* l = &si[n - 1];
        for (uint32_t k = 0; k < l->signalSemaphoreInfoCount; k++) gi[k] = l->pSignalSemaphoreInfos[k];
        gi[l->signalSemaphoreInfoCount++] = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ren.done, .value = ren_submit(q), .stageMask = ST_ALL};
        l->pSignalSemaphoreInfos = gi;
    }
    return r_QueueSubmit2(q, n, si, f);
}

// ---------------------------------------------------------------- physical device and device
static VKAPI_ATTR VkResult VKAPI_CALL h_EnumerateDeviceExtensionProperties(VkPhysicalDevice p, const char* layer, uint32_t* n, VkExtensionProperties* out) {
    uint32_t k = 0;
    VkResult r = r_EnumerateDeviceExtensionProperties(p, layer, &k, NULL);
    if (r != VK_SUCCESS || layer) { *n = k; return r; }
    VkExtensionProperties* e = malloc((k + 1) * sizeof *e);
    if (!e) return VK_ERROR_OUT_OF_HOST_MEMORY;
    r = r_EnumerateDeviceExtensionProperties(p, NULL, &k, e);
    bool has = false;
    for (uint32_t i = 0; i < k; i++) has |= !strcmp(e[i].extensionName, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
    if (!has) {
        e[k++] = (VkExtensionProperties){VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION};
        fake_divisor = true;
    }
    if (!out) *n = k;
    else { uint32_t w = *n < k ? *n : k; memcpy(out, e, w * sizeof *e); if (w < k) r = VK_INCOMPLETE; *n = w; }
    free(e);
    return r;
}
// ARM reports vertexPipelineStoresAndAtomics = 0, yet vertex shaders that write buffers and images and use atomics give exact
// results here, also off screen and with shared vertices (bench/vstore.c). Iris makes the feature a requirement for Vulkan.
// We report it and leave it out of the device creation request, which ARM's driver would refuse.
static bool vstore_missing(VkPhysicalDevice p) {
    if (!cfg.vstore) return false;
    VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; r_GetPhysicalDeviceFeatures2(p, &f);
    return !f.features.vertexPipelineStoresAndAtomics;
}
static VKAPI_ATTR void VKAPI_CALL h_GetPhysicalDeviceFeatures(VkPhysicalDevice p, VkPhysicalDeviceFeatures* f) {
    r_GetPhysicalDeviceFeatures(p, f);
    if (cfg.vstore) f->vertexPipelineStoresAndAtomics = VK_TRUE;
}
static VKAPI_ATTR void VKAPI_CALL h_GetPhysicalDeviceFeatures2(VkPhysicalDevice p, VkPhysicalDeviceFeatures2* f) {
    r_GetPhysicalDeviceFeatures2(p, f);
    if (cfg.vstore) f->features.vertexPipelineStoresAndAtomics = VK_TRUE;
    if (fake_divisor) for (VkBaseOutStructure* s = f->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES)
            ((VkPhysicalDeviceVertexAttributeDivisorFeatures*)s)->vertexAttributeInstanceRateDivisor = VK_TRUE;
}
static VKAPI_ATTR void VKAPI_CALL h_GetPhysicalDeviceProperties2(VkPhysicalDevice p, VkPhysicalDeviceProperties2* f) {
    r_GetPhysicalDeviceProperties2(p, f);
    if (fake_divisor) for (VkBaseOutStructure* s = f->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT)
            ((VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT*)s)->maxVertexAttribDivisor = 1;
}
// Can we add VK_KHR_fragment_shading_rate to this device? Not if the application already uses it itself.
static bool rate_available(VkPhysicalDevice p, const VkDeviceCreateInfo* in) {
    for (const VkBaseInStructure* s = in->pNext; s; s = s->pNext) if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR) return false;
    for (uint32_t k = 0; k < in->enabledExtensionCount; k++) if (!strcmp(in->ppEnabledExtensionNames[k], VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)) return false;
    uint32_t n = 0; bool has = false; r_EnumerateDeviceExtensionProperties(p, NULL, &n, NULL);
    VkExtensionProperties* e = malloc((n + 1) * sizeof *e);
    if (e && r_EnumerateDeviceExtensionProperties(p, NULL, &n, e) == VK_SUCCESS) for (uint32_t k = 0; k < n; k++) has |= !strcmp(e[k].extensionName, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    free(e);
    if (!has) return false;
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR r = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR}; VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &r};
    r_GetPhysicalDeviceFeatures2(p, &f);
    return r.pipelineFragmentShadingRate;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateDevice(VkPhysicalDevice p, const VkDeviceCreateInfo* in, const VkAllocationCallbacks* a, VkDevice* out) {
    uint32_t n = 0; h_EnumerateDeviceExtensionProperties(p, NULL, &n, NULL);   // makes sure fake_divisor is known
    VkDeviceCreateInfo ci = *in;
    const char** ext = malloc((in->enabledExtensionCount + 2) * sizeof *ext);
    if (!ext) return VK_ERROR_OUT_OF_HOST_MEMORY;
    ci.enabledExtensionCount = 0;
    for (uint32_t i = 0; i < in->enabledExtensionCount; i++)
        if (!fake_divisor || strcmp(in->ppEnabledExtensionNames[i], VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME)) ext[ci.enabledExtensionCount++] = in->ppEnabledExtensionNames[i];
    ci.ppEnabledExtensionNames = ext;
    // Unlink the divisor feature struct for the duration of the call, then restore the caller's chain.
    VkBaseOutStructure *prev = NULL, *cut = NULL;
    if (fake_divisor) for (VkBaseOutStructure* s = (void*)ci.pNext; s; prev = s, s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES) { cut = s; if (prev) prev->pNext = s->pNext; else ci.pNext = s->pNext; break; }
    VkPhysicalDeviceFeatures core; VkPhysicalDeviceFeatures2* f2 = NULL;
    if (vstore_missing(p)) {
        if (ci.pEnabledFeatures) { core = *ci.pEnabledFeatures; core.vertexPipelineStoresAndAtomics = VK_FALSE; ci.pEnabledFeatures = &core; }
        for (VkBaseOutStructure* s = (void*)ci.pNext; s; s = s->pNext) if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) f2 = (void*)s;
        if (f2 && !f2->features.vertexPipelineStoresAndAtomics) f2 = NULL;
        if (f2) f2->features.vertexPipelineStoresAndAtomics = VK_FALSE;
        if (f2 || (in->pEnabledFeatures && in->pEnabledFeatures->vertexPipelineStoresAndAtomics)) LOG("vertex shader writes: enabled although the driver does not report them");
    }
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR rate = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    have_rate = cfg.blur && rate_available(p, in);
    if (have_rate) { rate.pipelineFragmentShadingRate = VK_TRUE; rate.pNext = (void*)ci.pNext; ci.pNext = &rate; ext[ci.enabledExtensionCount++] = VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME; }
    VkResult r = r_CreateDevice(p, &ci, a, out);
    if (r != VK_SUCCESS && have_rate) { have_rate = false; ci.pNext = rate.pNext; ci.enabledExtensionCount--; r = r_CreateDevice(p, &ci, a, out); }   // never fail because of an extra
    if (f2) f2->features.vertexPipelineStoresAndAtomics = VK_TRUE;
    if (cut && prev) prev->pNext = cut;
    free(ext);
    if (r != VK_SUCCESS) { LOG("vkCreateDevice failed: %d", r); return r; }
#define LOAD(n) r_##n = (PFN_vk##n)real_gdpa(*out, "vk" #n);
    DEVICE_FNS(LOAD)
#define ALIAS(n) if (!r_##n) r_##n = (PFN_vk##n)real_gdpa(*out, "vk" #n "KHR");
    ALIAS(CmdPipelineBarrier2) ALIAS(QueueSubmit2) ALIAS(CmdBeginRenderPass2) ALIAS(CmdEndRenderPass2) ALIAS(CmdBeginRendering) ALIAS(CmdEndRendering) ALIAS(GetDeviceBufferMemoryRequirements) ALIAS(BindBufferMemory2) ALIAS(GetSemaphoreCounterValue) ALIAS(WaitSemaphores)
    r_AcquireImageANDROID = real_gdpa(*out, "vkAcquireImageANDROID");
    if (!r_CmdPipelineBarrier2 && cfg.narrow) { cfg.narrow = false; LOG("driver has no synchronization2: barrier narrowing off"); }
    VkPhysicalDeviceProperties2 pr = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    r_GetPhysicalDeviceProperties2(p, &pr);
    LOG("device %s, driver %#x: divisor %s, sync %s, pull %s, rename %s, cache %s", pr.properties.deviceName, pr.properties.driverVersion, fake_divisor ? "emulated" : "native", cfg.narrow ? "narrow" : "full", cfg.pull ? "ssbo" : "texel", cfg.rename ? "on" : "off", cfg.cache ? "on" : "off");
    pthread_mutex_lock(&pc_lock); pc_open(*out, pr.properties.pipelineCacheUUID); pthread_mutex_unlock(&pc_lock);
    ren_open(*out, p, in);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
    pthread_mutex_lock(&pc_lock);
    if (pc && d == pc_dev) { if (atomic_exchange(&pc_dirty, 0)) pc_save(); r_DestroyPipelineCache(d, pc, NULL); pc = VK_NULL_HANDLE; pc_dev = NULL; }
    pthread_mutex_unlock(&pc_lock);
    if (d == ren_dev) { ren.on = false; r_DestroySemaphore(d, ren.done, NULL); }   // the process ends with its device; arenas go with it
    r_DestroyDevice(d, a);
}

// ---------------------------------------------------------------- entry point lookup
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL h_GetDeviceProcAddr(VkDevice d, const char* name);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL h_GetInstanceProcAddr(VkInstance i, const char* name);
#define H(n) {"vk" #n, (PFN_vkVoidFunction)h_##n}
#define HK(n) {"vk" #n, (PFN_vkVoidFunction)h_##n}, {"vk" #n "KHR", (PFN_vkVoidFunction)h_##n}
static const struct { const char* name; PFN_vkVoidFunction fn; } inst_hooks[] = {
    H(EnumerateDeviceExtensionProperties), H(GetPhysicalDeviceFeatures), HK(GetPhysicalDeviceFeatures2), HK(GetPhysicalDeviceProperties2), H(CreateDevice), H(GetInstanceProcAddr), H(GetDeviceProcAddr)
}, dev_hooks[] = { H(CreateShaderModule), H(DestroyShaderModule), H(GetDeviceProcAddr), H(DestroyDevice), H(CreateGraphicsPipelines) }, stat_hooks[] = { HK(WaitSemaphores), H(WaitForFences), H(AllocateMemory) }, submit_hooks[] = { H(QueueSubmit), HK(QueueSubmit2) }, both_hooks[] = { H(UpdateDescriptorSets), H(CreateBuffer) }, ren_hooks[] = {
    H(DestroyBuffer), H(MapMemory), H(UnmapMemory), H(FreeMemory), H(BindBufferMemory), HK(BindBufferMemory2), H(CmdCopyBuffer), HK(CmdCopyBuffer2), H(CmdUpdateBuffer), H(CmdFillBuffer), H(QueueSubmit), HK(QueueSubmit2), HK(CreateDescriptorUpdateTemplate)
}, pull_hooks[] = {
    H(CreatePipelineLayout), H(DestroyPipelineLayout), H(DestroyDescriptorSetLayout), H(CreateDescriptorPool), H(AllocateDescriptorSets),
    H(CreateBufferView), H(DestroyBufferView), HK(GetDeviceBufferMemoryRequirements), H(CreateDescriptorSetLayout)
}, sync_hooks[] = {
    H(AllocateCommandBuffers), H(BeginCommandBuffer), H(EndCommandBuffer), H(CreateDescriptorSetLayout), H(CreateFramebuffer), H(DestroyFramebuffer),
    H(CreateImageView), H(DestroyImageView), H(CreateImage), H(DestroyImage), H(CmdPipelineBarrier), HK(CmdPipelineBarrier2), HK(CmdBeginRenderPass2), HK(CmdEndRenderPass2),
    H(CmdBeginRenderPass), H(CmdEndRenderPass), HK(CmdBeginRendering), HK(CmdEndRendering), H(CmdCopyBuffer), H(CmdCopyImage), H(CmdBlitImage), H(CmdCopyBufferToImage),
    H(CmdCopyImageToBuffer), H(CmdUpdateBuffer), H(CmdFillBuffer), H(CmdClearColorImage), H(CmdClearDepthStencilImage), H(CmdResolveImage), HK(CmdCopyBuffer2), HK(CmdCopyImage2),
    HK(CmdBlitImage2), HK(CmdCopyBufferToImage2), HK(CmdCopyImageToBuffer2), HK(CmdResolveImage2), H(CmdCopyQueryPoolResults), H(CmdDispatch), H(CmdDispatchIndirect),
    H(CmdExecuteCommands), HK(CmdSetEvent2), HK(CmdWaitEvents2), HK(QueueSubmit2), H(DestroySemaphore), H(AcquireImageANDROID)
};
#define FIND(t) for (size_t k = 0; k < sizeof t / sizeof *t; k++) if (!strcmp(name, t[k].name)) return t[k].fn;
static PFN_vkVoidFunction find_device_hook(const char* name) {
    FIND(dev_hooks)
    if (cfg.stats) FIND(stat_hooks)
    if (cfg.stats || cfg.prio) FIND(submit_hooks)
    if (cfg.pull) FIND(pull_hooks)
    if (cfg.pull || cfg.rename) FIND(both_hooks)
    if (cfg.rename) FIND(ren_hooks)
    if (cfg.narrow || cfg.stats) FIND(sync_hooks)
    return NULL;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL h_GetDeviceProcAddr(VkDevice d, const char* name) {
    PFN_vkVoidFunction real = real_gdpa(d, name);   // only hook what the driver has
    if (!real) return NULL;
    PFN_vkVoidFunction h = find_device_hook(name);
    return h ? h : real;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL h_GetInstanceProcAddr(VkInstance i, const char* name) {
    PFN_vkVoidFunction real = real_gipa(i, name);
    if (!real) return NULL;
    FIND(inst_hooks)
    PFN_vkVoidFunction h = find_device_hook(name);
    return h ? h : real;
}

static VKAPI_ATTR VkResult VKAPI_CALL hal_CreateInstance(const VkInstanceCreateInfo* i, const VkAllocationCallbacks* a, VkInstance* out) {
    VkResult r = real_dev->CreateInstance(i, a, out);
    if (r != VK_SUCCESS) { LOG("vkCreateInstance failed: %d", r); return r; }
#define LOADI(n) r_##n = (PFN_vk##n)real_gipa(*out, "vk" #n);
    real_inst = *out;
    INSTANCE_FNS(LOADI)
    real_gdpa = (PFN_vkGetDeviceProcAddr)real_gipa(*out, "vkGetDeviceProcAddr");
    return r;
}

// ---------------------------------------------------------------- loading the real driver
static void* open_vendor(void) {
    static const char path[] = "/vendor/lib64/hw/vulkan.mali.so";
    // The launcher's linker hook exports its own android_dlopen_ext, which would hand us back to ourselves,
    // so resolve the real one from libdl directly.
    void *dl = dlopen("libdl.so", RTLD_NOW), *dla = dlopen("libdl_android.so", RTLD_NOW);
    void* (*ext)(const char*, int, const android_dlextinfo*) = dl ? dlsym(dl, "android_dlopen_ext") : NULL;
    struct android_namespace_t* (*ns)(const char*) = dla ? dlsym(dla, "android_get_exported_namespace") : NULL;
    static const char* names[] = {"sphal", "vendor", "default"};
    if (ext && ns) for (int i = 0; i < 3; i++) {
        struct android_namespace_t* n = ns(names[i]);
        if (!n) continue;
        android_dlextinfo x = {.flags = ANDROID_DLEXT_USE_NAMESPACE, .library_namespace = n};
        void* h = ext(path, RTLD_NOW | RTLD_LOCAL, &x);
        if (h) return h;
        LOG("vendor driver via namespace %s: %s", names[i], dlerror());
    }
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) LOG("vendor driver: %s", dlerror());
    return h;
}
static void* open_file(const char* path) { void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL); if (!h) LOG("%s", dlerror()); return h; }

static bool load_real(void) {
    char b[PROP_VALUE_MAX] = "vendor";
    setting("backend", b);
    void* h = NULL;
    if (b[0] == '/') h = open_file(b);
    else if (!strcmp(b, "panvk")) {
        Dl_info me; char p[512];
        if (dladdr((void*)load_real, &me) && strrchr(me.dli_fname, '/')) {
            snprintf(p, sizeof p, "%.*s/libvulkan_panfrost.so", (int)(strrchr(me.dli_fname, '/') - me.dli_fname), me.dli_fname);
            h = open_file(p);
        }
    }
    if (!h) { if (strcmp(b, "vendor")) LOG("backend %s unavailable, using the vendor driver", b); snprintf(b, sizeof b, "vendor"); h = open_vendor(); }
    struct hw_module* m = h ? dlsym(h, "HMI") : NULL;
    if (!m || m->methods->open(m, "vk0", (struct hw_device**)&real_dev) || !real_dev) { LOG("no usable Vulkan driver"); return false; }
    real_gipa = real_dev->GetInstanceProcAddr;
    LOG("backend: %s", b);
    return true;
}

static int hal_close(struct hw_device* d) { (void)d; return 0; }
static struct hwvulkan_device hal_dev;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static bool ready;
static void init(void) {
    g_stderr = setting_is("stderr", "1", false);
    cfg.narrow = !setting_is("sync", "full", false);
    cfg.broken = setting_is("sync", "broken", false);
    cfg.cache = !setting_is("cache", "0", false);
    cfg.rename = !setting_is("rename", "0", false);
    cfg.copies = cfg.narrow && !setting_is("copies", "0", false);
    cfg.prio = !setting_is("prio", "0", false); cfg.pin = cfg.prio && !setting_is("prio", "nice", false);
    cfg.vstore = !setting_is("vstore", "0", false);
    cfg.blur = !setting_is("blur", "0", false);
    cfg.rgss = !setting_is("rgss", "0", false);
    cfg.pull = !setting_is("pull", "texel", false);
    cfg.stats = setting_is("stats", "1", false);
    ready = load_real();
}
static int hal_open(const struct hw_module* m, const char* id, struct hw_device** out) {
    if (strcmp(id, "vk0")) return -ENOENT;
    pthread_once(&once, init);
    if (!ready) return -ENODEV;
    hal_dev = (struct hwvulkan_device){.common = {HW_TAG('H', 'W', 'D', 'T'), real_dev->common.version, (struct hw_module*)m, {0}, hal_close},
        .EnumerateInstanceExtensionProperties = real_dev->EnumerateInstanceExtensionProperties, .CreateInstance = hal_CreateInstance, .GetInstanceProcAddr = h_GetInstanceProcAddr};
    *out = &hal_dev.common;
    return 0;
}
static struct hw_methods hal_methods = {hal_open};
__attribute__((visibility("default"))) struct hw_module HMI = {
    .tag = HW_TAG('H', 'W', 'M', 'T'), .module_api_version = 0x0001, .hal_api_version = 0x0100,
    .id = "vulkan", .name = "duchampvk", .author = "duchampvk", .methods = &hal_methods};
