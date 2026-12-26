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
//   8. Full-screen clears that cost nothing: merged into the next render pass, or dropped when they change nothing.
//   9. Overlapping frames: uploads for the next frame, and so its geometry, do not wait for the pixels of this one.
//
// Settings: env DUCHAMPVK_<NAME>, else Android property debug.duchampvk.<name>.
//   backend = vendor | panvk | /path/to/driver.so      sync = narrow | full
//   cache   = 1 | 0                                    stats = 0 | 1
//   rename  = 1 | 0          (uniform buffer renaming)
//   copies  = 1 | 0          (buffer copies that do not overlap do not wait for each other)
//   prio    = 1 | nice | 0   (render thread: higher priority than the chunk builders and kept on the big cores; nice: priority only)
//   blur    = 1 | 0          (menu background blur: shade blocks of 2x2 pixels)
//   clears  = 1 | 0          (merge full-screen clears into the next render pass, or drop them if they change nothing)
//   overlap = 1 | 0          (the next frame's geometry may start while this frame's pixels are still being drawn)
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
#include "screen_vert.h"
#include "screen_frag.h"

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

static struct { bool narrow, cache, stats, broken, pull, rename, rgss, copies, prio, pin, vstore, blur, clears, overlap, overlap_all; } cfg;   // broken: test-only, drops a needed dependency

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
    X(CreateDescriptorSetLayout) X(CreateFramebuffer) X(DestroyFramebuffer) X(CreateRenderPass) X(CreateRenderPass2) X(DestroyRenderPass) X(CreateImageView) X(DestroyImageView) \
    X(CreateImage) X(DestroyImage) X(CmdPipelineBarrier) X(CmdPipelineBarrier2) X(CmdBeginRenderPass2) \
    X(CmdEndRenderPass2) X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdBeginRendering) X(CmdEndRendering) \
    X(CmdCopyBuffer) X(CmdCopyImage) X(CmdBlitImage) X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) \
    X(CmdUpdateBuffer) X(CmdFillBuffer) X(CmdClearColorImage) X(CmdClearDepthStencilImage) X(CmdResolveImage) \
    X(CmdDispatch) X(CmdDispatchIndirect) X(CmdExecuteCommands) X(CmdWriteTimestamp2) X(QueueSubmit) X(QueueSubmit2) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(DestroyDescriptorSetLayout) X(CreateDescriptorPool) \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateBuffer) X(CreateBufferView) X(DestroyBufferView) X(GetDeviceBufferMemoryRequirements) X(DestroySemaphore) X(DestroyBuffer) X(MapMemory) X(UnmapMemory) \
    X(FreeMemory) X(BindBufferMemory) X(BindBufferMemory2) X(AllocateMemory) X(GetBufferMemoryRequirements) X(CreateDescriptorUpdateTemplate) X(CreateSemaphore) X(GetSemaphoreCounterValue) X(WaitSemaphores) X(WaitForFences) \
    X(CmdCopyQueryPoolResults) X(CmdSetEvent2) X(CmdWaitEvents2) X(CmdResetEvent2) \
    X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDraw) X(CmdSetViewport) X(CmdSetScissor) X(FreeDescriptorSets) X(DestroyPipeline) X(DestroyDescriptorPool) \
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
enum { IMG_KNOWN = 1, IMG_SMALL = 2, IMG_SWAP = 4, IMG_SOURCE = 8 };   // SOURCE: can be drawn to the screen, size in v[1]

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
    bool in_pass;
    // Buffer ranges touched by copies since the last barrier between transfers. xany: some transfer is not in the list.
    bool xany; uint16_t nr;
    struct { uint64_t buf, lo, hi; bool write; } r[128];
    VkImage scr; bool drew, had_pass;   // see "screen": the swapchain image that is set up for drawing
    uint64_t first, last; bool sent;   // see "depth clears": when this buffer dealt with depth images, and whether it was submitted
} cb_t;

// Set when something appears that this model does not cover (storage writes, compute): every barrier is full from then on.
static atomic_bool g_strict;
static struct { atomic_uint in, out, passes, copies, pipelines, renamed, cl_free, cl_done, pixwaits; atomic_ullong bytes, gpu_ns, alloc_ns; } st;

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
static void xfer_barrier(VkCommandBuffer c, cb_t* s, uint8_t which) {
    uint8_t p = s->pend[D_XFER] & which;
    if (!p) return;
    if (cfg.stats && p & (W_ATT | W_SMALL)) atomic_fetch_add_explicit(&st.pixwaits, 1, memory_order_relaxed);
    VkMemoryBarrier2 b = MB(src_stages(p), ST_XFER); emit(c, 1, &b); s->pend[D_XFER] &= ~p;
    if (p & (W_XFER | W_OTHER)) { s->nr = 0; s->xany = false; }   // everything in the list is ordered before what follows
}
static void before_xfer(VkCommandBuffer c, cb_t* s) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.copies, 1, memory_order_relaxed);
    if (!s) return;
    if (cfg.broken) s->pend[D_XFER] = 0;
    xfer_barrier(c, s, 0xff);
    s->seen |= W_XFER; s->xany = true;
}
// Overlapping frames. A tile-based GPU can work on the geometry of the next frame while it still draws the pixels of this one.
// The game's full barriers prevent that: the uploads at the start of a frame wait for all earlier pixels, and the geometry waits
// for the uploads. But most uploads go to buffers that no fragment shader can read. Vulkan makes the application say so, in the
// usage of the buffer and in the stages of every descriptor binding. Those uploads only wait for earlier geometry and copies.
// Pixels before transfers are therefore not ordered at the end of a command buffer. Every command buffer starts with that debt
// instead, and the first transfer that needs it pays. This does not depend on the order in which buffers are recorded.
//
// This only works because the finished picture is drawn to the screen instead of copied, see "screen". A barrier between pixels
// and transfers in front of a copy would hold back the uploads behind it as well, for every kind of transfer stage.
#define W_PIXELS (W_ATT | W_SMALL)
enum { BUF_GEOM = 1, BUF_TEXEL = 2 };   // no fragment shader can read it; the same unless some layout shows texel buffers to them
static map_t m_buf = MAP;
static atomic_bool g_frag_texel;
static void buf_track(VkBuffer b, const VkBufferCreateInfo* i) {   // i: what the application asked for
    const VkBufferUsageFlags geom = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (!cfg.overlap || i->pNext || i->flags || i->usage & ~(geom | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT)) return;
    map_put(&m_buf, (uint64_t)b, i->usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT ? BUF_TEXEL : BUF_GEOM);
}
static bool frag_reads(VkBuffer b) {
    uint64_t k = map_get(&m_buf, (uint64_t)b);
    return !(k == BUF_GEOM || (k == BUF_TEXEL && !atomic_load_explicit(&g_frag_texel, memory_order_relaxed)));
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
        uint8_t must = s->pend[D_XFER] & ~W_XFER;
        if (cfg.overlap && must & W_PIXELS && !frag_reads(dst)) must &= ~W_PIXELS;   // stays owed to the next transfer that needs it
        bool wait = !cfg.copies || must || s->xany;
        for (uint32_t k = 0; k < n && !wait; k++)
            wait = overlaps(s, (uint64_t)src, r[k].srcOffset, r[k].srcOffset + r[k].size, false) || overlaps(s, (uint64_t)dst, r[k].dstOffset, r[k].dstOffset + r[k].size, true);
        if (wait) xfer_barrier(c, s, must | W_XFER);   // otherwise the barrier stays owed to the next transfer that needs it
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
static void flush_end(VkCommandBuffer c, cb_t* s) {   // the end of a command buffer: pixels before transfers stay owed, see above
    if (!s) return;
    if (!cfg.overlap || atomic_load_explicit(&g_strict, memory_order_relaxed)) { flush(c, s); return; }
    VkMemoryBarrier2 b[3]; uint32_t n = 0;
    uint8_t g = s->pend[D_GEOM] & (W_XFER | W_SMALL | W_OTHER), f = s->pend[D_FRAG], x = s->pend[D_XFER] & ~W_PIXELS;
    if (g) b[n++] = MB(src_stages(g), ST_GEOM);
    if (f) b[n++] = MB(src_stages(f), ST_FRAG);
    if (x) b[n++] = MB(src_stages(x), ST_XFER | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    emit(c, n, b);
    memset(s->pend, 0, sizeof s->pend);
}
static void unmodelled(VkCommandBuffer c, cb_t* s) { if (s) { flush(c, s); s->seen |= W_OTHER; } }

// ---------------------------------------------------------------- screen
// The game copies the finished picture to the swapchain image with vkCmdBlitImage, upside down. The same is done here by drawing
// one triangle that fetches every texel, which is fragment work like everything else in a frame. The result is the same to the
// bit. Anything unexpected (another size, format or use) turns this off and the copy goes through as it is.
typedef struct { uint32_t w, h; VkImageView view; VkFramebuffer fb; } scr_t;
typedef struct { VkImageView view; VkDescriptorSet set; } src_t;
static map_t m_scr = MAP, m_src = MAP;
static struct { pthread_mutex_t m; VkDevice dev; bool ready; atomic_bool off, used; VkRenderPass rp; VkDescriptorSetLayout dl; VkPipelineLayout pl; VkPipeline p; VkDescriptorPool pool; } sc = {.m = PTHREAD_MUTEX_INITIALIZER};
#define SCREEN_FORMAT VK_FORMAT_R8G8B8A8_UNORM

static void screen_off(const char* why) { if (cfg.overlap && !atomic_exchange(&sc.off, true)) LOG("screen: %s, copying the picture from now on", why); }
static bool screen_view(VkImage i, VkImageView* v) {
    VkImageViewCreateInfo w = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = SCREEN_FORMAT, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return r_CreateImageView(sc.dev, &w, NULL, v) == VK_SUCCESS;
}
static bool screen_setup(void) {
    if (sc.ready) return true;
    VkAttachmentDescription ad = {0, SCREEN_FORMAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference ar = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}; VkSubpassDescription sd = {.colorAttachmentCount = 1, .pColorAttachments = &ar}; VkRenderPassCreateInfo rc = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ad, .subpassCount = 1, .pSubpasses = &sd};
    VkDescriptorSetLayoutBinding lb = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL}; VkDescriptorSetLayoutCreateInfo lc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &lb};
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16}; VkDescriptorPoolCreateInfo pc_ = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, .maxSets = 16, .poolSizeCount = 1, .pPoolSizes = &ps};
    if (r_CreateRenderPass(sc.dev, &rc, NULL, &sc.rp) || r_CreateDescriptorSetLayout(sc.dev, &lc, NULL, &sc.dl) || r_CreateDescriptorPool(sc.dev, &pc_, NULL, &sc.pool)) return false;
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4}; VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sc.dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (r_CreatePipelineLayout(sc.dev, &li, NULL, &sc.pl)) return false;
    VkShaderModuleCreateInfo mi[2] = {{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof screen_vert, .pCode = screen_vert}, {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof screen_frag, .pCode = screen_frag}}; VkShaderModule m[2] = {0};
    VkResult r = r_CreateShaderModule(sc.dev, &mi[0], NULL, &m[0]); if (!r) r = r_CreateShaderModule(sc.dev, &mi[1], NULL, &m[1]);
    VkPipelineShaderStageCreateInfo st_[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = m[0], .pName = "main"}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = m[1], .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}; VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1}; VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1}; VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 15}; VkPipelineColorBlendStateCreateInfo bs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba}; VkDynamicState dy[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}; VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dy};
    VkGraphicsPipelineCreateInfo gc = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = st_, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &bs, .pDynamicState = &ds, .layout = sc.pl, .renderPass = sc.rp};
    if (!r) r = r_CreateGraphicsPipelines(sc.dev, VK_NULL_HANDLE, 1, &gc, NULL, &sc.p);
    for (int k = 0; k < 2; k++) if (m[k]) r_DestroyShaderModule(sc.dev, m[k], NULL);
    return sc.ready = r == VK_SUCCESS;
}
static bool screen_target(scr_t* t, VkImage i) {
    if (t->fb) return true;
    if (!t->view && !screen_view(i, &t->view)) return false;
    VkFramebufferCreateInfo fc = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = sc.rp, .attachmentCount = 1, .pAttachments = &t->view, .width = t->w, .height = t->h, .layers = 1};
    return r_CreateFramebuffer(sc.dev, &fc, NULL, &t->fb) == VK_SUCCESS;
}
static src_t* screen_source(VkImage i) {
    src_t* x = (src_t*)map_get(&m_src, (uint64_t)i);
    if (x || !(x = calloc(1, sizeof *x))) return x;
    VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = sc.pool, .descriptorSetCount = 1, .pSetLayouts = &sc.dl};
    if (!screen_view(i, &x->view) || r_AllocateDescriptorSets(sc.dev, &da, &x->set) || !map_put(&m_src, (uint64_t)i, (uint64_t)x)) { if (x->view) r_DestroyImageView(sc.dev, x->view, NULL); if (x->set) r_FreeDescriptorSets(sc.dev, sc.pool, 1, &x->set); free(x); return NULL; }
    VkDescriptorImageInfo ii = {VK_NULL_HANDLE, x->view, VK_IMAGE_LAYOUT_GENERAL}; VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = x->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &ii};
    r_UpdateDescriptorSets(sc.dev, 1, &w, 0, NULL);
    return x;
}
static void screen_image(VkImage i, const VkImageCreateInfo* ci) {   // a swapchain image that got our extra usage
    scr_t* t = calloc(1, sizeof *t); if (!t) return;
    t->w = ci->extent.width; t->h = ci->extent.height;
    if (!map_put(&m_scr, (uint64_t)i, (uint64_t)t)) free(t);
}
static void screen_image_gone(VkImage i) {
    if (!cfg.overlap) return;
    pthread_mutex_lock(&sc.m);
    scr_t* t = (scr_t*)map_del(&m_scr, (uint64_t)i); src_t* x = (src_t*)map_del(&m_src, (uint64_t)i);
    if (t) { if (t->fb) r_DestroyFramebuffer(sc.dev, t->fb, NULL); if (t->view) r_DestroyImageView(sc.dev, t->view, NULL); free(t); }
    if (x) { r_FreeDescriptorSets(sc.dev, sc.pool, 1, &x->set); r_DestroyImageView(sc.dev, x->view, NULL); free(x); }
    pthread_mutex_unlock(&sc.m);
}
static void screen_device(VkDevice d, bool gone) {
    pthread_mutex_lock(&sc.m);
    if (!gone) { if (sc.dev) screen_off("a second device"); else sc.dev = d; }
    else if (d == sc.dev) {   // images, and with them views and sets, are gone already
        if (sc.p) r_DestroyPipeline(d, sc.p, NULL);
        if (sc.pl) r_DestroyPipelineLayout(d, sc.pl, NULL);
        if (sc.pool) r_DestroyDescriptorPool(d, sc.pool, NULL);
        if (sc.dl) r_DestroyDescriptorSetLayout(d, sc.dl, NULL);
        if (sc.rp) r_DestroyRenderPass(d, sc.rp, NULL);
        sc.dev = VK_NULL_HANDLE; sc.ready = false; sc.p = VK_NULL_HANDLE; sc.pl = VK_NULL_HANDLE; sc.pool = VK_NULL_HANDLE; sc.dl = VK_NULL_HANDLE; sc.rp = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&sc.m);
}
static void screen_emit(VkCommandBuffer c, VkImage i, VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da, VkImageLayout from, VkImageLayout to, const VkMemoryBarrier2* m) {
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, ss, sa, ds, da, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, i, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = m ? 1 : 0, .pMemoryBarriers = m, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    r_CmdPipelineBarrier2(c, &d);
}
#define COL VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define COL_RW (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT)
// Something other than the expected copy happens to the image: give it the layout the application thinks it has.
static void screen_undo(VkCommandBuffer c, cb_t* s) {
    screen_emit(c, s->scr, COL, COL_RW, ST_XFER, ACC_RW, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, NULL);
    s->scr = VK_NULL_HANDLE; screen_off("not the expected copy");
}
static void screen_touch(VkCommandBuffer c, cb_t* s, VkImage i) { if (s && s->scr && s->scr == i) screen_undo(c, s); }
// The two layout changes around the copy. d has one image barrier, for a swapchain image, that comes from nothing or a transfer.
static bool screen_barrier(VkCommandBuffer c, cb_t* s, const VkDependencyInfo* d) {
    const VkImageMemoryBarrier2* b = d->pImageMemoryBarriers;
    if (!cfg.overlap) return false;
    if (s->scr == b->image && s->drew && b->oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        // Presenting waits for a semaphore that is signalled after the fragment stages, see h_QueueSubmit2. What the application
        // orders here is the copy: it wrote the image, that is this barrier, and read the picture, which later passes overwrite.
        VkMemoryBarrier2 m = MB(ST_FRAG, ST_FRAG);
        screen_emit(c, b->image, COL, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, ST_FRAG, b->newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ? 0 : ACC_RW, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, b->newLayout, &m);
        for (int k = 0; k < D_COUNT; k++) s->pend[k] |= s->seen & W_XFER;   // copies before it in this command buffer
        s->pend[D_XFER] |= W_ATT; s->scr = VK_NULL_HANDLE;
        return true;
    }
    if (s->scr == b->image) { screen_undo(c, s); return false; }
    if (s->scr || s->had_pass || d->memoryBarrierCount || b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED || b->newLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        || b->srcQueueFamilyIndex != b->dstQueueFamilyIndex || atomic_load_explicit(&sc.off, memory_order_relaxed) || atomic_load_explicit(&g_strict, memory_order_relaxed)) return false;
    pthread_mutex_lock(&sc.m);
    scr_t* t = (scr_t*)map_get(&m_scr, (uint64_t)b->image); bool ok = t && screen_setup() && screen_target(t, b->image);
    pthread_mutex_unlock(&sc.m);
    if (!ok) { screen_off("cannot draw to it"); return false; }
    // The wait for the swapchain image happens at the colour output stage then, so the first transition starts from there.
    screen_emit(c, b->image, COL, 0, COL, COL_RW, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, NULL);
    s->scr = b->image; atomic_store(&sc.used, true);
    return true;
}
enum { CL_READ, CL_WRITE, CL_GONE };   // what a command does with an image; GONE: its old contents do not matter
static void cl_touch(VkCommandBuffer c, cb_t* s, VkImage i, int how);
static bool screen_draw(VkCommandBuffer c, cb_t* s, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageBlit* r) {
    if (!s || !s->scr || s->scr != b) return false;
    uint64_t v[3] = {0}; scr_t* t = (scr_t*)map_get(&m_scr, (uint64_t)b); map_get3(&m_image, (uint64_t)a, v);
    const VkImageSubresourceLayers* l = &r->srcSubresource; const VkOffset3D *p = r->srcOffsets, *q = r->dstOffsets;
    bool ok = !s->drew && t && n == 1 && al == VK_IMAGE_LAYOUT_GENERAL && bl == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && (v[0] & IMG_SOURCE) && v[1] == ((uint64_t)t->w << 32 | t->h)
        && l->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !l->mipLevel && !l->baseArrayLayer && l->layerCount == 1 && !memcmp(l, &r->dstSubresource, sizeof *l)
        && !p[0].x && !p[0].y && !p[0].z && p[1].x == (int)t->w && p[1].y == (int)t->h && p[1].z == 1 && !q[0].x && q[1].x == (int)t->w && !q[0].z && q[1].z == 1
        && ((!q[0].y && q[1].y == (int)t->h) || (q[0].y == (int)t->h && !q[1].y));
    pthread_mutex_lock(&sc.m);
    src_t* x = ok ? screen_source(a) : NULL;
    pthread_mutex_unlock(&sc.m);
    if (!x) { screen_undo(c, s); return false; }
    cl_touch(c, s, a, CL_READ);
    before_pass(c, s);
    int32_t flip = q[0].y ? (int32_t)t->h : 0; VkRect2D area = {{0, 0}, {t->w, t->h}}; VkViewport vp = {0, 0, t->w, t->h, 0, 1};
    VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = sc.rp, .framebuffer = t->fb, .renderArea = area};
    r_CmdBeginRenderPass(c, &rb, VK_SUBPASS_CONTENTS_INLINE); r_CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.p); r_CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pl, 0, 1, &x->set, 0, NULL);
    r_CmdSetViewport(c, 0, 1, &vp); r_CmdSetScissor(c, 0, 1, &area); r_CmdPushConstants(c, sc.pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &flip); r_CmdDraw(c, 3, 1, 0, 0); r_CmdEndRenderPass(c);
    s->drew = true;
    static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("screen: the finished picture is drawn, frames overlap");
    return true;
}

// ---------------------------------------------------------------- full-screen clears
// The game clears the whole depth image with a command of its own before it draws the hand, again before the GUI (which has no
// depth attachment at all) and once more in menus. Each one costs the GPU about 1.5 ms. A render pass can clear for nothing
// when it starts, and the world pass of the next frame does. So a clear is only noted down ("owed") and then:
//   - dropped, when another clear or a render pass that does not load the old content comes next,
//   - merged into the next render pass that loads the whole image, by starting a twin of that pass with loadOp CLEAR,
//   - carried out right before anything else that could see the image: copies, partial passes, layout changes, shaders.
// The mask that keeps water out of boats is cleared every frame although nothing was drawn into it since the last time. The
// terrain shader of the frame before reads it, so that clear would also make everything wait for the pixels of that frame. A
// clear to the value an image is known to hold is skipped.
// Both notes outlive command buffers, so those have to be submitted in the order they were recorded. The game does that.
// submit_order() checks it and turns this off for good if it is ever not the case.
typedef struct att { uint64_t img; uint32_t w, h; VkImageAspectFlags aspect; bool owed, known, used; VkImageLayout layout; VkClearValue val; atomic_bool sampled; struct att* next; } att_t;   // val: owed, or known to be there
typedef struct { uint32_t n, w, h; att_t* a[8]; } attfb_t;                                    // NULL: not tracked
typedef struct { uint32_t n, over, nl; uint8_t load[2]; VkRenderPass twin[4]; } rp_t;         // over: bits of attachments that do not load; twin[bits of load[]]: those are cleared
static map_t m_att = MAP, m_attview = MAP, m_attfb = MAP, m_rp = MAP;
static struct { pthread_mutex_t m; att_t *owed[8], *unused; uint32_t n; uint64_t clock, submitted; atomic_bool off; } cl = {.m = PTHREAD_MUTEX_INITIALIZER};
static void clears_off(const char* why) { if (cfg.clears && !atomic_exchange(&cl.off, true)) LOG("clears: %s, leaving them alone from now on", why); }
static bool depth_only(VkFormat f) { return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32; }
static VkImageAspectFlags cl_aspect(VkFormat f) { return depth_only(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : f >= VK_FORMAT_D16_UNORM && f <= VK_FORMAT_D32_SFLOAT_S8_UINT ? 0 : VK_IMAGE_ASPECT_COLOR_BIT; }   // 0: has stencil, not handled
static void cl_saved(void) { if (cfg.stats) atomic_fetch_add_explicit(&st.cl_free, 1, memory_order_relaxed); }
static void cl_stamp(cb_t* s, att_t* a) { if (a) a->used = true;  s->last = ++cl.clock; if (!s->first) s->first = s->last; }
static void cl_forget(att_t* a) {
    if (!a->owed) return;
    a->owed = false;
    for (uint32_t k = 0; k < cl.n; k++) if (cl.owed[k] == a) { cl.owed[k] = cl.owed[--cl.n]; break; }
}
static void cl_run(VkCommandBuffer c, cb_t* s, att_t* a) {   // outside render passes only
    VkImageSubresourceRange r = {a->aspect, 0, 1, 0, 1}; VkMemoryBarrier2 all = MB(ST_ALL, ST_ALL);
    bool strict = !s || atomic_load_explicit(&g_strict, memory_order_relaxed);
    if (strict) emit(c, 1, &all); else before_xfer(c, s);
    if (a->aspect == VK_IMAGE_ASPECT_DEPTH_BIT) r_CmdClearDepthStencilImage(c, (VkImage)a->img, a->layout, &a->val.depthStencil, 1, &r); else r_CmdClearColorImage(c, (VkImage)a->img, a->layout, &a->val.color, 1, &r);
    if (strict) emit(c, 1, &all); else for (int i = 0; i < D_COUNT; i++) s->pend[i] |= W_XFER;   // the application's own barrier is already behind us
    cl_forget(a); a->known = true;
    if (cfg.stats) atomic_fetch_add_explicit(&st.cl_done, 1, memory_order_relaxed);
}
static void cl_run_all(VkCommandBuffer c, cb_t* s) {
    if (!cfg.clears) return;
    pthread_mutex_lock(&cl.m);
    if (cl.n) { if (s) cl_stamp(s, NULL); while (cl.n) cl_run(c, s, cl.owed[0]); }
    pthread_mutex_unlock(&cl.m);
}
// Before a command that names an image.
static void cl_touch(VkCommandBuffer c, cb_t* s, VkImage i, int how) {
    att_t* a = cfg.clears ? (att_t*)map_get(&m_att, (uint64_t)i) : NULL;
    if (!a) return;
    pthread_mutex_lock(&cl.m);
    // The game records the first layout change of a new image in a command buffer of its own, which it submits before the one it
    // is working on. Nothing used the image before, so moving that forward changes nothing.
    if (how == CL_GONE && !a->used) { pthread_mutex_unlock(&cl.m); return; }
    if (s) cl_stamp(s, a);
    if (a->owed) { if (how == CL_GONE) cl_forget(a); else cl_run(c, s, a); }
    if (how != CL_READ) a->known = false;
    pthread_mutex_unlock(&cl.m);
}
static bool cl_defer(cb_t* s, VkImage i, VkImageLayout l, const VkClearValue* v, uint32_t n, const VkImageSubresourceRange* r) {   // true: nothing to do now
    att_t* a = cfg.clears ? (att_t*)map_get(&m_att, (uint64_t)i) : NULL;
    if (!a || !n) return false;
    pthread_mutex_lock(&cl.m);
    if (s) cl_stamp(s, a);
    if (a->owed) { cl_saved(); cl_forget(a); }   // a tracked image has one mip level, one layer and one aspect: this clear replaces the one before
    bool ok = s && n == 1 && r->aspectMask == a->aspect && l == VK_IMAGE_LAYOUT_GENERAL && cl.n < sizeof cl.owed / sizeof *cl.owed
              && !atomic_load_explicit(&cl.off, memory_order_relaxed) && !atomic_load_explicit(&g_strict, memory_order_relaxed);
    if (ok && a->known && !memcmp(&a->val, v, sizeof *v)) cl_saved();
    else { a->known = false; if (ok) { a->owed = true; a->layout = l; a->val = *v; cl.owed[cl.n++] = a; } }
    pthread_mutex_unlock(&cl.m);
    return ok;
}
// Returns the pass to begin: the application's own, or its twin that clears.
static const VkRenderPassBeginInfo* cl_pass(VkCommandBuffer c, cb_t* s, const VkRenderPassBeginInfo* i, VkRenderPassBeginInfo* out, VkClearValue v[8]) {
    if (!cfg.clears) return i;
    attfb_t* f = (attfb_t*)map_get(&m_attfb, (uint64_t)i->framebuffer); rp_t* p = (rp_t*)map_get(&m_rp, (uint64_t)i->renderPass);
    if (!f) { clears_off("unknown framebuffer"); cl_run_all(c, s); return i; }
    if (p && p->n != f->n) p = NULL;
    pthread_mutex_lock(&cl.m);
    if (s) cl_stamp(s, NULL);
    bool full = !i->renderArea.offset.x && !i->renderArea.offset.y && i->renderArea.extent.width == f->w && i->renderArea.extent.height == f->h; uint32_t bits = 0; att_t* m[2];
    for (uint32_t k = 0; k < f->n; k++) {
        att_t* a = f->a[k]; if (!a) continue;
        a->used = true;
        if (a->owed) {
            bool whole = p && full && f->w == a->w && f->h == a->h; uint32_t j = 0; while (p && j < p->nl && p->load[j] != k) j++;
            if (whole && p->over >> k & 1) { cl_forget(a); cl_saved(); }
            else if (whole && j < p->nl) { bits |= 1u << j; m[j] = a; }
            else cl_run(c, s, a);
        }
        a->known = false;   // the pass draws into it
    }
    if (bits && p->twin[bits]) {
        for (uint32_t k = 0; k < p->n; k++) v[k] = k < i->clearValueCount ? i->pClearValues[k] : (VkClearValue){0};
        for (uint32_t j = 0; j < 2; j++) if (bits >> j & 1) { v[p->load[j]] = m[j]->val; cl_forget(m[j]); cl_saved(); }
        *out = *i; out->renderPass = p->twin[bits]; out->clearValueCount = p->n; out->pClearValues = v; i = out;
        static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("clears: merged into render passes");
    } else for (uint32_t j = 0; j < 2; j++) if (bits >> j & 1) { cl_run(c, s, m[j]); m[j]->known = false; }
    for (uint32_t k = 0; k < cl.n;) if (atomic_load_explicit(&cl.owed[k]->sampled, memory_order_relaxed)) cl_run(c, s, cl.owed[k]); else k++;   // this pass may read it
    pthread_mutex_unlock(&cl.m);
    return i;
}
static void cl_drawn(VkImageView v) { att_t* a = v ? (att_t*)map_get(&m_attview, (uint64_t)v) : NULL; if (a) { pthread_mutex_lock(&cl.m); a->known = false; pthread_mutex_unlock(&cl.m); } }
// A buffer that is begun again without having been submitted takes its share of the bookkeeping with it.
static void cl_begin(cb_t* s, const VkCommandBufferBeginInfo* i) {
    if (!cfg.clears || !s) return;
    if (s->first && !s->sent) clears_off("a command buffer was thrown away");
    if (i && !(i->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)) clears_off("command buffers are reused");
}
static void submit_order(uint32_t n, const VkCommandBuffer* c, const VkCommandBufferSubmitInfo* c2) {
    for (uint32_t k = 0; k < n; k++) {
        cb_t* s = cb_of(c ? c[k] : c2[k].commandBuffer);
        if (!s || !s->first) continue;
        pthread_mutex_lock(&cl.m);
        bool bad = s->sent || s->first <= cl.submitted; if (s->last > cl.submitted) cl.submitted = s->last; s->sent = true;
        pthread_mutex_unlock(&cl.m);
        if (bad) clears_off("command buffers are submitted out of order");
    }
}
static void cl_image(const VkImageCreateInfo* i, VkImage img) {
    if (!cfg.clears || !cl_aspect(i->format) || !(i->usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) || !(i->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || (i->usage & VK_IMAGE_USAGE_STORAGE_BIT)
        || i->flags || i->imageType != VK_IMAGE_TYPE_2D || i->mipLevels != 1 || i->arrayLayers != 1 || i->samples != VK_SAMPLE_COUNT_1_BIT || i->sharingMode != VK_SHARING_MODE_EXCLUSIVE) return;
    for (const VkBaseInStructure* p = i->pNext; p; p = p->pNext) if (p->sType != VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) return;
    pthread_mutex_lock(&cl.m);
    att_t* a = cl.unused; if (a) cl.unused = a->next;
    pthread_mutex_unlock(&cl.m);
    if (!a && !(a = malloc(sizeof *a))) return;
    memset(a, 0, sizeof *a); a->img = (uint64_t)img; a->aspect = cl_aspect(i->format); a->w = i->extent.width; a->h = i->extent.height;
    if (!map_put(&m_att, (uint64_t)img, (uint64_t)a)) free(a);
}
static void cl_image_gone(VkImage i) {
    att_t* a = cfg.clears ? (att_t*)map_del(&m_att, (uint64_t)i) : NULL;
    if (!a) return;
    pthread_mutex_lock(&cl.m);
    cl_forget(a); a->next = cl.unused; cl.unused = a;   // reused, never freed: old views may still point here
    pthread_mutex_unlock(&cl.m);
}
static void cl_framebuffer(const VkFramebufferCreateInfo* i, VkFramebuffer fb) {
    if (!cfg.clears || i->attachmentCount > 8) return;
    attfb_t* f = calloc(1, sizeof *f); if (!f) return;
    f->n = i->attachmentCount; f->w = i->width; f->h = i->height;
    for (uint32_t k = 0; k < f->n; k++) f->a[k] = (att_t*)map_get(&m_attview, (uint64_t)i->pAttachments[k]);
    if (!map_put(&m_attfb, (uint64_t)fb, (uint64_t)f)) free(f);
}
// For up to two attachments that load: the same pass with loadOp CLEAR for one or both. Passes that differ only in load
// operations are compatible, so the application's framebuffers and pipelines work with all of them.
#define RP_HOOK(name, info, desc) \
static VKAPI_ATTR VkResult VKAPI_CALL h_##name(VkDevice d, const info* i, const VkAllocationCallbacks* al, VkRenderPass* out) { \
    VkResult r = r_##name(d, i, al, out); \
    if (r != VK_SUCCESS || !cfg.clears || i->attachmentCount > 8) return r; \
    rp_t* p = calloc(1, sizeof *p); desc at[8]; if (!p) return r; \
    p->n = i->attachmentCount; \
    for (uint32_t k = 0; k < p->n; k++) { \
        const desc* t = &i->pAttachments[k]; \
        if (!cl_aspect(t->format)) continue; \
        if (t->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || t->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) p->over |= 1u << k; \
        else if (t->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD && t->initialLayout == VK_IMAGE_LAYOUT_GENERAL && t->finalLayout == VK_IMAGE_LAYOUT_GENERAL && p->nl < 2) p->load[p->nl++] = k; \
    } \
    for (uint32_t bits = 1; bits < 1u << p->nl; bits++) { \
        info ci = *i; memcpy(at, i->pAttachments, p->n * sizeof *at); ci.pAttachments = at; \
        for (uint32_t j = 0; j < p->nl; j++) if (bits >> j & 1) at[p->load[j]].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; \
        if (r_##name(d, &ci, NULL, &p->twin[bits]) != VK_SUCCESS) p->twin[bits] = VK_NULL_HANDLE; \
    } \
    if (!map_put(&m_rp, (uint64_t)*out, (uint64_t)p)) { for (uint32_t k = 0; k < 4; k++) if (p->twin[k]) r_DestroyRenderPass(d, p->twin[k], NULL); free(p); } \
    return r; \
}
RP_HOOK(CreateRenderPass, VkRenderPassCreateInfo, VkAttachmentDescription)
RP_HOOK(CreateRenderPass2, VkRenderPassCreateInfo2, VkAttachmentDescription2)
static VKAPI_ATTR void VKAPI_CALL h_DestroyRenderPass(VkDevice d, VkRenderPass r, const VkAllocationCallbacks* a) {
    rp_t* p = (rp_t*)map_del(&m_rp, (uint64_t)r);
    if (p) for (uint32_t k = 0; k < 4; k++) if (p->twin[k]) r_DestroyRenderPass(d, p->twin[k], NULL);
    free(p); r_DestroyRenderPass(d, r, a);
}

static bool is_screen(VkImage i) { return map_get(&m_image, (uint64_t)i) & IMG_SWAP; }
static bool is_full_barrier(const VkDependencyInfo* d) {
    if (d->pNext || d->memoryBarrierCount != 1 || d->bufferMemoryBarrierCount || d->imageMemoryBarrierCount) return false;
    const VkMemoryBarrier2* m = d->pMemoryBarriers;
    return !m->pNext && (m->srcStageMask & ST_ALL) && (m->dstStageMask & ST_ALL);
}

// Iris puts a barrier with exact stages in front of every copy, clear and pass, on top of the game's full barrier behind each.
// Those can be noted down like full ones: what was recorded since the last full barrier now also comes before the later work
// of the named stages. It may come before more than was asked for, never less. False: something in it is not covered.
static bool note_partial(cb_t* s, const VkDependencyInfo* d) {
    const VkPipelineStageFlags2 geom = ST_GEOM | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
        xfer = ST_XFER | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, both = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, known = geom | ST_FRAG | xfer | both | ST_ALL;
    if (d->pNext || d->imageMemoryBarrierCount || d->bufferMemoryBarrierCount || !d->memoryBarrierCount) return false;
    VkPipelineStageFlags2 to = 0;
    for (uint32_t k = 0; k < d->memoryBarrierCount; k++) {
        const VkMemoryBarrier2* m = &d->pMemoryBarriers[k];
        if (m->pNext || (m->srcStageMask | m->dstStageMask) & ~known) return false;   // compute, the CPU, anything new
        to |= m->dstStageMask;
    }
    if (to & (geom | both | ST_ALL)) s->pend[D_GEOM] |= s->seen;
    if (to & (ST_FRAG | both | ST_ALL)) s->pend[D_FRAG] |= s->seen;
    if (to & (xfer | ST_ALL)) s->pend[D_XFER] |= s->seen;
    return true;
}
static VKAPI_ATTR void VKAPI_CALL h_CmdPipelineBarrier2(VkCommandBuffer c, const VkDependencyInfo* d) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.in, 1, memory_order_relaxed);
    cb_t* s = cb_of(c);
    if (s && s->in_pass) { s->seen |= W_OTHER; r_CmdPipelineBarrier2(c, d); return; }   // between draws of one pass; nothing of ours may go here
    if (s && is_full_barrier(d)) {
        if (atomic_load_explicit(&g_strict, memory_order_relaxed)) {
            r_CmdPipelineBarrier2(c, d);
            s->seen = 0; memset(s->pend, 0, sizeof s->pend); s->nr = 0; s->xany = false;
            return;
        }
        for (int i = 0; i < D_COUNT; i++) s->pend[i] |= s->seen;   // emitted lazily, once the consumer is known
        s->seen = 0;
        return;
    }
    if (s && !atomic_load_explicit(&g_strict, memory_order_relaxed) && note_partial(s, d)) return;
    for (uint32_t k = 0; k < d->imageMemoryBarrierCount; k++) cl_touch(c, s, d->pImageMemoryBarriers[k].image, d->pImageMemoryBarriers[k].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? CL_GONE : CL_READ);
    if (s && d->imageMemoryBarrierCount == 1 && !d->bufferMemoryBarrierCount && is_screen(d->pImageMemoryBarriers->image)
          && !(d->pImageMemoryBarriers->srcStageMask & ~ST_XFER)) {
        // Swapchain transition around the final blit. The acquire wait now happens at the transfer stage, so the first
        // transition (source stage NONE) has to start from there.
        VkImageMemoryBarrier2 ib = *d->pImageMemoryBarriers; VkDependencyInfo di = *d; di.pImageMemoryBarriers = &ib;
        ib.srcStageMask |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        if (screen_barrier(c, s, d)) return;
        before_xfer(c, s);
        r_CmdPipelineBarrier2(c, &di);
        if (d->memoryBarrierCount && (ib.dstStageMask & ST_ALL)) s->seen &= ~W_XFER;   // behind the copy: this one covers it
        return;
    }
    if (s) unmodelled(c, s);
    r_CmdPipelineBarrier2(c, d);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags f,
        uint32_t mn, const VkMemoryBarrier* m, uint32_t bn, const VkBufferMemoryBarrier* bb, uint32_t in, const VkImageMemoryBarrier* ib) {
    cb_t* s = cb_of(c);
    if (s && s->in_pass) { s->seen |= W_OTHER; r_CmdPipelineBarrier(c, a, b, f, mn, m, bn, bb, in, ib); return; }
    for (uint32_t k = 0; k < in; k++) cl_touch(c, s, ib[k].image, ib[k].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? CL_GONE : CL_READ);
    unmodelled(c, s);
    r_CmdPipelineBarrier(c, a, b, f, mn, m, bn, bb, in, ib);
}

static void pass_begin(VkCommandBuffer c, bool small) {
    if (cfg.stats) atomic_fetch_add_explicit(&st.passes, 1, memory_order_relaxed);
    cb_t* s = cb_of(c);
    if (!s) return;
    before_pass(c, s); s->had_pass = true;
    s->rp_kind = small ? W_SMALL : W_ATT; s->in_pass = true;
}
static void pass_end(VkCommandBuffer c) { cb_t* s = cb_of(c); if (s) { s->seen |= s->rp_kind | W_GEOM; s->in_pass = false; } }
static bool fb_small(const VkRenderPassBeginInfo* i) {
    // Unknown and imageless framebuffers count as small, which is the conservative choice.
    return !i->framebuffer || !(map_get(&m_fb, (uint64_t)i->framebuffer) & IMG_KNOWN) || (map_get(&m_fb, (uint64_t)i->framebuffer) & IMG_SMALL);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRenderPass2(VkCommandBuffer c, const VkRenderPassBeginInfo* i, const VkSubpassBeginInfo* b) { VkRenderPassBeginInfo x; VkClearValue v[8]; i = cl_pass(c, cb_of(c), i, &x, v); pass_begin(c, fb_small(i)); r_CmdBeginRenderPass2(c, i, b); }
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRenderPass(VkCommandBuffer c, const VkRenderPassBeginInfo* i, VkSubpassContents b) { VkRenderPassBeginInfo x; VkClearValue v[8]; i = cl_pass(c, cb_of(c), i, &x, v); pass_begin(c, fb_small(i)); r_CmdBeginRenderPass(c, i, b); }
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRenderPass2(VkCommandBuffer c, const VkSubpassEndInfo* e) { r_CmdEndRenderPass2(c, e); pass_end(c); }
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRenderPass(VkCommandBuffer c) { r_CmdEndRenderPass(c); pass_end(c); }
static VKAPI_ATTR void VKAPI_CALL h_CmdBeginRendering(VkCommandBuffer c, const VkRenderingInfo* i) {
    cl_run_all(c, cb_of(c));
    if (cfg.clears) { for (uint32_t k = 0; k < i->colorAttachmentCount; k++) { cl_drawn(i->pColorAttachments[k].imageView); cl_drawn(i->pColorAttachments[k].resolveImageView); } if (i->pDepthAttachment) { cl_drawn(i->pDepthAttachment->imageView); cl_drawn(i->pDepthAttachment->resolveImageView); } }
    pass_begin(c, i->renderArea.extent.width <= 256 || i->renderArea.extent.height <= 256);
    r_CmdBeginRendering(c, i);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdEndRendering(VkCommandBuffer c) { r_CmdEndRendering(c); pass_end(c); }

#define XFER_I(name, params, args, touch) static VKAPI_ATTR void VKAPI_CALL h_##name params { cb_t* s_ = cb_of(c); touch; before_xfer(c, s_); r_##name args; }
#define BLIT(name, params, args, touch, draw) static VKAPI_ATTR void VKAPI_CALL h_##name params { cb_t* s_ = cb_of(c); if (draw) return; touch; before_xfer(c, s_); r_##name args; }
#define XFER(name, params, args) XFER_I(name, params, args, (void)0)
#define T(i) cl_touch(c, s_, i, CL_READ)
#define TW(i) (screen_touch(c, s_, i), cl_touch(c, s_, i, CL_WRITE))
XFER_I(CmdCopyImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageCopy* r), (c, a, al, b, bl, n, r), T(a); TW(b))
BLIT(CmdBlitImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageBlit* r, VkFilter f), (c, a, al, b, bl, n, r, f), T(a); TW(b), screen_draw(c, s_, a, al, b, bl, n, r))
XFER_I(CmdCopyBufferToImage, (VkCommandBuffer c, VkBuffer a, VkImage b, VkImageLayout bl, uint32_t n, const VkBufferImageCopy* r), (c, a, b, bl, n, r), TW(b))
XFER_I(CmdCopyImageToBuffer, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkBuffer b, uint32_t n, const VkBufferImageCopy* r), (c, a, al, b, n, r), T(a))
static VKAPI_ATTR void VKAPI_CALL h_CmdClearColorImage(VkCommandBuffer c, VkImage a, VkImageLayout l, const VkClearColorValue* v, uint32_t n, const VkImageSubresourceRange* r) {
    cb_t* s = cb_of(c); VkClearValue cv = {.color = *v};
    screen_touch(c, s, a);
    if (cl_defer(s, a, l, &cv, n, r)) return;
    if (cfg.stats) atomic_fetch_add_explicit(&st.cl_done, 1, memory_order_relaxed);
    before_xfer(c, s); r_CmdClearColorImage(c, a, l, v, n, r);
}
static VKAPI_ATTR void VKAPI_CALL h_CmdClearDepthStencilImage(VkCommandBuffer c, VkImage a, VkImageLayout l, const VkClearDepthStencilValue* v, uint32_t n, const VkImageSubresourceRange* r) {
    cb_t* s = cb_of(c);
    VkClearValue cv; memset(&cv, 0, sizeof cv); cv.depthStencil.depth = v->depth;
    if (cl_defer(s, a, l, &cv, n, r)) return;
    if (cfg.stats) atomic_fetch_add_explicit(&st.cl_done, 1, memory_order_relaxed);
    before_xfer(c, s); r_CmdClearDepthStencilImage(c, a, l, v, n, r);
}
XFER_I(CmdResolveImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageResolve* r), (c, a, al, b, bl, n, r), T(a); TW(b))
XFER_I(CmdCopyImage2, (VkCommandBuffer c, const VkCopyImageInfo2* i), (c, i), T(i->srcImage); TW(i->dstImage))
static VKAPI_ATTR void VKAPI_CALL h_CmdBlitImage2(VkCommandBuffer c, const VkBlitImageInfo2* i) {
    cb_t* s_ = cb_of(c); VkImageBlit r = {i->pRegions->srcSubresource, {i->pRegions->srcOffsets[0], i->pRegions->srcOffsets[1]}, i->pRegions->dstSubresource, {i->pRegions->dstOffsets[0], i->pRegions->dstOffsets[1]}};
    if (screen_draw(c, s_, i->srcImage, i->srcImageLayout, i->dstImage, i->dstImageLayout, i->regionCount, &r)) return;
    T(i->srcImage); TW(i->dstImage); before_xfer(c, s_); r_CmdBlitImage2(c, i);
}
XFER_I(CmdCopyBufferToImage2, (VkCommandBuffer c, const VkCopyBufferToImageInfo2* i), (c, i), TW(i->dstImage))
XFER_I(CmdCopyImageToBuffer2, (VkCommandBuffer c, const VkCopyImageToBufferInfo2* i), (c, i), T(i->srcImage))
XFER_I(CmdResolveImage2, (VkCommandBuffer c, const VkResolveImageInfo2* i), (c, i), T(i->srcImage); TW(i->dstImage))
XFER(CmdCopyQueryPoolResults, (VkCommandBuffer c, VkQueryPool q, uint32_t f, uint32_t n, VkBuffer b, VkDeviceSize o, VkDeviceSize s, VkQueryResultFlags fl), (c, q, f, n, b, o, s, fl))

static VKAPI_ATTR void VKAPI_CALL h_CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { go_strict("compute"); cl_run_all(c, cb_of(c)); unmodelled(c, cb_of(c)); r_CmdDispatch(c, x, y, z); }
static VKAPI_ATTR void VKAPI_CALL h_CmdDispatchIndirect(VkCommandBuffer c, VkBuffer b, VkDeviceSize o) { go_strict("compute"); cl_run_all(c, cb_of(c)); unmodelled(c, cb_of(c)); r_CmdDispatchIndirect(c, b, o); }
static VKAPI_ATTR void VKAPI_CALL h_CmdExecuteCommands(VkCommandBuffer c, uint32_t n, const VkCommandBuffer* p) { cl_run_all(c, cb_of(c)); unmodelled(c, cb_of(c)); r_CmdExecuteCommands(c, n, p); }
static VKAPI_ATTR void VKAPI_CALL h_CmdSetEvent2(VkCommandBuffer c, VkEvent e, const VkDependencyInfo* d) { unmodelled(c, cb_of(c)); r_CmdSetEvent2(c, e, d); }
static VKAPI_ATTR void VKAPI_CALL h_CmdWaitEvents2(VkCommandBuffer c, uint32_t n, const VkEvent* e, const VkDependencyInfo* d) { cl_run_all(c, cb_of(c)); unmodelled(c, cb_of(c)); r_CmdWaitEvents2(c, n, e, d); }

static VKAPI_ATTR VkResult VKAPI_CALL h_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* i, VkCommandBuffer* out) {
    VkResult r = r_AllocateCommandBuffers(d, i, out);
    if (i->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) clears_off("secondary command buffers in use");
    if (r == VK_SUCCESS && cfg.narrow) for (uint32_t k = 0; k < i->commandBufferCount; k++) {
        cb_t* s = (cb_t*)map_get(&m_cmd, (uint64_t)out[k]);
        if (s) { cl_begin(s, NULL); memset(s, 0, sizeof *s); continue; }
        s = calloc(1, sizeof *s);
        if (s && !map_put(&m_cmd, (uint64_t)out[k], (uint64_t)s)) free(s);   // out of memory: this buffer is passed through untouched
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_BeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo* i) {
    cb_t* s = cb_of(c); cl_begin(s, i); if (s) { memset(s, 0, sizeof *s); if (cfg.overlap) s->pend[D_XFER] = W_PIXELS; }
    return r_BeginCommandBuffer(c, i);
}
static VKAPI_ATTR VkResult VKAPI_CALL h_EndCommandBuffer(VkCommandBuffer c) { cb_t* s = cb_of(c); if (s && s->scr) screen_undo(c, s);
    // Work without a barrier behind it: the next command buffer may start with the barrier for it, which this model cannot see.
    if (s && s->seen) for (int k = 0; k < D_COUNT; k++) s->pend[k] |= s->seen;
    flush_end(c, s); return r_EndCommandBuffer(c); }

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
    const VkImageUsageFlags copies = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    bool plain = i->imageType == VK_IMAGE_TYPE_2D && i->mipLevels == 1 && i->arrayLayers == 1 && i->samples == VK_SAMPLE_COUNT_1_BIT && i->format == SCREEN_FORMAT, swap = cfg.overlap_all && plain && i->usage == copies;
    for (const VkBaseInStructure* p = i->pNext; p; p = p->pNext) swap |= p->sType == STYPE_NATIVE_BUFFER;
    VkImageCreateInfo ci = *i; bool draw = swap && cfg.overlap && plain && !(i->usage & ~copies) && d == sc.dev;
    if (draw) ci.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkResult r = r_CreateImage(d, &ci, a, out);
    if (r != VK_SUCCESS && draw) { draw = false; r = r_CreateImage(d, i, a, out); }
    if (r != VK_SUCCESS) return r;
    if (swap) {
        if (i->usage & ~copies) atomic_store(&g_swap_draws, true);
        map_put(&m_image, (uint64_t)*out, IMG_SWAP);
        if (draw) screen_image(*out, i);
        return r;
    }
    if (i->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        map_put3(&m_image, (uint64_t)*out, IMG_KNOWN | (i->extent.width <= 256 || i->extent.height <= 256 ? IMG_SMALL : 0) | (plain && !i->flags && (i->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ? IMG_SOURCE : 0), (uint64_t)i->extent.width << 32 | i->extent.height, 0);
    cl_image(i, *out);
    return r;
}
// What the graphics buffers of the swapchain are allocated for. Android asks before it creates them.
#define COLOR_TOO(u) ((u) | (cfg.overlap && !((u) & ~(VkImageUsageFlags)(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0))
typedef struct { VkStructureType sType; const void* pNext; VkFormat format; VkImageUsageFlags imageUsage; } gralloc3_t;
typedef struct { VkStructureType sType; const void* pNext; VkFormat format; VkImageUsageFlags imageUsage; uint32_t swapchainImageUsage; } gralloc4_t;
static PFN_vkVoidFunction r_gralloc[4];
static VKAPI_ATTR VkResult VKAPI_CALL h_GetSwapchainGrallocUsageANDROID(VkDevice d, VkFormat f, VkImageUsageFlags u, int* o) { return ((VkResult (VKAPI_PTR*)(VkDevice, VkFormat, VkImageUsageFlags, int*))r_gralloc[0])(d, f, COLOR_TOO(u), o); }
static VKAPI_ATTR VkResult VKAPI_CALL h_GetSwapchainGrallocUsage2ANDROID(VkDevice d, VkFormat f, VkImageUsageFlags u, uint32_t su, uint64_t* co, uint64_t* pr) { return ((VkResult (VKAPI_PTR*)(VkDevice, VkFormat, VkImageUsageFlags, uint32_t, uint64_t*, uint64_t*))r_gralloc[1])(d, f, COLOR_TOO(u), su, co, pr); }
static VKAPI_ATTR VkResult VKAPI_CALL h_GetSwapchainGrallocUsage3ANDROID(VkDevice d, const gralloc3_t* i, uint64_t* o) { gralloc3_t x = *i; x.imageUsage = COLOR_TOO(x.imageUsage); return ((VkResult (VKAPI_PTR*)(VkDevice, const gralloc3_t*, uint64_t*))r_gralloc[2])(d, &x, o); }
static VKAPI_ATTR VkResult VKAPI_CALL h_GetSwapchainGrallocUsage4ANDROID(VkDevice d, const gralloc4_t* i, uint64_t* o) { gralloc4_t x = *i; x.imageUsage = COLOR_TOO(x.imageUsage); return ((VkResult (VKAPI_PTR*)(VkDevice, const gralloc4_t*, uint64_t*))r_gralloc[3])(d, &x, o); }
static VKAPI_ATTR void VKAPI_CALL h_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks* a) { map_del(&m_image, (uint64_t)i); cl_image_gone(i); screen_image_gone(i); r_DestroyImage(d, i, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateImageView(VkDevice d, const VkImageViewCreateInfo* i, const VkAllocationCallbacks* a, VkImageView* out) {
    VkResult r = r_CreateImageView(d, i, a, out);
    uint64_t k = map_get(&m_image, (uint64_t)i->image);
    if (r == VK_SUCCESS && k) map_put(&m_view, (uint64_t)*out, k);
    uint64_t t = r == VK_SUCCESS && cfg.clears ? map_get(&m_att, (uint64_t)i->image) : 0;
    if (t && !map_put(&m_attview, (uint64_t)*out, t)) clears_off("out of memory");   // the view would go unnoticed
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks* a) { map_del(&m_view, (uint64_t)v); if (cfg.clears) map_del(&m_attview, (uint64_t)v); r_DestroyImageView(d, v, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo* i, const VkAllocationCallbacks* a, VkFramebuffer* out) {
    VkResult r = r_CreateFramebuffer(d, i, a, out);
    if (r != VK_SUCCESS || (i->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)) return r;
    cl_framebuffer(i, *out);
    uint64_t k = IMG_KNOWN;
    for (uint32_t n = 0; n < i->attachmentCount; n++) {
        uint64_t v = map_get(&m_view, (uint64_t)i->pAttachments[n]);
        if (!(v & IMG_KNOWN) || (v & IMG_SMALL)) k |= IMG_SMALL;
    }
    map_put(&m_fb, (uint64_t)*out, k);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyFramebuffer(VkDevice d, VkFramebuffer f, const VkAllocationCallbacks* a) { map_del(&m_fb, (uint64_t)f); if (cfg.clears) free((void*)map_del(&m_attfb, (uint64_t)f)); r_DestroyFramebuffer(d, f, a); }
static VKAPI_ATTR VkResult VKAPI_CALL h_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* i, const VkAllocationCallbacks* a, VkDescriptorSetLayout* out) {
    for (uint32_t k = 0; k < i->bindingCount; k++) switch (i->pBindings[k].descriptorType) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: go_strict("storage descriptor"); break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: if (i->pBindings[k].stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT) atomic_store(&g_frag_texel, true); break;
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
static _Thread_local hot_t hot_dsl[HOT], hot_ren[HOT], hot_att[HOT];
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
        uint32_t m = w[k].descriptorCount; VkDescriptorType t0 = w[k].descriptorType;
        if (t0 == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || t0 == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || t0 == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {   // shaders may read this depth image
            for (uint32_t j = 0; cfg.clears && j < m; j++) { att_t* x = (att_t*)map_hot(&m_attview, hot_att, (uint64_t)w[k].pImageInfo[j].imageView); if (x && !atomic_load_explicit(&x->sampled, memory_order_relaxed)) atomic_store(&x->sampled, true); }
        } else if (w[k].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || w[k].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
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
    if (r == VK_SUCCESS) { ren_track(*out, &c); buf_track(*out, i); }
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
static map_t m_empty_pc = MAP;   // the application's own pipeline caches that started out empty
static VKAPI_ATTR VkResult VKAPI_CALL h_CreatePipelineCache(VkDevice d, const VkPipelineCacheCreateInfo* i, const VkAllocationCallbacks* a, VkPipelineCache* out) {
    VkResult r = r_CreatePipelineCache(d, i, a, out);
    if (r == VK_SUCCESS && cfg.cache && !i->initialDataSize) map_put(&m_empty_pc, (uint64_t)*out, 1);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL h_DestroyPipelineCache(VkDevice d, VkPipelineCache c, const VkAllocationCallbacks* a) { map_del(&m_empty_pc, (uint64_t)c); r_DestroyPipelineCache(d, c, a); }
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
    // Iris creates an empty cache and never saves it. Ours is used instead, so that shaders survive a restart.
    bool ours = pc && d == pc_dev && (!c || map_get(&m_empty_pc, (uint64_t)c));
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
    map_del(&m_bind, (uint64_t)b); if (cfg.overlap) map_del(&m_buf, (uint64_t)b);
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
    ren_disable("descriptor templates in use"); clears_off("descriptor templates in use"); return r_CreateDescriptorUpdateTemplate(d, i, a, out);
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
    float ps = atomic_exchange(&st.passes, 0) / (float)N, bo = atomic_exchange(&st.out, 0) / (float)N, bi = atomic_exchange(&st.in, 0) / (float)N, rn = atomic_exchange(&st.renamed, 0) / (float)N, cf = atomic_exchange(&st.cl_free, 0) / (float)N, cd = atomic_exchange(&st.cl_done, 0) / (float)N, pw = atomic_exchange(&st.pixwaits, 0) / (float)N;   // LOG may evaluate twice
    LOG("%.0f fps, frame p50 %.1f p95 %.1f p99 %.1f max %.1f ms | all: " SPLIT " | %d over 25 ms: " SPLIT " | %.1f passes, %.1f barriers of %.1f, %.1f renamed, %.1f clears saved, %.1f run, %.1f waits for pixels, %u pipelines%s",
        1000 / a.ms, ms[N / 2], ms[N * 95 / 100], ms[N * 99 / 100], ms[N - 1], PARTS(a), nw, PARTS(w), ps, bo, bi, rn, cf, cd, pw, atomic_load(&st.pipelines), atomic_load(&g_strict) ? " [strict]" : "");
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
    if (cfg.clears) for (uint32_t k = 0; k < n; k++) submit_order(s[k].commandBufferCount, s[k].pCommandBuffers, NULL);
    // A picture that is drawn to the screen starts at the colour output stage, whatever the application waits at.
    enum { MAXB = 8, MAXW = 16 }; VkSubmitInfo si[MAXB]; VkPipelineStageFlags w[MAXW]; uint32_t used = 0;
    if (atomic_load_explicit(&sc.used, memory_order_relaxed)) {
        for (uint32_t k = 0; k < n; k++) used += s[k].waitSemaphoreCount;
        if (n > MAXB || used > MAXW) screen_off("a very large submission");
        else {
            used = 0;
            for (uint32_t k = 0; k < n; k++) { si[k] = s[k]; si[k].pWaitDstStageMask = w + used; for (uint32_t j = 0; j < s[k].waitSemaphoreCount; j++) w[used++] = s[k].pWaitDstStageMask[j] | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; }
            s = si;
        }
    }
    VkResult r = r_QueueSubmit(q, n, s, f);
    if (r == VK_SUCCESS && ren.on) {   // old-style submit: signal our semaphore with an empty batch behind it
        VkSemaphoreSubmitInfo x = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ren.done, .value = ren_submit(q), .stageMask = ST_ALL};
        VkSubmitInfo2 e = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &x};
        r_QueueSubmit2(q, 1, &e, VK_NULL_HANDLE);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL h_QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f) {
    enum { MAXB = 16, MAXS = 48 };
    boost(); count_submit();
    if (cfg.clears) for (uint32_t k = 0; k < n; k++) submit_order(s[k].commandBufferInfoCount, NULL, s[k].pCommandBufferInfos);
    if (!n) return r_QueueSubmit2(q, n, s, f);
    VkSubmitInfo2 si_[MAXB], *si = si_; VkSemaphoreSubmitInfo x_[MAXS], *x = x_; uint32_t total = 1;
    for (uint32_t i = 0; i < n; i++) total += s[i].waitSemaphoreInfoCount + s[i].signalSemaphoreInfoCount;
    void* heap = n > MAXB || total > MAXS ? malloc(n * sizeof *si + total * sizeof *x) : NULL;
    if (heap) { si = heap; x = (VkSemaphoreSubmitInfo*)(si + n); }
    else if (n > MAXB || total > MAXS) return VK_ERROR_OUT_OF_HOST_MEMORY;
    bool waits = cfg.narrow && !atomic_load_explicit(&g_swap_draws, memory_order_relaxed), drawn = atomic_load_explicit(&sc.used, memory_order_relaxed);
    for (uint32_t i = 0; i < n; i++) {
        si[i] = s[i]; bool drew = false;
        for (uint32_t k = 0; drawn && k < s[i].commandBufferInfoCount; k++) { cb_t* b = cb_of(s[i].pCommandBufferInfos[k].commandBuffer); drew |= b && b->drew; }
        si[i].pWaitSemaphoreInfos = x;
        for (uint32_t k = 0; k < s[i].waitSemaphoreInfoCount; k++, x++) {
            *x = s[i].pWaitSemaphoreInfos[k];
            if (!waits || !map_get(&m_acquire, (uint64_t)x->semaphore)) continue;
            if (x->stageMask == ST_ALL) {
                static atomic_bool said; if (!atomic_exchange(&said, true)) LOG("swapchain wait: only the final copy waits");
                x->stageMask = drew ? COL : drawn ? ST_XFER | COL : ST_XFER;
            } else if (drawn) x->stageMask |= COL;
        }
        // The game signals "ready to present" after its transfers. If the picture was drawn, that has to include drawing.
        si[i].pSignalSemaphoreInfos = x;
        for (uint32_t k = 0; k < s[i].signalSemaphoreInfoCount; k++, x++) { *x = s[i].pSignalSemaphoreInfos[k]; if (drawn) x->stageMask |= COL; }
    }
    if (ren.on) {   // behind the last batch's own signals
        *x = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ren.done, .value = ren_submit(q), .stageMask = ST_ALL};
        si[n - 1].signalSemaphoreInfoCount++;
    }
    VkResult r = r_QueueSubmit2(q, n, si, f);
    free(heap);
    return r;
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
    for (uint32_t i = 0; i < in->enabledExtensionCount; i++)   // other ways to show an image to a shader or to change it
        if (strstr(in->ppEnabledExtensionNames[i], "push_descriptor") || strstr(in->ppEnabledExtensionNames[i], "descriptor_buffer") || strstr(in->ppEnabledExtensionNames[i], "host_image_copy")) clears_off(in->ppEnabledExtensionNames[i]);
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
    r_gralloc[0] = real_gdpa(*out, "vkGetSwapchainGrallocUsageANDROID"); r_gralloc[1] = real_gdpa(*out, "vkGetSwapchainGrallocUsage2ANDROID"); r_gralloc[2] = real_gdpa(*out, "vkGetSwapchainGrallocUsage3ANDROID"); r_gralloc[3] = real_gdpa(*out, "vkGetSwapchainGrallocUsage4ANDROID");
    screen_device(*out, false);
    if (!r_CmdPipelineBarrier2 && cfg.narrow) { cfg.narrow = cfg.clears = cfg.overlap = cfg.overlap_all = false; LOG("driver has no synchronization2: barrier narrowing off"); }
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
    screen_device(d, true);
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
}, dev_hooks[] = { H(CreatePipelineCache), H(DestroyPipelineCache), H(CreateShaderModule), H(DestroyShaderModule), H(GetDeviceProcAddr), H(DestroyDevice), H(CreateGraphicsPipelines) }, stat_hooks[] = { HK(WaitSemaphores), H(WaitForFences), H(AllocateMemory) }, submit_hooks[] = { H(QueueSubmit), HK(QueueSubmit2) }, both_hooks[] = { H(UpdateDescriptorSets), H(CreateBuffer), H(DestroyBuffer) }, ren_hooks[] = {
    H(DestroyBuffer), H(MapMemory), H(UnmapMemory), H(FreeMemory), H(BindBufferMemory), HK(BindBufferMemory2), H(CmdCopyBuffer), HK(CmdCopyBuffer2), H(CmdUpdateBuffer), H(CmdFillBuffer), H(QueueSubmit), HK(QueueSubmit2), HK(CreateDescriptorUpdateTemplate)
}, pull_hooks[] = {
    H(CreatePipelineLayout), H(DestroyPipelineLayout), H(DestroyDescriptorSetLayout), H(CreateDescriptorPool), H(AllocateDescriptorSets),
    H(CreateBufferView), H(DestroyBufferView), HK(GetDeviceBufferMemoryRequirements), H(CreateDescriptorSetLayout)
}, sync_hooks[] = {
    H(AllocateCommandBuffers), H(BeginCommandBuffer), H(EndCommandBuffer), H(CreateDescriptorSetLayout), H(CreateFramebuffer), H(DestroyFramebuffer), H(CreateRenderPass), HK(CreateRenderPass2), H(DestroyRenderPass),
    H(CreateImageView), H(DestroyImageView), H(CreateImage), H(DestroyImage), H(CmdPipelineBarrier), HK(CmdPipelineBarrier2), HK(CmdBeginRenderPass2), HK(CmdEndRenderPass2),
    H(CmdBeginRenderPass), H(CmdEndRenderPass), HK(CmdBeginRendering), HK(CmdEndRendering), H(CmdCopyBuffer), H(CmdCopyImage), H(CmdBlitImage), H(CmdCopyBufferToImage),
    H(CmdCopyImageToBuffer), H(CmdUpdateBuffer), H(CmdFillBuffer), H(CmdClearColorImage), H(CmdClearDepthStencilImage), H(CmdResolveImage), HK(CmdCopyBuffer2), HK(CmdCopyImage2),
    HK(CmdBlitImage2), HK(CmdCopyBufferToImage2), HK(CmdCopyImageToBuffer2), HK(CmdResolveImage2), H(CmdCopyQueryPoolResults), H(CmdDispatch), H(CmdDispatchIndirect),
    H(CmdExecuteCommands), HK(CmdSetEvent2), HK(CmdWaitEvents2), HK(QueueSubmit2), H(DestroySemaphore), H(AcquireImageANDROID), H(GetSwapchainGrallocUsageANDROID), H(GetSwapchainGrallocUsage2ANDROID), H(GetSwapchainGrallocUsage3ANDROID), H(GetSwapchainGrallocUsage4ANDROID)
};
#define FIND(t) for (size_t k = 0; k < sizeof t / sizeof *t; k++) if (!strcmp(name, t[k].name)) return t[k].fn;
static PFN_vkVoidFunction find_device_hook(const char* name) {
    FIND(dev_hooks)
    if (cfg.stats) FIND(stat_hooks)
    if (cfg.stats || cfg.prio || cfg.clears) FIND(submit_hooks)
    if (cfg.pull) FIND(pull_hooks)
    if (cfg.pull || cfg.rename || cfg.clears || cfg.overlap) FIND(both_hooks)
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
    cfg.clears = cfg.narrow && !setting_is("clears", "0", false);
    cfg.overlap_all = cfg.narrow && setting_is("overlap", "all", false);   // for bench.c, which has no swapchain: images that can only be copied stand in for one
    cfg.overlap = cfg.narrow && !setting_is("overlap", "0", false);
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
