// Offscreen benchmark built around Minecraft 26.4.1's own terrain shaders (see mkshaders.py) and its synchronisation:
// everything in GENERAL layout, a full barrier after every pass and copy, a lightmap that is rendered and then read by the
// terrain vertex shader, instanced indirect terrain with vertex pulling from a texel buffer, load/store passes, post
// passes, a swapchain-style blit in its own command buffer, two frames in flight.
//   bench <driver.so> [seconds] [passes] [copies]
// BENCH_VERIFY=n   render n frames whose lightmap and fog change every frame, hash every frame
// BENCH_FP16=1     16-bit color math in the fragment shaders      BENCH_RGSS=1  the RGSS texture filtering option
// BENCH_SPV=dir    load vs.spv, solid.spv, cutout.spv from dir instead (shader experiments)
// BENCH_USAGE=128  extra image usage bits for render targets   BENCH_COMP=off|lossy  render target compression
// BENCH_UNI=1      per-frame uniform uploads like the game: Globals is overwritten by a copy at the start of every frame,
//                  Projection before each of the first [copies] passes; every pass writes fresh descriptors
// BENCH_DYN=1      copy 1 MB of fresh vertex data into one of FR+1 rotating buffers at the start of every frame, and read
//                  it (as the instance buffer) in the small passes; BENCH_DYN=2 overwrites the same buffer every frame instead
// BENCH_CPU=1      time recording 1000 draws, each with a fresh descriptor set like the game (CPU cost of the driver)
// BENCH_ODD=1      from frame 20 on, sometimes write Projection with vkCmdUpdateBuffer instead of a copy
// BENCH_SCREEN=1   with BENCH_VERIFY: check the copy that goes to the screen instead of the image it is made from;
//                  =2: from frame 15 on, sometimes copy a part first; =3: sometimes copy a small part again afterwards
// BENCH_DRAWN=1    draw the final picture onto the screen image instead of copying it; BENCH_DRAWN=2: leave this step out
// BENCH_FREE=1     with BENCH_VERIFY: do not read back every frame, which makes the frames wait for each other. Keep eight
//                  frames by drawing them into images, then compare all eight
// BENCH_OWNCACHE=1 create the pipelines with an empty pipeline cache of our own, as Iris does
// BENCH_IRIS=1     like the game with Iris: a barrier with exact stages in front of every pass, copy and clear as well
// BENCH_RAW=f      with BENCH_VERIFY: also write every frame as raw RGBA
// BENCH_UPLOADS=n  terrain streaming: n copies of 32 KB (BENCH_UPKB) to different places at the start of every frame
// BENCH_LIGHT=n    redraw the lightmap only every n-th frame, as the game does (20 times per second)
// BENCH_CLEARS=7   the full-screen clears the game does every frame: 1 = an R32F image before the world, 2 = depth before the
//                  hand pass (load + store), 4 = depth again before the GUI; BENCH_CLEARS=0 draws the hand pass without them
// BENCH_CHAIN=1    with BENCH_DYN: the vertex data reaches its buffer through copies that overwrite and read each other
// BENCH_LOAD=n     n background threads that keep the CPU and memory busy, like chunk builders
// BENCH_WORK=ms    CPU work of the render thread per frame
// BENCH_NEWTEX=1   create a texture every frame                   BENCH_PPM=f   save the final image
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <android/dlext.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <sys/resource.h>
#include "gen/mc_vs.h"
#include "gen/mc_solid.h"
#include "gen/mc_cutout.h"
#include "gen/mc_solid16.h"
#include "gen/mc_cutout16.h"
#include "post_vert.h"
#include "post_frag.h"
#include "light_frag.h"

struct hw_module { uint32_t tag; uint16_t a, b; const char *id, *name, *author; struct { int (*open)(const void*, const char*, void**); }* methods; };
struct hwdev { uint32_t tag, version; void* module; uint64_t reserved[12]; void* close; PFN_vkEnumerateInstanceExtensionProperties eie; PFN_vkCreateInstance ci; PFN_vkGetInstanceProcAddr gipa; };
#define OK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)
static VkInstance I; static VkPhysicalDevice P; static VkDevice D; static VkQueue Q; static struct hwdev* H; static PFN_vkGetDeviceProcAddr gdpa;
#define IF(n) PFN_vk##n n = (PFN_vk##n)H->gipa(I, "vk" #n)
#define FNS(X) X(CreateImage) X(GetImageMemoryRequirements) X(AllocateMemory) X(BindImageMemory) X(CreateImageView) X(CreateBufferView) X(DestroyImage) X(CreateBuffer) X(GetBufferMemoryRequirements) \
 X(BindBufferMemory) X(MapMemory) X(CreateShaderModule) X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateGraphicsPipelines) X(CreateRenderPass2) X(CreateFramebuffer) \
 X(CreateDescriptorPool) X(AllocateDescriptorSets) X(ResetDescriptorPool) X(UpdateDescriptorSets) X(CreateSampler) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
 X(CreateFence) X(WaitForFences) X(ResetFences) X(QueueSubmit) X(QueueSubmit2KHR) X(CmdPipelineBarrier) X(CmdPipelineBarrier2KHR) X(CmdBeginRenderPass2) X(CmdEndRenderPass2) X(CmdBindPipeline) \
 X(CmdBindDescriptorSets) X(CmdBindVertexBuffers) X(CmdBindIndexBuffer) X(CmdDrawIndexedIndirect) X(CmdDraw) X(CmdBlitImage) X(CreatePipelineCache) X(CmdClearColorImage) X(CmdClearDepthStencilImage) X(CmdUpdateBuffer) X(CmdCopyBuffer) X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) \
 X(CmdSetViewport) X(CmdSetScissor) X(DeviceWaitIdle) X(GetDeviceQueue) X(DestroyDevice)
#define DEF(n) static PFN_vk##n n;
FNS(DEF)
static VkPhysicalDeviceMemoryProperties MP; static PFN_vkGetImageSubresourceLayout2EXT GetImageSubresourceLayout2EXT;
static uint32_t mt(uint32_t bits, uint32_t f) { for (uint32_t i = 0; i < MP.memoryTypeCount; i++) if ((bits >> i & 1) && (MP.memoryTypes[i].propertyFlags & f) == f) return i; return mt(bits, 0); }
typedef struct { VkImage i; VkImageView v; } img; typedef struct { VkBuffer b; void* p; } buf;
static uint32_t mips = 1;
static img image(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags u) {
    img r; VkImageCreateInfo c = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {w, h, 1}, .mipLevels = mips, .arrayLayers = 1, .samples = 1, .usage = u};
    static VkImageCompressionFixedRateFlagsEXT fr[1] = {VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT}; VkImageCompressionControlEXT cc = {VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT};
    const char* cm = getenv("BENCH_COMP"); bool rt = w > 1024 && u != 3;
    if (rt && getenv("BENCH_USAGE")) c.usage |= atoi(getenv("BENCH_USAGE"));
    if (rt && cm && !strcmp(cm, "off")) { cc.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT; c.pNext = &cc; }
    if (rt && cm && !strcmp(cm, "lossy") && f == VK_FORMAT_R8G8B8A8_UNORM) { cc.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT; cc.compressionControlPlaneCount = 1; cc.pFixedRateFlags = fr; c.pNext = &cc; }
    OK(CreateImage(D, &c, 0, &r.i));
    if (rt && getenv("BENCH_INFO") && GetImageSubresourceLayout2EXT) { VkImageCompressionPropertiesEXT cp = {VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT}; VkSubresourceLayout2 sl = {VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2, &cp}; VkImageSubresource2 is = {VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2, 0, {f == VK_FORMAT_D32_SFLOAT ? 2 : 1, 0, 0}}; GetImageSubresourceLayout2EXT(D, r.i, &is, &sl); printf("format %d usage %x: compression flags %x fixed-rate %x (0 default, 1 fixed default, 2 explicit, 4 disabled)\n", f, c.usage, cp.imageCompressionFlags, cp.imageCompressionFixedRateFlags); }
    VkMemoryRequirements q; GetImageMemoryRequirements(D, r.i, &q);
    VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = mt(q.memoryTypeBits, 1)}; VkDeviceMemory m; OK(AllocateMemory(D, &a, 0, &m)); OK(BindImageMemory(D, r.i, m, 0));
    VkImageViewCreateInfo v = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = r.i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f, .subresourceRange = {f == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
    OK(CreateImageView(D, &v, 0, &r.v)); return r;
}
static VkBufferUsageFlags bu = 0x1ff & ~VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
static buf buffer(VkDeviceSize n) {
    buf r; VkBufferCreateInfo c = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = bu};
    OK(CreateBuffer(D, &c, 0, &r.b)); VkMemoryRequirements q; GetBufferMemoryRequirements(D, r.b, &q);
    VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = mt(q.memoryTypeBits, 6)}; VkDeviceMemory m; OK(AllocateMemory(D, &a, 0, &m)); OK(BindBufferMemory(D, r.b, m, 0)); OK(MapMemory(D, m, 0, n, 0, &r.p)); return r;
}
static VkPipelineLayout PL;
// What the game does for every pass: a fresh descriptor set with every uniform written.
static VkDescriptorSetLayout DL; static VkSampler SMP; static VkImageView LV; static VkBufferView TVV; static VkBuffer GB, PB, UB;
static void bindset(VkCommandBuffer c, VkDescriptorPool p, VkImageView t) {
    VkDescriptorSetAllocateInfo a = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = p, .descriptorSetCount = 1, .pSetLayouts = &DL}; VkDescriptorSet s; OK(AllocateDescriptorSets(D, &a, &s));
    VkDescriptorBufferInfo bi[4] = {{GB, 0, 48}, {PB, 0, 64}, {UB, 512, 80}, {UB, 768, 48}}; VkDescriptorImageInfo a1 = {SMP, t, 1}, a2 = {SMP, LV, 1}; VkWriteDescriptorSet w[7];
    for (int k = 0; k < 7; k++) w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = k, .descriptorCount = 1, .descriptorType = k < 4 ? 6 : k < 6 ? 1 : 4, .pBufferInfo = k < 4 ? &bi[k] : 0, .pImageInfo = k == 4 ? &a1 : &a2, .pTexelBufferView = &TVV};
    UpdateDescriptorSets(D, 7, w, 0, 0); CmdBindDescriptorSets(c, 0, PL, 0, 1, &s, 0, 0);
}
static VkRenderPass pass(bool depth, bool clear) {
    VkAttachmentDescription2 a[2] = {{VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = 1, .loadOp = clear, .storeOp = 0, .stencilLoadOp = 2, .stencilStoreOp = 1, .initialLayout = 1, .finalLayout = 1},
        {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, .format = VK_FORMAT_D32_SFLOAT, .samples = 1, .loadOp = clear, .storeOp = 0, .stencilLoadOp = 2, .stencilStoreOp = 1, .initialLayout = 1, .finalLayout = 1}};
    VkAttachmentReference2 c = {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 0, .layout = 1, .aspectMask = 1}, z = {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 1, .layout = 1, .aspectMask = 2};
    VkSubpassDescription2 s = {VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .colorAttachmentCount = 1, .pColorAttachments = &c, .pDepthStencilAttachment = depth ? &z : NULL};
    VkRenderPassCreateInfo2 i = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, .attachmentCount = depth ? 2 : 1, .pAttachments = a, .subpassCount = 1, .pSubpasses = &s}; VkRenderPass r; OK(CreateRenderPass2(D, &i, 0, &r)); return r;
}
static VkFramebuffer fb(VkRenderPass r, uint32_t w, uint32_t h, VkImageView a, VkImageView b) { VkImageView v[2] = {a, b}; VkFramebufferCreateInfo i = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = r, .attachmentCount = b ? 2 : 1, .pAttachments = v, .width = w, .height = h, .layers = 1}; VkFramebuffer f; OK(CreateFramebuffer(D, &i, 0, &f)); return f; }
static VkShaderModule sm(const uint32_t* c, size_t n) { VkShaderModuleCreateInfo i = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = c}; VkShaderModule m; OK(CreateShaderModule(D, &i, 0, &m)); return m; }
#define SM(x) sm(x, sizeof x)
static VkPipelineCache own_cache(void) { static VkPipelineCache c; if (!c && getenv("BENCH_OWNCACHE")) { VkPipelineCacheCreateInfo i = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO}; OK(CreatePipelineCache(D, &i, 0, &c)); } return c; }
static VkPipeline pipe_(VkShaderModule v, VkShaderModule f, VkRenderPass rp, bool terrain, bool depth, bool divisor) {
    VkPipelineShaderStageCreateInfo s[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 1, .module = v, .pName = "main"}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 16, .module = f, .pName = "main"}};
    VkVertexInputBindingDescription b = {0, 24, 1};
    VkVertexInputAttributeDescription a[3] = {{0, 0, VK_FORMAT_R32G32B32_SINT, 0}, {1, 0, VK_FORMAT_R32_SFLOAT, 12}, {2, 0, VK_FORMAT_R32G32_SINT, 16}};
    VkVertexInputBindingDivisorDescriptionEXT dd = {0, 1}; VkPipelineVertexInputDivisorStateCreateInfoEXT dv = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT, .vertexBindingDivisorCount = 1, .pVertexBindingDivisors = &dd};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, terrain && divisor ? &dv : NULL, 0, terrain ? 1 : 0, &b, terrain ? 3 : 0, a};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = 3}; VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1}; VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = depth, .depthWriteEnable = depth, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
    VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 15}; VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba};
    VkDynamicState dy[2] = {0, 1}; VkPipelineDynamicStateCreateInfo di = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dy};
    VkGraphicsPipelineCreateInfo i = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = s, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &di, .layout = PL, .renderPass = rp};
    VkPipeline p; OK(CreateGraphicsPipelines(D, own_cache(), 1, &i, 0, &p)); return p;
}
static void iris(VkCommandBuffer c, VkPipelineStageFlags2 to) {
    static int on = -1; if (on < 0) on = getenv("BENCH_IRIS") != NULL; if (!on) return;
    VkMemoryBarrier2 m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 0x8002 | 0x900000000ull, 0x1540 | 0x1000, to, 0x8000 | 0x10000}; VkDependencyInfo d = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m}; CmdPipelineBarrier2KHR(c, &d);
}
static void full(VkCommandBuffer c) { // exactly what the game emits
    VkMemoryBarrier2 m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 65536, 98304, 65536, 98304}; VkDependencyInfo d = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m}; CmdPipelineBarrier2KHR(c, &d);
}
static void begin(VkCommandBuffer c, VkRenderPass r, VkFramebuffer f, uint32_t w, uint32_t h) { iris(c, 0x8002);
    VkClearValue cv[2] = {{{{0.5f, 0.7f, 1, 1}}}, {.depthStencil = {1, 0}}}; VkRenderPassBeginInfo i = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = r, .framebuffer = f, .renderArea = {{0, 0}, {w, h}}, .clearValueCount = 2, .pClearValues = cv};
    VkSubpassBeginInfo b = {VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO}; CmdBeginRenderPass2(c, &i, &b); VkViewport v = {0, 0, w, h, 0, 1}; VkRect2D s = {{0, 0}, {w, h}}; CmdSetViewport(c, 0, 1, &v); CmdSetScissor(c, 0, 1, &s);
}
static void end(VkCommandBuffer c) { VkSubpassEndInfo e = {VK_STRUCTURE_TYPE_SUBPASS_END_INFO}; CmdEndRenderPass2(c, &e); full(c); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rnd = 1; static float rf(void) { rnd = rnd * 1664525u + 1013904223u; return (rnd >> 8) / 16777216.0f; }


static int W = 2712, HH = 1220;   // BENCH_SCALE=percent
#define FR 2            // the game waits for the frame before last
#define GX 26           // chunk columns across, and away from the camera
#define GZ 24
#define MAXF 900000     // terrain faces
#define BAKED 24
typedef struct { int32_t pos[3]; float vis; int32_t off[2]; } inst_t;
static int height(int x, int z) { return 24 + (int)(7 * sinf(x * .045f) * cosf(z * .06f) + 4 * sinf(x * .13f + z * .09f) + 2 * sinf(z * .31f)); }

static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint64_t crunch(uint32_t* a, size_t n, uint64_t x) { for (int i = 0; i < 20000; i++) { x = x * 6364136223846793005ull + 1442695040888963407ull; a[(x >> 33) % n] += (uint32_t)x; } return x; }
static void* loadthread(void* p) { if (p == (void*)1) { usleep(900000); cpu_set_t m_; sched_getaffinity(0, sizeof m_, &m_); fprintf(stderr, "background threads: nice %d, %d cores\n", getpriority(PRIO_PROCESS, 0), CPU_COUNT(&m_)); } size_t n = 1 << 20; uint32_t* a = calloc(n, 4); uint64_t x = (uintptr_t)p; for (;;) x = crunch(a, n, x); return NULL; }
static int cmpd(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static VkShaderModule smf(const char* dir, const char* f) { char p[512]; snprintf(p, sizeof p, "%s/%s.spv", dir, f); FILE* h = fopen(p, "rb"); if (!h) { perror(p); exit(1); } static uint32_t b[65536]; size_t n = fread(b, 1, sizeof b, h); fclose(h); return sm(b, n); }
#define CmdCopyBuffer(c, ...) (iris(c, 0x100000000ull), (CmdCopyBuffer)(c, __VA_ARGS__))
#define CmdClearDepthStencilImage(c, ...) (iris(c, 0x800000000ull), (CmdClearDepthStencilImage)(c, __VA_ARGS__))
#define CmdClearColorImage(c, ...) (iris(c, 0x800000000ull), (CmdClearColorImage)(c, __VA_ARGS__))
int main(int ac, char** av) {
    if (getenv("BENCH_LOAD") || getenv("BENCH_WORK")) setpriority(PRIO_PROCESS, 0, 0);   // before the driver sees this thread: Termux starts us at -10
    double secs = ac > 2 ? atof(av[2]) : 4; int passes = ac > 3 ? atoi(av[3]) : 10, copies = ac > 4 ? atoi(av[4]) : 3;
    int verify = getenv("BENCH_VERIFY") ? atoi(getenv("BENCH_VERIFY")) : 0; bool fp16 = getenv("BENCH_FP16"), newtex = getenv("BENCH_NEWTEX"); uint64_t vh = 0xcbf29ce484222325ull;
    if (getenv("BENCH_SCALE")) { int q = atoi(getenv("BENCH_SCALE")); W = W * q / 100 & ~1; HH = HH * q / 100 & ~1; }
    void* lib = NULL;
    if (!strncmp(av[1], "/vendor", 7)) { void* a = dlopen("libdl_android.so", RTLD_NOW); struct android_namespace_t* (*ns)(const char*) = a ? dlsym(a, "android_get_exported_namespace") : 0; android_dlextinfo x = {.flags = ANDROID_DLEXT_USE_NAMESPACE, .library_namespace = ns ? ns("sphal") : 0}; if (x.library_namespace) lib = android_dlopen_ext(av[1], RTLD_NOW, &x); }
    if (!lib) lib = dlopen(av[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    struct hw_module* m = dlsym(lib, "HMI"); if (!m || m->methods->open(m, "vk0", (void**)&H)) { fprintf(stderr, "no HAL\n"); return 1; }
    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2}; VkInstanceCreateInfo ic = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai}; OK(H->ci(&ic, 0, &I));
    IF(EnumeratePhysicalDevices); IF(GetPhysicalDeviceMemoryProperties); IF(CreateDevice); IF(EnumerateDeviceExtensionProperties); IF(GetPhysicalDeviceProperties2); IF(GetPhysicalDeviceFeatures2); gdpa = (PFN_vkGetDeviceProcAddr)H->gipa(I, "vkGetDeviceProcAddr");
    uint32_t n = 1; EnumeratePhysicalDevices(I, &n, &P); GetPhysicalDeviceMemoryProperties(P, &MP);
    uint32_t en = 0; EnumerateDeviceExtensionProperties(P, 0, &en, 0); VkExtensionProperties* ex = malloc(en * sizeof *ex); EnumerateDeviceExtensionProperties(P, 0, &en, ex); bool dv = false; for (uint32_t i = 0; i < en; i++) dv |= !strcmp(ex[i].extensionName, "VK_EXT_vertex_attribute_divisor");
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT df = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT}; VkPhysicalDeviceSynchronization2Features sf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, dv ? &df : NULL}; VkPhysicalDeviceFeatures2 pf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &sf}; GetPhysicalDeviceFeatures2(P, &pf);
    pf.features = (VkPhysicalDeviceFeatures){.multiDrawIndirect = 1, .drawIndirectFirstInstance = 1};
    VkPhysicalDeviceDriverProperties dr = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceProperties2 pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dr}; GetPhysicalDeviceProperties2(P, &pp);
    const char* de[3] = {"VK_KHR_synchronization2", "VK_EXT_image_compression_control", "VK_EXT_vertex_attribute_divisor"}; VkPhysicalDeviceTimelineSemaphoreFeatures tlf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, pf.pNext, 1}; pf.pNext = &tlf; VkPhysicalDeviceImageCompressionControlFeaturesEXT icf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT, pf.pNext, 1}; pf.pNext = &icf; float pr = 1; VkDeviceQueueCreateInfo qc = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &pr};
    VkDeviceCreateInfo dc = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &pf, 0, 1, &qc, 0, 0, dv ? 3 : 2, de}; OK(CreateDevice(P, &dc, 0, &D));
#define GET(n) n = (PFN_vk##n)gdpa(D, "vk" #n); if (!n) { fprintf(stderr, "missing vk" #n "\n"); return 1; }
    FNS(GET) GetImageSubresourceLayout2EXT = (PFN_vkGetImageSubresourceLayout2EXT)gdpa(D, "vkGetImageSubresourceLayout2EXT"); GetDeviceQueue(D, 0, 0, &Q);


    img main0 = image(W, HH, VK_FORMAT_R8G8B8A8_UNORM, 0x17), main1 = image(W, HH, VK_FORMAT_R8G8B8A8_UNORM, 0x17), depth = image(W, HH, VK_FORMAT_D32_SFLOAT, 0x27), light = image(16, 16, VK_FORMAT_R8G8B8A8_UNORM, 0x17), swap = image(W, HH, VK_FORMAT_R8G8B8A8_UNORM, getenv("BENCH_DRAWN") ? 0x13 : 3);
    mips = 5; img atlas = image(1024, 1024, VK_FORMAT_R8G8B8A8_UNORM, 7); mips = 1;
    VkDeviceSize tvSize = (BAKED * 8 + (VkDeviceSize)MAXF * 2) * 16; buf tv = buffer(tvSize), ib = buffer(16384 * 6 * 4), inst = buffer(GX * GZ * sizeof(inst_t)), ind = buffer(GX * GZ * 40), stage = buffer(6 << 20), ubo = buffer(4096), dynv = buffer(1 << 20), rb = buffer(W * HH * 4);
    // Terrain in the game's format: a table of baked quads, then two uvec4 per face.
    float* bq = tv.p; for (int q = 0; q < BAKED; q++) { int face = q % 3; float u = (q * 11 % 64) / 64.f, v = (q * 7 % 64) / 64.f; for (int k = 0; k < 4; k++) { float a = k == 1 || k == 2, b = k >= 2; float* o = bq + (q * 8 + k * 2) * 4; o[0] = face == 1 ? 1 : a; o[1] = face == 0 ? 1 : b; o[2] = face == 0 ? b : face == 1 ? a : 1; o[3] = u + (a * 15.98f + .01f) / 1024; o[4] = v + (b * 15.98f + .01f) / 1024; } }
    uint32_t* fc = (uint32_t*)tv.p + BAKED * 32; int nf = 0; inst_t* in = inst.p; VkDrawIndexedIndirectCommand* dc0 = ind.p; int ns = 0;
#define FACE(x, y, z, q, br, l) do { uint32_t* o = fc + nf++ * 8; o[0] = ((x) * 15 + 7) | ((y) * 15 + 7) << 8 | ((z) * 15 + 7) << 16; o[1] = 0xffffff00u | 255; o[2] = (br) * 0x01010101u - (nf & 1 ? 0x18000000u : 0); o[3] = (l) * 0x01010101u; o[4] = o[3]; o[5] = q; o[6] = o[7] = 0; } while (0)
    int cutStart[GX * GZ];
    for (int cz = 0; cz < GZ; cz++) for (int cx = 0; cx < GX; cx++) {   // nearest first, as the game sorts opaque sections
        int start = nf, bx = (cx - GX / 2) * 16, bz = -cz * 16 - 16;
        for (int z = 0; z < 16; z++) for (int x = 0; x < 16; x++) { int h = height(bx + x, bz + z), y = h & 15, l = 120 + (x * z & 127); FACE(x, y, z, (h > 28 ? 3 : 0) + ((x + z) % 5 == 0) * 6, 255, l);
            if (height(bx + x + 1, bz + z) < h) FACE(x, y, z, 1 + (h > 28) * 3, 170, l); if (height(bx + x, bz + z + 1) < h) FACE(x, y, z, 2 + (h > 28) * 3, 210, l); }
        cutStart[ns] = nf - start;
        for (int t = 0; t < 5; t++) { int tx = (t * 7 + cx * 3) % 13, tz = (t * 5 + cz * 5) % 13; for (int k = 0; k < 27; k++) { int x = tx + k % 3, y = 5 + k / 3 % 3 + t % 3, z = tz + k / 9; for (int f = 0; f < 3; f++) FACE(x, y + 4, z, 18 + f, 255 - f * 40, 200); } }
        if (nf + 2000 > MAXF) { fprintf(stderr, "too many faces\n"); return 1; }
        in[ns] = (inst_t){{bx, 16, bz}, 1, {BAKED * 8 + start * 2, 0}};
        dc0[ns] = (VkDrawIndexedIndirectCommand){cutStart[ns] * 6, 1, 0, 0, ns}; dc0[GX * GZ + ns] = (VkDrawIndexedIndirectCommand){(nf - start - cutStart[ns]) * 6, 1, 0, cutStart[ns] * 4, ns}; ns++;
    }
    uint32_t* ix = ib.p; for (int q = 0; q < 16384; q++) { int o[6] = {0, 1, 2, 2, 3, 0}; for (int k = 0; k < 6; k++) ix[q * 6 + k] = q * 4 + o[k]; }
    // Uniforms in the game's std140 layouts, 256 bytes apart: Globals, Projection, TerrainUniform, Fog.
    char* U = ubo.p; float f = 1 / tanf(0.61f), asp = (float)W / HH, zn = .05f, zf = 1000, P0[16] = {f / asp, 0, 0, 0, 0, -f, 0, 0, 0, 0, zf / (zn - zf), -1, 0, 0, zn * zf / (zn - zf), 0};
    int32_t* G = (int32_t*)U; float* Gf = (float*)U; G[0] = 0; G[1] = 42; G[2] = -4; Gf[4] = Gf[5] = Gf[6] = -.5f; Gf[8] = W; Gf[9] = HH; G[11] = getenv("BENCH_RGSS") != NULL; memcpy(U + 256, P0, 64);
    float pitch = .28f, MV[16] = {1, 0, 0, 0, 0, cosf(pitch), sinf(pitch), 0, 0, -sinf(pitch), cosf(pitch), 0, 0, 0, 0, 1}; memcpy(U + 512, MV, 64); ((int32_t*)(U + 512))[16] = ((int32_t*)(U + 512))[17] = 1024;
    float fog[10] = {.62f, .74f, 1, 1, 200, 380, 330, 384, 400, 400}; memcpy(U + 768, fog, 40);
    uint8_t* tx = stage.p; for (int i = 0; i < 1024 * 1024; i++) { int tile = (i / 1024 / 16) * 64 + (i % 1024) / 16; uint8_t nz = rf() * 50; bool leaf = tile % 64 >= 0 && (tile == 18 * 11 % 64 + (18 * 7 % 64) * 64 || tile == 19 * 11 % 64 + (19 * 7 % 64) * 64 || tile == 20 * 11 % 64 + (20 * 7 % 64) * 64); tx[i * 4] = (tile * 37 & 63) + nz + 50; tx[i * 4 + 1] = (tile * 91 & 95) + nz + 80; tx[i * 4 + 2] = (tile * 53 & 63) + nz + 20; tx[i * 4 + 3] = leaf && rf() < .35f ? 0 : 255; }
    VkBufferImageCopy mc[5]; VkDeviceSize mo = 0; for (int l = 0; l < 5; l++) { int n0 = 1024 >> l; mc[l] = (VkBufferImageCopy){.bufferOffset = mo, .imageSubresource = {1, l, 0, 1}, .imageExtent = {n0, n0, 1}}; if (l < 4) { uint8_t *a = tx + mo, *b = a + n0 * n0 * 4; for (int y = 0; y < n0 / 2; y++) for (int x = 0; x < n0 / 2; x++) for (int c = 0; c < 4; c++) b[(y * n0 / 2 + x) * 4 + c] = (a[(y * 2 * n0 + x * 2) * 4 + c] + a[(y * 2 * n0 + x * 2 + 1) * 4 + c] + a[((y * 2 + 1) * n0 + x * 2) * 4 + c] + a[((y * 2 + 1) * n0 + x * 2 + 1) * 4 + c]) / 4; } mo += n0 * n0 * 4; }

    bool ssbo = getenv("BENCH_SSBO");   // extra binding 7: the terrain buffer as a storage buffer
    VkSamplerCreateInfo sc = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = 1, .minFilter = 1, .mipmapMode = 1, .maxLod = 4}; VkSampler smp; OK(CreateSampler(D, &sc, 0, &smp));
    VkBufferViewCreateInfo bv = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = tv.b, .format = VK_FORMAT_R32G32B32A32_UINT, .range = VK_WHOLE_SIZE}; VkBufferView tvv; OK(CreateBufferView(D, &bv, 0, &tvv));
    VkDescriptorSetLayoutBinding lb[8]; for (int i = 0; i < 8; i++) lb[i] = (VkDescriptorSetLayoutBinding){i, i < 4 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : i < 6 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i < 7 ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL_GRAPHICS};
    VkDescriptorSetLayoutCreateInfo lc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = ssbo ? 8 : 7, .pBindings = lb}; VkDescriptorSetLayout dl; OK(CreateDescriptorSetLayout(D, &lc, 0, &dl)); VkPipelineLayoutCreateInfo pc = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl}; OK(CreatePipelineLayout(D, &pc, 0, &PL));
    VkDescriptorPoolSize ps[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16}, {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 8}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}}; VkDescriptorPoolCreateInfo po = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 8, .poolSizeCount = 4, .pPoolSizes = ps}; VkDescriptorPool dp; OK(CreateDescriptorPool(D, &po, 0, &dp));
    VkDescriptorSet set[3]; img* tex[3] = {&atlas, &main0, &main1};
    for (int i = 0; i < 3; i++) { VkDescriptorSetAllocateInfo a = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dl}; OK(AllocateDescriptorSets(D, &a, &set[i]));
        VkDescriptorBufferInfo bi[4] = {{ubo.b, 0, 48}, {ubo.b, 256, 64}, {ubo.b, 512, 80}, {ubo.b, 768, 48}}; VkDescriptorImageInfo a1 = {smp, tex[i]->v, 1}, a2 = {smp, light.v, 1}; VkWriteDescriptorSet w[8]; VkDescriptorBufferInfo sb = {tv.b, 0, VK_WHOLE_SIZE};
        for (int k = 0; k < 8; k++) w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set[i], .dstBinding = k, .descriptorCount = 1, .descriptorType = lb[k].descriptorType, .pBufferInfo = k < 4 ? &bi[k] : &sb, .pImageInfo = k == 4 ? &a1 : &a2, .pTexelBufferView = &tvv};
        UpdateDescriptorSets(D, ssbo ? 8 : 7, w, 0, 0); }
    bool uni = getenv("BENCH_UNI"); VkBufferUsageFlags keep = bu; bu = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; buf gub = buffer(48), pub = buffer(64); bu = keep; buf ust = buffer(FR * 65536);
    memcpy(gub.p, U, 48); memcpy(pub.p, U + 256, 64); VkDescriptorPool fp[FR]; for (int i = 0; i < FR; i++) { po.maxSets = 64; for (int k = 0; k < 4; k++) ps[k].descriptorCount = 512; OK(CreateDescriptorPool(D, &po, 0, &fp[i])); }
    VkRenderPass rc = pass(true, true), rl = pass(true, false), rp = pass(false, false);
    VkFramebuffer fC = fb(rc, W, HH, main0.v, depth.v), fL = fb(rl, W, HH, main0.v, depth.v), fP[2] = {fb(rp, W, HH, main0.v, 0), fb(rp, W, HH, main1.v, 0)}, fG = fb(rp, 16, 16, light.v, 0);
    double tp = now(); VkShaderModule tvs = SM(spv_mc_vs), tf = fp16 ? SM(spv_mc_solid16) : SM(spv_mc_solid), tc = fp16 ? SM(spv_mc_cutout16) : SM(spv_mc_cutout), pv = SM(spv_post_vert), pfr = SM(spv_post_frag), lf = SM(spv_light_frag);
    const char* xd = getenv("BENCH_SPV"); if (xd) { tvs = smf(xd, "vs"); tf = smf(xd, "solid"); tc = smf(xd, "cutout"); }
    VkPipeline pT = pipe_(tvs, tf, rc, true, true, dv), pC = pipe_(tvs, tc, rc, true, true, dv), pP = pipe_(pv, pfr, rp, false, false, dv), pL = pipe_(pv, lf, rp, false, false, dv); tp = now() - tp;

    VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = 2}; VkCommandPool pool; OK(CreateCommandPool(D, &cp, 0, &pool)); VkCommandBuffer cb[FR * 2 + 1]; VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = FR * 2 + 1}; OK(AllocateCommandBuffers(D, &ca, cb));
    VkFence fe[FR]; for (int i = 0; i < FR; i++) { VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = 1}; OK(CreateFence(D, &fi, 0, &fe[i])); }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT /* like the game */}; VkCommandBuffer c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi));
#define INIT(im, asp, lv) do { VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = 0x18000, .newLayout = 1, .srcQueueFamilyIndex = ~0u, .dstQueueFamilyIndex = ~0u, .image = im, .subresourceRange = {asp, 0, lv, 0, 1}}; CmdPipelineBarrier(c, 65536, 65536, 0, 0, 0, 0, 0, 1, &b); } while (0)
    INIT(main0.i, 1, 1); INIT(main1.i, 1, 1); INIT(depth.i, 2, 1); INIT(light.i, 1, 1); INIT(atlas.i, 1, 5);
    CmdCopyBufferToImage(c, stage.b, atlas.i, 1, 5, mc); full(c); OK(EndCommandBuffer(c)); VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c}; OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D));
    FILE* rawf = verify && getenv("BENCH_RAW") ? fopen(getenv("BENCH_RAW"), "wb") : NULL;
    buf vr[FR], us = buffer(FR * 256); if (verify) for (int i = 0; i < FR; i++) { vr[i] = buffer(W * HH * 4); memcpy((char*)us.p + i * 256, U + 768, 48); }
#define VHASH(k) do { if (rawf) fwrite(vr[k].p, 1, (size_t)W * HH * 4, rawf); do { uint64_t* q_ = vr[k].p; for (int i_ = 0; i_ < W * HH / 2; i_++) vh = (vh ^ q_[i_]) * 0x100000001b3ull; } while (0); } while (0)

    bool dyn = getenv("BENCH_DYN"); buf dvb[FR + 1], dst = buffer((VkDeviceSize)FR << 20); if (dyn) { keep = bu; bu = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; for (int i = 0; i <= FR; i++) dvb[i] = buffer(1 << 20); bu = keep; }
    int ring = dyn && atoi(getenv("BENCH_DYN")) == 2 ? 1 : FR + 1;
    DL = dl; SMP = smp; LV = light.v; TVV = tvv; GB = gub.b; PB = pub.b; UB = ubo.b; int up = 0;
#define UPLOAD(dst, src, n) do { memcpy((char*)ust.p + s * 65536 + up * 256, src, n); VkBufferCopy r_ = {s * 65536 + up++ * 256, 0, n}; CmdCopyBuffer(c, ust.b, dst.b, 1, &r_); full(c); } while (0)
    if (getenv("BENCH_CPU")) {
        po.maxSets = 1024; for (int k = 0; k < 4; k++) ps[k].descriptorCount = 8192; VkDescriptorPool cpd; OK(CreateDescriptorPool(D, &po, 0, &cpd)); double best = 1e9; c = cb[0];
        for (int r = 0, s = 0; r < (getenv("BENCH_REPS") ? atoi(getenv("BENCH_REPS")) : 60); r++) {
            OK(ResetDescriptorPool(D, cpd, 0)); OK(BeginCommandBuffer(c, &bi)); up = 0; UPLOAD(gub, U, 48); UPLOAD(pub, P0, 64); begin(c, rl, fL, W, HH); CmdBindPipeline(c, 0, pC); CmdBindIndexBuffer(c, ib.b, 0, 1); VkDeviceSize z = 0;
            double a = now(); for (int k = 0; k < 1000; k++) { bindset(c, cpd, atlas.v); CmdBindVertexBuffers(c, 0, 1, &inst.b, &z); CmdDrawIndexedIndirect(c, ind.b, 0, 1, 20); } a = now() - a; if (a < best) best = a;
            end(c); OK(EndCommandBuffer(c));
        }
        printf("CPU %.0f ns per draw\n", best * 1e6); fflush(stdout); _Exit(0);
    }
    int ups = getenv("BENCH_UPLOADS") ? atoi(getenv("BENCH_UPLOADS")) : 0, upb = (getenv("BENCH_UPKB") ? atoi(getenv("BENCH_UPKB")) : 32) << 10; buf tdst = {0}, tsrc = {0};
    if (ups) { keep = bu; bu = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; tdst = buffer((VkDeviceSize)ups * upb * 2); bu = keep; tsrc = buffer((VkDeviceSize)ups * upb * FR); }
    bool chain = dyn && getenv("BENCH_CHAIN"); buf via = {0}, junk = {0}; if (chain) { via = buffer(1 << 20); junk = buffer(1 << 20); memset(junk.p, 0x41, 1 << 20); }
    double work = getenv("BENCH_WORK") ? atof(getenv("BENCH_WORK")) : 0; uint32_t* wk = calloc(1 << 18, 4); uint64_t wx = 1, wn = 0;
    if (work) { double a = cpu_ms(); while (cpu_ms() - a < 200) { wx = crunch(wk, 1 << 18, wx); wn++; } wn = wn * work / 200; }   // calibrated before the load starts
    for (int i = 0; i < (getenv("BENCH_LOAD") ? atoi(getenv("BENCH_LOAD")) : 0); i++) { pthread_t th; pthread_create(&th, 0, loadthread, (void*)(uintptr_t)(i + 1)); }
    if (getenv("BENCH_LOAD")) { cpu_set_t m_; sched_getaffinity(0, sizeof m_, &m_); fprintf(stderr, "render thread may use %d cores\n", CPU_COUNT(&m_)); }
    int clears = getenv("BENCH_CLEARS") ? atoi(getenv("BENCH_CLEARS")) : -1; img mask = {0}; if (clears >= 0) { mask = image(W, HH, VK_FORMAT_R32_SFLOAT, 0x17); c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi)); INIT(mask.i, 1, 1); OK(EndCommandBuffer(c)); OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D)); }
    VkRenderPass rh = clears >= 0 ? pass(true, false) : 0; VkFramebuffer fH = clears >= 0 ? fb(rh, W, HH, main0.v, depth.v) : 0;
    VkClearColorValue cz = {{0}}; VkClearDepthStencilValue dz = {1, 0}; VkImageSubresourceRange cr = {1, 0, 1, 0, 1}, dr2 = {2, 0, 1, 0, 1};
    bool freerun = verify && getenv("BENCH_FREE"); img keepim[8]; VkFramebuffer fK[8];
    if (freerun) { c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi)); for (int k = 0; k < 8; k++) { keepim[k] = image(W, HH, VK_FORMAT_R8G8B8A8_UNORM, 0x17); fK[k] = fb(rp, W, HH, keepim[k].v, 0); INIT(keepim[k].i, 1, 1); } OK(EndCommandBuffer(c)); si.commandBufferCount = 1; si.pCommandBuffers = &c; OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D)); }
    int drawn = getenv("BENCH_DRAWN") ? atoi(getenv("BENCH_DRAWN")) : 0; VkFramebuffer fS = drawn ? fb(rp, W, HH, swap.v, 0) : 0; if (drawn) { c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi)); INIT(swap.i, 1, 1); OK(EndCommandBuffer(c)); OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D)); }
    int screen = getenv("BENCH_SCREEN") ? atoi(getenv("BENCH_SCREEN")) : 0, light_n = getenv("BENCH_LIGHT") ? atoi(getenv("BENCH_LIGHT")) : 1;
    static double ft[100000]; int fn = 0; double fprev = 0;   // completion time of every frame
    double t0 = now(), warm = 0.7, start = 0; int fr = 0, counted = 0, nd = GX * GZ; VkImage tmp[FR] = {0};
    for (;; fr++) {
        double t = now() - t0; if (!start && t > warm) { start = now(); counted = 0; } if (verify ? fr == verify : start && now() - start > secs) break;
        int s = fr % FR; c = cb[s]; OK(WaitForFences(D, 1, &fe[s], 1, ~0ull)); { double q = now(); if (start && fprev && fn < 100000) ft[fn++] = q - fprev; fprev = q; } OK(ResetFences(D, 1, &fe[s])); if (verify && fr >= FR && !freerun) VHASH(s); OK(BeginCommandBuffer(c, &bi));
        if (newtex) { if (tmp[s]) DestroyImage(D, tmp[s], 0); static VkDeviceMemory tm[FR]; VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = 1, .format = 37, .extent = {64, 64, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = 7}; OK(CreateImage(D, &ici, 0, &tmp[s])); VkMemoryRequirements q; GetImageMemoryRequirements(D, tmp[s], &q); if (!tm[s]) { VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = mt(q.memoryTypeBits, 1)}; OK(AllocateMemory(D, &a, 0, &tm[s])); } OK(BindImageMemory(D, tmp[s], tm[s], 0)); INIT(tmp[s], 1, 1); full(c); }
        if (verify) { float* fu = (float*)((char*)us.p + s * 256); fu[0] = (fr * 37 % 101) / 101.f; fu[1] = (fr * 53 % 97) / 97.f; VkBufferCopy r = {s * 256, 768, 48}; CmdCopyBuffer(c, us.b, ubo.b, 1, &r); full(c); }
        float P1[16]; memcpy(P1, P0, 64);
        if (dyn) { inst_t* q = (inst_t*)((char*)dst.p + ((size_t)s << 20)); memcpy(q, inst.p, GX * GZ * sizeof(inst_t)); if (verify) for (int i = 0; i < GX * GZ; i++) q[i].pos[1] += fr % 5; VkBufferCopy r_ = {(VkDeviceSize)s << 20, 0, 1 << 20}; if (chain) {
                // junk overwritten by the data, both into the same place; then on to the vertex buffer, which first gets junk too
                VkBufferCopy w_ = {0, 0, 1 << 20}, o_ = {(VkDeviceSize)s << 20, 0, 1 << 20}; CmdCopyBuffer(c, junk.b, via.b, 1, &w_); full(c); CmdCopyBuffer(c, junk.b, dvb[fr % ring].b, 1, &w_); full(c); CmdCopyBuffer(c, dst.b, via.b, 1, &o_); full(c); CmdCopyBuffer(c, via.b, dvb[fr % ring].b, 1, &w_); full(c);
            } else { CmdCopyBuffer(c, dst.b, dvb[fr % ring].b, 1, &r_); full(c); } }
        for (int k = 0; k < ups; k++) { VkBufferCopy r_ = {(VkDeviceSize)(s * ups + k) * upb, (VkDeviceSize)(fr % 2 * ups + k * 7 % ups) * upb, upb}; CmdCopyBuffer(c, tsrc.b, tdst.b, 1, &r_); full(c); }
        for (uint64_t k = 0; k < wn; k++) wx = crunch(wk, 1 << 18, wx);
        if (uni) { OK(ResetDescriptorPool(D, fp[s], 0)); up = 0; if (verify) { G[2] = -4 - fr % 7; P1[0] = P0[0] * (1 + fr % 5 * .05f); } UPLOAD(gub, U, 48); if (getenv("BENCH_ODD") && fr > 20 && fr % 7 == 0) { CmdUpdateBuffer(c, pub.b, 0, 64, P1); full(c); } else UPLOAD(pub, P1, 64); bindset(c, fp[s], atlas.v); }
        else CmdBindDescriptorSets(c, 0, PL, 0, 1, &set[0], 0, 0);
        if (fr % light_n == 0) { begin(c, rp, fG, 16, 16); CmdBindPipeline(c, 0, pL); CmdDraw(c, 3, 1, 0, 0); end(c); }                       // lightmap, sampled by the terrain vertex shader
        VkDeviceSize z = 0;
        if (clears > 0 && clears & 1) { CmdClearColorImage(c, mask.i, 1, &cz, 1, &cr); full(c); }
        begin(c, rc, fC, W, HH); CmdBindVertexBuffers(c, 0, 1, &inst.b, &z); CmdBindIndexBuffer(c, ib.b, 0, 1); CmdBindPipeline(c, 0, pT); CmdDrawIndexedIndirect(c, ind.b, 0, nd, 20); CmdBindPipeline(c, 0, pC); CmdDrawIndexedIndirect(c, ind.b, nd * 20, nd, 20); end(c);
        if (clears >= 0) {   // depth clear, hand, depth clear
            if (clears & 2) { CmdClearDepthStencilImage(c, depth.i, 1, &dz, 1, &dr2); full(c); }
            begin(c, rh, fH, W, HH); CmdBindPipeline(c, 0, pC); CmdDrawIndexedIndirect(c, ind.b, (VkDeviceSize)nd * 20, 1, 20); end(c);
            if (clears & 4) { CmdClearDepthStencilImage(c, depth.i, 1, &dz, 1, &dr2); full(c); }
        }
        for (int p = 0; p < passes; p++) {                                                                        // entities, particles, weather, GUI: small draws, load + store
            if (uni) { if (p < copies) { if (verify) P1[5] = P0[5] * (1 + (fr + p) % 3 * .03f); UPLOAD(pub, P1, 64); } bindset(c, fp[s], atlas.v); }
            else if (p < copies) { VkBufferCopy r = {0, (VkDeviceSize)p * 4096, 4096}; CmdCopyBuffer(c, stage.b, dynv.b, 1, &r); full(c); }
            begin(c, rl, fL, W, HH); CmdBindPipeline(c, 0, pC); if (dyn) CmdBindVertexBuffers(c, 0, 1, &dvb[fr % ring].b, &z); CmdDrawIndexedIndirect(c, ind.b, (VkDeviceSize)(nd + p * 37 % (nd - 40)) * 20, 40, 20); end(c);
        }
        for (int p = 0; p < 2; p++) { begin(c, rp, fP[1 - p % 2], W, HH); if (uni) bindset(c, fp[s], p % 2 ? main1.v : main0.v); else CmdBindDescriptorSets(c, 0, PL, 0, 1, &set[1 + p % 2], 0, 0); CmdBindPipeline(c, 0, pP); CmdDraw(c, 3, 1, 0, 0); end(c); } // post chain
        if (freerun) { begin(c, rp, fK[fr % 8], W, HH); if (uni) bindset(c, fp[s], main0.v); else CmdBindDescriptorSets(c, 0, PL, 0, 1, &set[1], 0, 0); CmdBindPipeline(c, 0, pP); CmdDraw(c, 3, 1, 0, 0); end(c); }
        else if (verify && !screen) { VkBufferImageCopy r = {.imageSubresource = {1, 0, 0, 1}, .imageExtent = {W, HH, 1}}; CmdCopyImageToBuffer(c, main0.i, 1, vr[s].b, 1, &r); full(c); }
        OK(EndCommandBuffer(c)); c = cb[FR + s]; OK(BeginCommandBuffer(c, &bi));                                    // the swapchain blit, exactly as VulkanGpuSurface does it
        if (drawn == 2) { } else if (drawn) { begin(c, rp, fS, W, HH); if (uni) bindset(c, fp[s], main0.v); else CmdBindDescriptorSets(c, 0, PL, 0, 1, &set[1], 0, 0); CmdBindPipeline(c, 0, pP); CmdDraw(c, 3, 1, 0, 0); end(c); } else {
        VkImageMemoryBarrier2 ib2 = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, 0, 0, 0, 4096, 4096, 0, 7, ~0u, ~0u, swap.i, {1, 0, 1, 0, 1}}; VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib2}; CmdPipelineBarrier2KHR(c, &di);
        VkImageBlit bl = {{1, 0, 0, 1}, {{0, 0, 0}, {W, HH, 1}}, {1, 0, 0, 1}, {{0, HH, 0}, {W, 0, 1}}}; VkImageBlit part = {{1, 0, 0, 1}, {{0, 0, 0}, {W / 3, HH / 2, 1}}, {1, 0, 0, 1}, {{W / 2, 40, 0}, {W, HH - 9, 1}}}; int odd = fr >= 15 && fr % 5 == 0;
        VkMemoryBarrier2 tb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 4096, 0x18000, 4096, 0x18000}; VkDependencyInfo td = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &tb};
        if (screen == 2 && odd) { CmdBlitImage(c, main0.i, 1, swap.i, 7, 1, &part, 0); CmdPipelineBarrier2KHR(c, &td); }
        CmdBlitImage(c, main0.i, 1, swap.i, 7, 1, &bl, 0);
        if (screen == 3 && odd) { CmdPipelineBarrier2KHR(c, &td); CmdBlitImage(c, main0.i, 1, swap.i, 7, 1, &part, 0); }
        ib2.srcStageMask = ib2.srcAccessMask = 4096; ib2.dstStageMask = 65536; ib2.dstAccessMask = 0; ib2.oldLayout = 7; ib2.newLayout = 1; VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 4096, 2048, 65536, 98304}; di.memoryBarrierCount = 1; di.pMemoryBarriers = &mb; CmdPipelineBarrier2KHR(c, &di); }
        if (verify && screen && !freerun) { full(c); VkBufferImageCopy r = {.imageSubresource = {1, 0, 0, 1}, .imageExtent = {W, HH, 1}}; CmdCopyImageToBuffer(c, swap.i, 1, vr[s].b, 1, &r); full(c); }
        OK(EndCommandBuffer(c));
        VkCommandBufferSubmitInfo two[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb[s]}, {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = c}}; VkSubmitInfo2 s2 = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 2, .pCommandBufferInfos = two}; OK(QueueSubmit2KHR(Q, 1, &s2, fe[s])); counted++;
        if (freerun && fr % 8 == 7) {
            OK(DeviceWaitIdle(D)); for (int k = 0; k < 8; k++) { c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi)); VkBufferImageCopy r = {.imageSubresource = {1, 0, 0, 1}, .imageExtent = {W, HH, 1}}; CmdCopyImageToBuffer(c, keepim[k].i, 1, vr[0].b, 1, &r); full(c); OK(EndCommandBuffer(c)); si.commandBufferCount = 1; si.pCommandBuffers = &c; OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D)); VHASH(0); }
        }
    }
    OK(DeviceWaitIdle(D)); double el = now() - start; si.commandBufferCount = 1; si.pCommandBuffers = &c;
    if (verify) { for (int i = 0; i < FR && !freerun; i++) VHASH((fr + i) % FR); printf("verify %d frames: %016llx\n", verify, (unsigned long long)vh); if (rawf) fclose(rawf); fflush(stdout); _Exit(0); }
    c = cb[FR * 2]; OK(BeginCommandBuffer(c, &bi)); VkBufferImageCopy rc2 = {.imageSubresource = {1, 0, 0, 1}, .imageExtent = {W, HH, 1}}; CmdCopyImageToBuffer(c, main0.i, 1, rb.b, 1, &rc2); full(c); OK(EndCommandBuffer(c)); OK(QueueSubmit(Q, 1, &si, 0)); OK(DeviceWaitIdle(D));
    uint64_t h = 0xcbf29ce484222325ull; uint8_t* px = rb.p; for (int i = 0; i < W * HH * 4; i++) h = (h ^ px[i]) * 0x100000001b3ull;
    const char* out = getenv("BENCH_PPM"); if (out) { FILE* o = fopen(out, "wb"); fprintf(o, "P6\n%d %d\n255\n", W, HH); for (int i = 0; i < W * HH; i++) fwrite(px + i * 4, 1, 3, o); fclose(o); }
    if (getenv("BENCH_INFO")) printf("%d sections, %d faces\n", ns, nf);
    qsort(ft, fn, sizeof *ft, cmpd);
    if (fn > 8) printf("quiet %.3f p50 %.3f p95 %.3f p99 %.3f | ", ft[fn / 5] * 1000, ft[fn / 2] * 1000, ft[fn * 95 / 100] * 1000, ft[fn * 99 / 100] * 1000);   // 20th percentile: frames other apps did not disturb
    printf("%.3f ms/frame  %6.1f fps  pipelines %.1f ms  image %016llx  [%s %s]\n", el * 1000 / counted, counted / el, tp * 1000, (unsigned long long)h, dr.driverName, dr.driverInfo);
    fflush(stdout); if (getenv("BENCH_DESTROY")) DestroyDevice(D, 0); _Exit(0);
}
