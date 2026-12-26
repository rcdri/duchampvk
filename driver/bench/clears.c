// Random mixes of full-screen clears and everything that can see the image, to check that postponing clears changes nothing.
//   clears <driver.so> v.spv f.spv fs.spv <first seed> <seeds> [ops]     prints one hash per seed; compare with ARM's driver
//   shaders: bench/clears.vert, clears.frag, and clears.frag with -DSAMPLE. As in the game, a full barrier follows everything.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <android/dlext.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct hw_module; struct hw_methods { int (*open)(struct hw_module*, const char*, void**); };
struct hw_module { uint32_t tag; uint16_t a, b; const char *id, *name, *author; struct hw_methods* methods; };
typedef struct { char common[120]; PFN_vkEnumerateInstanceExtensionProperties e; PFN_vkCreateInstance ci; PFN_vkGetInstanceProcAddr gipa; } hal;
#define OK(x) do { VkResult r_ = x; if (r_) { printf("FAILED: %s = %d\n", #x, r_); return 1; } } while (0)
#define I_(n) PFN_vk##n n = (PFN_vk##n)H->gipa(I, "vk" #n);
#define D_(n) PFN_vk##n n = (PFN_vk##n)GetDeviceProcAddr(D, "vk" #n);

enum { W = 300, HT = 280, SLOT = W * HT * 4, SLOTS = 24, NCB = 3 };
static uint64_t rs; static uint32_t rnd(uint32_t n) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 20) % n; }
int main(int ac, char** v) {
    if (ac < 7) return 2; void* lib = NULL; int ops = ac > 7 ? atoi(v[7]) : 120;
    if (!strncmp(v[1], "/vendor", 7)) { void* a = dlopen("libdl_android.so", RTLD_NOW); struct android_namespace_t* (*ns)(const char*) = a ? dlsym(a, "android_get_exported_namespace") : 0; android_dlextinfo x = {.flags = ANDROID_DLEXT_USE_NAMESPACE, .library_namespace = ns ? ns("sphal") : 0}; if (x.library_namespace) lib = android_dlopen_ext(v[1], RTLD_NOW, &x); }
    if (!lib) lib = dlopen(v[1], RTLD_NOW);
    if (!lib) { puts(dlerror()); return 1; }
    struct hw_module* m = dlsym(lib, "HMI"); hal* H; if (!m || m->methods->open(m, "vk0", (void**)&H)) return 1;
    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}; VkInstanceCreateInfo ic = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai}; VkInstance I; OK(H->ci(&ic, 0, &I));
    I_(EnumeratePhysicalDevices) I_(GetPhysicalDeviceMemoryProperties) I_(CreateDevice) I_(GetPhysicalDeviceFeatures2) I_(GetDeviceProcAddr)
    uint32_t one = 1; VkPhysicalDevice P; EnumeratePhysicalDevices(I, &one, &P); VkPhysicalDeviceMemoryProperties mp; GetPhysicalDeviceMemoryProperties(P, &mp);

    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .synchronization2 = 1};
    float pr = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &pr}; VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi}; VkDevice D; OK(CreateDevice(P, &di, 0, &D));
    D_(CreateBuffer) D_(GetBufferMemoryRequirements) D_(AllocateMemory) D_(BindBufferMemory) D_(MapMemory) D_(CreateImage) D_(DestroyImage) D_(FreeMemory) D_(GetImageMemoryRequirements) D_(BindImageMemory) D_(CreateImageView) D_(DestroyImageView) D_(CreateSampler) D_(CreateShaderModule) D_(CreateDescriptorSetLayout) D_(CreatePipelineLayout) D_(CreateRenderPass2) D_(CreateFramebuffer) D_(DestroyFramebuffer) D_(CreateGraphicsPipelines) D_(CreateDescriptorPool) D_(AllocateDescriptorSets) D_(UpdateDescriptorSets) D_(CreateCommandPool) D_(AllocateCommandBuffers) D_(BeginCommandBuffer) D_(EndCommandBuffer) D_(CmdPipelineBarrier2) D_(CmdBeginRenderPass2) D_(CmdEndRenderPass2) D_(CmdBindPipeline) D_(CmdBindDescriptorSets) D_(CmdPushConstants) D_(CmdDraw) D_(CmdCopyImageToBuffer) D_(CmdCopyBufferToImage) D_(CmdCopyImage) D_(CmdClearColorImage) D_(CmdClearDepthStencilImage) D_(GetDeviceQueue) D_(QueueSubmit2) D_(DeviceWaitIdle)
    VkMemoryRequirements q; VkDeviceMemory mem; VkBuffer B; uint8_t* p; VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = SLOT * SLOTS, .usage = 3}; OK(CreateBuffer(D, &bc, 0, &B)); GetBufferMemoryRequirements(D, B, &q); uint32_t t = 0; while (!(q.memoryTypeBits >> t & 1) || (mp.memoryTypes[t].propertyFlags & 6) != 6) t++; VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = t}; OK(AllocateMemory(D, &ma, 0, &mem)); OK(BindBufferMemory(D, B, mem, 0)); OK(MapMemory(D, mem, 0, VK_WHOLE_SIZE, 0, (void**)&p));
    VkShaderModule sm[3]; static uint32_t code[65536]; for (int k = 0; k < 3; k++) { FILE* o = fopen(v[2 + k], "rb"); if (!o) return 2; size_t z = fread(code, 1, sizeof code, o); fclose(o); VkShaderModuleCreateInfo c = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = z, .pCode = code}; OK(CreateShaderModule(D, &c, 0, &sm[k])); }
    VkSamplerCreateInfo sc = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = 2, .addressModeV = 2, .addressModeW = 2}; VkSampler smp; OK(CreateSampler(D, &sc, 0, &smp));
    VkDescriptorSetLayoutBinding lb = {0, 1, 1, 16, 0}; VkDescriptorSetLayoutCreateInfo lc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &lb}; VkDescriptorSetLayout dl; OK(CreateDescriptorSetLayout(D, &lc, 0, &dl)); VkPushConstantRange pcr = {17, 0, 32}; VkPipelineLayoutCreateInfo pc = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr}; VkPipelineLayout pl; OK(CreatePipelineLayout(D, &pc, 0, &pl));
    VkRenderPass rp[3];   // 0: depth loads, 1: depth clears, 2: colour only
    for (int k = 0; k < 3; k++) {
        VkAttachmentDescription2 ad[2] = {{VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, 0, 0, 37, 1, 0, 0, 2, 1, 1, 1}, {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, 0, 0, 126, 1, k == 1, 0, 2, 1, 1, 1}};
        VkAttachmentReference2 ar[2] = {{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, 0, 0, 1, 1}, {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, 0, 1, 1, 2}}; VkSubpassDescription2 sd = {VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .colorAttachmentCount = 1, .pColorAttachments = ar, .pDepthStencilAttachment = k < 2 ? ar + 1 : 0};
        VkRenderPassCreateInfo2 rc = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, .attachmentCount = k < 2 ? 2 : 1, .pAttachments = ad, .subpassCount = 1, .pSubpasses = &sd}; OK(CreateRenderPass2(D, &rc, 0, &rp[k]));
    }
    VkPipeline pi[2];   // 0: depth test and write, 1: colour only, shows a depth image
    for (int k = 0; k < 2; k++) {
        VkPipelineShaderStageCreateInfo ss[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 1, .module = sm[0], .pName = "main"}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 16, .module = sm[1 + k], .pName = "main"}}; VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}; VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = 3};
        VkViewport vp = {0, 0, W, HT, 0, 1}; VkRect2D sr = {{0, 0}, {W, HT}}; VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sr}; VkPipelineRasterizationStateCreateInfo rr = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1}; VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1};
        VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = 1, .depthWriteEnable = 1, .depthCompareOp = 3}; VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 15}; VkPipelineColorBlendStateCreateInfo bs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba};
        VkGraphicsPipelineCreateInfo gc = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = ss, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs, .pRasterizationState = &rr, .pMultisampleState = &ms, .pDepthStencilState = k ? 0 : &ds, .pColorBlendState = &bs, .layout = pl, .renderPass = rp[k * 2]}; OK(CreateGraphicsPipelines(D, 0, 1, &gc, 0, &pi[k]));
    }
    VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = 2}; VkCommandPool pool; OK(CreateCommandPool(D, &cp, 0, &pool)); VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = NCB * 2}; VkCommandBuffer cb[NCB * 2], c, early = 0; OK(AllocateCommandBuffers(D, &ca, cb)); VkQueue Q; GetDeviceQueue(D, 0, 0, &Q); VkCommandBufferBeginInfo bb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = 1};
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 65536, 0x18000, 65536, 0x18000}; VkDependencyInfo full = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
#define FULL CmdPipelineBarrier2(c, &full)
    // With CLEARS_IRIS=1 a barrier with exact stages comes before every command too, as Iris does it.
    int iris = getenv("CLEARS_IRIS") != NULL; VkMemoryBarrier2 xm = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 0x8002 | 0x900000000ull, 0x1540 | 0x1000, 0, 0x18000}; VkDependencyInfo xd = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &xm};
#define PRE(to) (iris ? (xm.dstStageMask = (to), CmdPipelineBarrier2(c, &xd)) : (void)0)
#define CmdBeginRenderPass2(c, ...) (PRE(0x8002), (CmdBeginRenderPass2)(c, __VA_ARGS__))
#define CmdClearDepthStencilImage(c, ...) (PRE(0x800000000ull), (CmdClearDepthStencilImage)(c, __VA_ARGS__))
#define CmdClearColorImage(c, ...) (PRE(0x800000000ull), (CmdClearColorImage)(c, __VA_ARGS__))
#define CmdCopyImageToBuffer(c, ...) (PRE(0x100000000ull), (CmdCopyImageToBuffer)(c, __VA_ARGS__))
#define CmdCopyBufferToImage(c, ...) (PRE(0x100000000ull), (CmdCopyBufferToImage)(c, __VA_ARGS__))
#define CmdCopyImage(c, ...) (PRE(0x100000000ull), (CmdCopyImage)(c, __VA_ARGS__))
#define SEND do { OK(EndCommandBuffer(c)); VkCommandBufferSubmitInfo cs[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = early}, {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = c}}; if (early) { CmdPipelineBarrier2(early, &full); OK(EndCommandBuffer(early)); } VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = early ? 2 : 1, .pCommandBufferInfos = early ? cs : cs + 1}; early = 0; OK(QueueSubmit2(Q, 1, &si, 0)); if (++cur == NCB) { OK(DeviceWaitIdle(D)); cur = 0; } c = cb[cur]; OK(BeginCommandBuffer(c, &bb)); } while (0)
    int first = atoi(v[5]), seeds = atoi(v[6]), cur = 0; VkDescriptorPoolSize ps = {1, 3 * (uint32_t)seeds}; VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 3 * seeds, .poolSizeCount = 1, .pPoolSizes = &ps}; VkDescriptorPool dpl; OK(CreateDescriptorPool(D, &dp, 0, &dpl)); c = cb[0]; OK(BeginCommandBuffer(c, &bb));
    for (int seed = first; seed < first + seeds; seed++) {
        rs = 88172645463325252ull ^ (uint64_t)seed * 0x9E3779B97F4A7C15ull; for (int k = 0; k < 8; k++) rnd(2); memset(p, 0, SLOT * SLOTS);
        VkImage im[4]; VkImageView iv[4]; VkDeviceMemory me[4]; VkFramebuffer fb[4]; VkDescriptorSet ds[3]; int shown = rnd(3);   // 0 and 1 depth, 2 colour, 3 a mask that is cleared and shown but rarely drawn into; shown: how many depth images shaders ever see
        for (int k = 0; k < 4; k++) {
            VkImageCreateInfo i2 = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = 1, .format = k < 2 ? 126 : 37, .extent = {W, HT, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = k < 2 ? 0x27 : 0x17}; OK(CreateImage(D, &i2, 0, &im[k])); GetImageMemoryRequirements(D, im[k], &q); t = 0; while (!(q.memoryTypeBits >> t & 1)) t++; ma.allocationSize = q.size; ma.memoryTypeIndex = t; OK(AllocateMemory(D, &ma, 0, &me[k])); OK(BindImageMemory(D, im[k], me[k], 0));
            VkImageViewCreateInfo w = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im[k], .viewType = 1, .format = i2.format, .subresourceRange = {k < 2 ? 2 : 1, 0, 1, 0, 1}}; OK(CreateImageView(D, &w, 0, &iv[k]));
        }
        for (int k = 0; k < 4; k++) { VkImageView at[2] = {iv[k < 3 ? 2 : 3], iv[k < 2 ? k : 0]}; VkFramebufferCreateInfo fc = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp[k < 2 ? 0 : 2], .attachmentCount = k < 2 ? 2 : 1, .pAttachments = at, .width = W, .height = HT, .layers = 1}; OK(CreateFramebuffer(D, &fc, 0, &fb[k])); }
        for (int k = 0; k < 3; k++) { if (k < 2 && k >= shown) continue; VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpl, .descriptorSetCount = 1, .pSetLayouts = &dl}; OK(AllocateDescriptorSets(D, &da, &ds[k])); VkDescriptorImageInfo ii = {smp, iv[k < 2 ? k : 3], 1}; VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds[k], .descriptorCount = 1, .descriptorType = 1, .pImageInfo = &ii}; UpdateDescriptorSets(D, 1, &wr, 0, 0); }
#define LAYOUT(k, old) do { VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, 0, 65536, 0x18000, 65536, 0x18000, old, 1, ~0u, ~0u, im[k], {k < 2 ? 2 : 1, 0, 1, 0, 1}}; VkDependencyInfo dd = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib}; CmdPipelineBarrier2(c, &dd); } while (0)
#define CLEAR(k) do { VkClearDepthStencilValue z = {(rnd(1000) + 1) / 1001.f, 0}; VkImageSubresourceRange r = {2, 0, 1, 0, 1}; CmdClearDepthStencilImage(c, im[k], 1, &z, 1, &r); FULL; } while (0)
#define CLEARC(k) do { float q = rnd(3) / 2.f; VkClearColorValue z = {{q, 1 - q, q, 1}}; VkImageSubresourceRange r = {1, 0, 1, 0, 1}; CmdClearColorImage(c, im[k], 1, &z, 1, &r); FULL; } while (0)
#define SAVE(k, slot) do { VkBufferImageCopy r = {(VkDeviceSize)(slot) * SLOT, 0, 0, {(k) < 2 ? 2 : 1, 0, 0, 1}, {0, 0, 0}, {W, HT, 1}}; CmdCopyImageToBuffer(c, im[k], 1, B, 1, &r); FULL; } while (0)
        // Like the game: the first layout change of a new image goes into a command buffer that is submitted before this one,
        // although some of this one is recorded already.
        early = cb[NCB + cur]; OK(BeginCommandBuffer(early, &bb));
        for (int k = 0; k < 4; k++) { VkCommandBuffer main = c; c = early; LAYOUT(k, 0); c = main; if (!k) CLEAR(0); }
        CLEARC(3); CLEAR(0); CLEAR(1); { VkClearColorValue z = {{0}}; VkImageSubresourceRange r = {1, 0, 1, 0, 1}; CmdClearColorImage(c, im[2], 1, &z, 1, &r); FULL; }
        for (int o = 0; o < ops; o++) {
            int k = rnd(2), what = rnd(23);
            if (what < 4) CLEAR(k);
            else if (what < 10) {   // 4-6 load, 7 clear, 8 colour only, 9 show a depth image
                int kind = what < 7 ? 0 : what == 7 ? 1 : 2; if (what == 9 && !shown) continue;
                bool part = rnd(4) == 0; VkRect2D area = {{0, 0}, {W, HT}}; if (part) { area.offset.x = rnd(W / 2); area.offset.y = rnd(HT / 2); area.extent.width = 1 + rnd(W / 2); area.extent.height = 1 + rnd(HT / 2); }
                VkClearValue cv[2] = {0}; cv[1].depthStencil.depth = rnd(1000) / 1000.f; int fbk = kind == 2 ? 2 : k; VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, rp[kind], fb[fbk], area, kind == 1 ? 2 : 0, kind == 1 ? cv : 0}; VkSubpassBeginInfo sb = {VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO}; VkSubpassEndInfo se = {VK_STRUCTURE_TYPE_SUBPASS_END_INFO}; CmdBeginRenderPass2(c, &rb, &sb);
                int draws = what == 9 ? 1 : kind == 2 ? 0 : rnd(3); for (int n = 0; n < draws; n++) { float u[8] = {rnd(256) / 255.f, rnd(256) / 255.f, rnd(256) / 255.f, 1, rnd(1000) / 1000.f, rnd(1000) / 1000.f, rnd(200) / 100.f - 1, 0}; CmdBindPipeline(c, 0, pi[what == 9]); if (what == 9) CmdBindDescriptorSets(c, 0, pl, 0, 1, &ds[k % shown], 0, 0); CmdPushConstants(c, pl, 17, 0, 32, u); CmdDraw(c, 3, 1, 0, 0); }
                CmdEndRenderPass2(c, &se); FULL;
            } else if (what < 12) SAVE(rnd(4) ? k : 3, rnd(SLOTS - 4));
            else if (what == 12) { VkImageCopy r = {{2, 0, 0, 1}, {0, 0, 0}, {2, 0, 0, 1}, {0, 0, 0}, {W, HT, 1}}; if (rnd(2)) r.extent.width = W / 2; CmdCopyImage(c, im[k], 1, im[!k], 1, 1, &r); FULL; }
            else if (what == 13) { LAYOUT(k, 0); CLEAR(k); }
            else if (what == 14) LAYOUT(k, 1);
            else if (what < 18) CLEARC(3);
            else if (what == 18) CLEARC(2);
            else if (what == 19) { VkBufferImageCopy r = {(VkDeviceSize)rnd(SLOTS - 4) * SLOT, 0, 0, {1, 0, 0, 1}, {0, 0, 0}, {W, rnd(2) ? HT : HT / 2, 1}}; CmdCopyBufferToImage(c, B, im[2 + rnd(2)], 1, 1, &r); FULL; }
            else if (what == 20 || what == 21) {   // draw into the mask, or show it
                int show = what == 20 || rnd(3); VkRect2D area = {{0, 0}, {W, HT}}; if (!rnd(4)) area.extent.width = W / 3; VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, rp[2], fb[show ? 2 : 3], area}; VkSubpassBeginInfo sb = {VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO}; VkSubpassEndInfo se = {VK_STRUCTURE_TYPE_SUBPASS_END_INFO}; float u[8] = {rnd(256) / 255.f, rnd(256) / 255.f, rnd(256) / 255.f, 1, .5f, .5f, rnd(200) / 100.f - 1, 0};
                int src = show ? 2 : shown ? (int)rnd(shown) : -1; CmdBeginRenderPass2(c, &rb, &sb); if (src >= 0) { CmdBindPipeline(c, 0, pi[1]); CmdBindDescriptorSets(c, 0, pl, 0, 1, &ds[src], 0, 0); CmdPushConstants(c, pl, 17, 0, 32, u); CmdDraw(c, 3, 1, 0, 0); } CmdEndRenderPass2(c, &se); FULL;
            } else SEND;
        }
        for (int k = 0; k < 4; k++) SAVE(k, SLOTS - 4 + k); if (rnd(2)) { CLEAR(0); CLEAR(1); }   // sometimes destroy images whose clear is still owed
        SEND; OK(DeviceWaitIdle(D)); uint64_t h = 1469598103934665603ull; for (size_t n = 0; n < (size_t)SLOT * SLOTS / 8; n++) h = (h ^ ((uint64_t*)p)[n]) * 1099511628211ull; printf("%d %016llx\n", seed, (unsigned long long)h);
        for (int k = 0; k < 4; k++) { DestroyFramebuffer(D, fb[k], 0); DestroyImageView(D, iv[k], 0); DestroyImage(D, im[k], 0); FreeMemory(D, me[k], 0); }
    }
    fflush(stdout); _Exit(0);
}
