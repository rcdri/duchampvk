// End-to-end test: Zalith's own loader library -> Android Vulkan loader -> duchampvk -> ARM driver, with a real swapchain.
//   chain <plugin lib dir> <cache dir> <dir with Zalith's libdriver_helper.so>
#define VK_USE_PLATFORM_ANDROID_KHR
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <media/NdkImageReader.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define OK(x) do { int r_ = (x); if (r_) { printf("FAIL %s = %d\n", #x, r_); return 1; } } while (0)
// Every frame is one solid color that encodes its number (white is painted first and must never show). The consumer may
// skip frames, but what it gets has to be uniform, never white, and always newer than the last one.
static int bad, last = -1;
static void drain(void* c, AImageReader* r) {
    for (AImage* i = NULL; AImageReader_acquireNextImage(r, &i) == AMEDIA_OK && i; i = NULL) {
        uint8_t* p = NULL; int n = 0, rs = 0, w = 0, h = 0; AImage_getPlaneData(i, 0, &p, &n); AImage_getPlaneRowStride(i, 0, &rs); AImage_getWidth(i, &w); AImage_getHeight(i, &h);
        int v = p ? p[0] : 255; bool torn = false; for (int y = 0; p && y < h && !torn; y += 97) for (int x = 0; x < w; x += 61) if (p[y * rs + x * 4] != v) { torn = true; break; }
        if (torn || v == 255 || v <= last) bad++;
        last = v; ++*(int*)c; AImage_delete(i);
    }
}
int main(int ac, char** av) {
    char p[512]; snprintf(p, sizeof p, "%s/libdriver_helper.so", av[3]); void* h = dlopen(p, RTLD_NOW); if (!h) { puts(dlerror()); return 1; }
    void* (*load)(const char*, const char*, const char*, const char*) = dlsym(h, "loadCustomVulkan"); const char* (*err)(void) = dlsym(h, "getCustomDriverError");
    void* vk = load("libvulkan_duchampvk.so", av[1], av[2], "mali"); if (!vk) { { const char* de = dlerror(); printf("FAIL loadCustomVulkan: %s (%s)\n", err(), de ? de : "-"); } return 1; } puts("loadCustomVulkan ok");
    PFN_vkGetInstanceProcAddr g = dlsym(vk, "vkGetInstanceProcAddr"); VkInstance I; const char* ie[] = {"VK_KHR_surface", "VK_KHR_android_surface"};
    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2}; VkInstanceCreateInfo ic = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai, .enabledExtensionCount = 2, .ppEnabledExtensionNames = ie};
    OK(((PFN_vkCreateInstance)g(0, "vkCreateInstance"))(&ic, 0, &I));
#define F(n) PFN_vk##n n = (PFN_vk##n)g(I, "vk" #n); if (!n) { puts("FAIL missing " #n); return 1; }
    F(EnumeratePhysicalDevices) F(EnumerateDeviceExtensionProperties) F(GetPhysicalDeviceFeatures2) F(CreateDevice) F(CreateAndroidSurfaceKHR) F(CreateSwapchainKHR) F(GetSwapchainImagesKHR) F(AcquireNextImageKHR) F(QueuePresentKHR) F(GetDeviceQueue)
    F(CreateCommandPool) F(AllocateCommandBuffers) F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdPipelineBarrier2KHR) F(CmdClearColorImage) F(QueueSubmit) F(QueueWaitIdle) F(CreateFence) F(WaitForFences) F(ResetFences) F(GetPhysicalDeviceSurfaceCapabilitiesKHR)
    uint32_t n = 1; VkPhysicalDevice P; EnumeratePhysicalDevices(I, &n, &P); n = 0; EnumerateDeviceExtensionProperties(P, 0, &n, 0); VkExtensionProperties* e = calloc(n, sizeof *e); EnumerateDeviceExtensionProperties(P, 0, &n, e);
    const char* want[] = {"VK_KHR_synchronization2", "VK_EXT_vertex_attribute_divisor", "VK_KHR_swapchain"}; for (int k = 0; k < 3; k++) { int f = 0; for (uint32_t i = 0; i < n; i++) f |= !strcmp(e[i].extensionName, want[k]); printf("%s: %s\n", want[k], f ? "yes" : "NO"); }
    // the exact feature set Minecraft 26.4.1 requires
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT dv = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT}; VkPhysicalDeviceSynchronization2Features s2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, &dv};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &s2}; VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; GetPhysicalDeviceFeatures2(P, &f);
    // what Iris 1.12.5 adds to that
    int iris = f.features.independentBlend && f.features.fragmentStoresAndAtomics && f.features.vertexPipelineStoresAndAtomics && f.features.shaderStorageImageWriteWithoutFormat && f.features.shaderStorageBufferArrayDynamicIndexing && f.features.shaderSampledImageArrayDynamicIndexing
        && f12.descriptorBindingSampledImageUpdateAfterBind && f12.descriptorBindingStorageBufferUpdateAfterBind && f12.descriptorBindingPartiallyBound && f12.descriptorBindingUpdateUnusedWhilePending; printf("Iris required features: %s\n", iris ? "all present" : "MISSING");
    int all = f.features.multiDrawIndirect && f.features.drawIndirectFirstInstance && f.features.samplerAnisotropy && f11.shaderDrawParameters && f12.timelineSemaphore && f12.hostQueryReset && s2.synchronization2 && dv.vertexAttributeInstanceRateDivisor; printf("Minecraft 26.4.1 required features: %s\n", all ? "all present" : "MISSING");
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT dv2 = {dv.sType, 0, 1, 0}; VkPhysicalDeviceSynchronization2Features s22 = {s2.sType, &dv2, 1}; VkPhysicalDeviceVulkan12Features g12 = {f12.sType, &s22, .timelineSemaphore = 1, .hostQueryReset = 1}; VkPhysicalDeviceVulkan11Features g11 = {f11.sType, &g12, .shaderDrawParameters = 1};
    VkPhysicalDeviceFeatures2 g2 = {f.sType, &g11, {.multiDrawIndirect = 1, .drawIndirectFirstInstance = 1, .samplerAnisotropy = 1, .independentBlend = 1, .fragmentStoresAndAtomics = 1, .vertexPipelineStoresAndAtomics = 1, .shaderStorageImageWriteWithoutFormat = 1}}; float pr = 1; VkDeviceQueueCreateInfo qc = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &pr}; VkDeviceCreateInfo dc = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &g2, 0, 1, &qc, 0, 0, 3, want}; VkDevice D; OK(CreateDevice(P, &dc, 0, &D)); puts("device ok");
    AImageReader* r; OK(AImageReader_newWithUsage(1220, 2712, AIMAGE_FORMAT_RGBA_8888, AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, 4, &r)); int got = 0; AImageReader_ImageListener l = {&got, drain}; AImageReader_setImageListener(r, &l); ANativeWindow* w; OK(AImageReader_getWindow(r, &w));
    VkAndroidSurfaceCreateInfoKHR si = {VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR, .window = w}; VkSurfaceKHR S; OK(CreateAndroidSurfaceKHR(I, &si, 0, &S)); VkSurfaceCapabilitiesKHR cp; OK(GetPhysicalDeviceSurfaceCapabilitiesKHR(P, S, &cp));
    VkSwapchainCreateInfoKHR sc = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = S, .minImageCount = cp.minImageCount, .imageFormat = 37, .imageExtent = cp.currentExtent, .imageArrayLayers = 1, .imageUsage = 2, .preTransform = cp.currentTransform, .compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, .presentMode = VK_PRESENT_MODE_FIFO_KHR}; VkSwapchainKHR C; OK(CreateSwapchainKHR(D, &sc, 0, &C)); n = 0; GetSwapchainImagesKHR(D, C, &n, 0); VkImage im[16]; GetSwapchainImagesKHR(D, C, &n, im); printf("swapchain ok, %u images\n", n);
    // Same submission pattern as the game: draw into an off-screen image, then in a second command buffer transition the
    // swapchain image from UNDEFINED with source stage NONE, blit, and wait for the acquire semaphore at ALL_COMMANDS.
    F(CreateImage) F(GetImageMemoryRequirements) F(AllocateMemory) F(BindImageMemory) F(CmdBlitImage) F(CreateSemaphore) F(QueueSubmit2KHR)
    VkQueue Q; GetDeviceQueue(D, 0, 0, &Q); VkCommandPoolCreateInfo pc = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = 2}; VkCommandPool cpool; OK(CreateCommandPool(D, &pc, 0, &cpool));
    enum { FR = 2, NS = 8 }; VkCommandBuffer cb[FR * 2]; VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .commandBufferCount = FR * 2}; OK(AllocateCommandBuffers(D, &ca, cb));
    VkFence fe[FR]; for (int k = 0; k < FR; k++) { VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = 1}; OK(CreateFence(D, &fi, 0, &fe[k])); }
    VkSemaphore as[NS], ps[16]; VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; for (int k = 0; k < NS; k++) OK(CreateSemaphore(D, &sci, 0, &as[k])); for (uint32_t k = 0; k < n; k++) OK(CreateSemaphore(D, &sci, 0, &ps[k]));
    VkImage off; VkImageCreateInfo oi = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = 1, .format = 37, .extent = {cp.currentExtent.width, cp.currentExtent.height, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = 0x17}; OK(CreateImage(D, &oi, 0, &off)); VkMemoryRequirements mr; GetImageMemoryRequirements(D, off, &mr); VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)__builtin_ctz(mr.memoryTypeBits)}; VkDeviceMemory om; OK(AllocateMemory(D, &ma, 0, &om)); OK(BindImageMemory(D, off, om, 0));
    F(DestroySwapchainKHR) F(DestroyImage) F(FreeMemory) int fresh = 1;
    int N = getenv("CHAIN_FRAMES") ? atoi(getenv("CHAIN_FRAMES")) : 180; for (int k = 0; k < N; k++) {
        if (k == 60 || k == 120) {   // like turning the phone or coming back to the game: a new swapchain, a new picture
            OK(QueueWaitIdle(Q)); VkSwapchainKHR old = C; sc.oldSwapchain = old; OK(CreateSwapchainKHR(D, &sc, 0, &C)); DestroySwapchainKHR(D, old, 0); n = 16; OK(GetSwapchainImagesKHR(D, C, &n, im));
            DestroyImage(D, off, 0); FreeMemory(D, om, 0); OK(CreateImage(D, &oi, 0, &off)); OK(AllocateMemory(D, &ma, 0, &om)); OK(BindImageMemory(D, off, om, 0)); fresh = 1;
        }
        int f0 = k % FR; OK(WaitForFences(D, 1, &fe[f0], 1, ~0ull)); OK(ResetFences(D, 1, &fe[f0])); uint32_t x; OK(AcquireNextImageKHR(D, C, ~0ull, as[k % NS], 0, &x)); VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VkCommandBuffer c = cb[f0]; OK(BeginCommandBuffer(c, &bi)); VkMemoryBarrier2 full = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 65536, 98304, 65536, 98304}; VkDependencyInfo fd = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &full};
        VkImageMemoryBarrier2 b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, 0, 65536, 0, 65536, 98304, 0, 1, ~0u, ~0u, off, {1, 0, 1, 0, 1}}; VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b}; if (fresh) CmdPipelineBarrier2KHR(c, &di); fresh = 0;
        VkClearColorValue junk = {{1, 1, 1, 1}}, cv = {{(k % 200) / 255.f, .5f, .25f, 1}}; CmdClearColorImage(c, off, 1, &junk, 1, &b.subresourceRange); CmdPipelineBarrier2KHR(c, &fd); CmdClearColorImage(c, off, 1, &cv, 1, &b.subresourceRange); CmdPipelineBarrier2KHR(c, &fd); OK(EndCommandBuffer(c));
        c = cb[FR + f0]; OK(BeginCommandBuffer(c, &bi)); b.image = im[x]; b.srcStageMask = 0; b.srcAccessMask = 0; b.dstStageMask = b.dstAccessMask = 4096; b.newLayout = 7; CmdPipelineBarrier2KHR(c, &di);
        int w0 = cp.currentExtent.width, h0 = cp.currentExtent.height; VkImageBlit bl = {{1, 0, 0, 1}, {{0, 0, 0}, {w0, h0, 1}}, {1, 0, 0, 1}, {{0, h0, 0}, {w0, 0, 1}}}; CmdBlitImage(c, off, 1, im[x], 7, 1, &bl, 0);
        b.srcStageMask = b.srcAccessMask = 4096; b.dstStageMask = 65536; b.dstAccessMask = 0; b.oldLayout = 7; b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR; VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, 4096, 2048, 65536, 98304}; di.memoryBarrierCount = 1; di.pMemoryBarriers = &mb; CmdPipelineBarrier2KHR(c, &di); OK(EndCommandBuffer(c));
        VkCommandBufferSubmitInfo ci[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb[f0]}, {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = c}}; VkSemaphoreSubmitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = as[k % NS], .stageMask = 65536}, gi = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = ps[x], .stageMask = 4096};
        VkSubmitInfo2 su[2] = {{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci[0]}, {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wi, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci[1], .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &gi}}; OK(QueueSubmit2KHR(Q, 2, su, fe[f0]));
        VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1, .pWaitSemaphores = &ps[x], .swapchainCount = 1, .pSwapchains = &C, .pImageIndices = &x}; OK(QueuePresentKHR(Q, &pi)); }
    OK(QueueWaitIdle(Q)); for (int k = 0; k < 100 && last != N - 1; k++) usleep(10000);
    printf("presented %d frames, consumer received %d, wrong, torn or out of order: %d, last frame %s\n", N, got, bad, last == N - 1 ? "ok" : "MISSING"); fflush(stdout); _Exit(bad || last != N - 1);
}
