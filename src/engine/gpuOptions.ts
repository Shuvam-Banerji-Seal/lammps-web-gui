/**
 * The options with which Chrome on Linux gives WebGPU the computer's GPU. As Chrome's page on headless testing says
 * (developer.chrome.com/blog/supercharge-web-ai-testing): --use-angle=vulkan "tells Chrome to use the Vulkan backend for
 * ANGLE", --enable-features=Vulkan "enables Vulkan graphics backend for compositing and rasterization in Chrome",
 * --disable-vulkan-surface "disables the VK_KHR_surface vulkan instance extension", and --enable-unsafe-webgpu "enables the
 * experimental WebGPU API in Chrome on Linux and disables the adapters blocklist."
 * Measured with Chrome 149 and an NVIDIA A100 on a server (headless, and in a window on a virtual display): with these the
 * engine gets the GPU; with --enable-unsafe-webgpu and --enable-features=Vulkan alone it gets the software adapter.
 */
export const LINUX_GPU_OPTIONS = '--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface';
