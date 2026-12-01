#include "ui_backend.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_wgpu.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#if defined(__APPLE__)
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>
#endif

extern "C" WGPUSurface ui_backend_create_surface(WGPUInstance instance, GLFWwindow* window) {
    ImGui_ImplWGPU_CreateSurfaceInfo info = {};
    info.Instance = instance;
#if defined(__APPLE__)
    info.System = "cocoa";
    info.RawWindow = (void*)glfwGetCocoaWindow(window);
#else
#error "ui_backend_create_surface: only macOS is wired up so far"
#endif
    return ImGui_ImplWGPU_CreateWGPUSurfaceHelper(&info);
}

extern "C" bool ui_backend_init(GLFWwindow* window, WGPUDevice device, WGPUTextureFormat target_format) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    if (!ImGui_ImplGlfw_InitForOther(window, true)) return false;

    ImGui_ImplWGPU_InitInfo init_info;
    init_info.Device = device;
    init_info.NumFramesInFlight = 3;
    init_info.RenderTargetFormat = target_format;
    init_info.DepthStencilFormat = WGPUTextureFormat_Undefined;
    return ImGui_ImplWGPU_Init(&init_info);
}

extern "C" void ui_backend_new_frame(void) {
    ImGui_ImplWGPU_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

extern "C" void ui_backend_render(WGPURenderPassEncoder pass) {
    ImGui::Render();
    ImGui_ImplWGPU_RenderDrawData(ImGui::GetDrawData(), pass);
}

extern "C" void ui_backend_shutdown(void) {
    ImGui_ImplWGPU_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

extern "C" UiMouse ui_backend_mouse(void) {
    const ImGuiIO& io = ImGui::GetIO();
    return UiMouse{io.MouseDelta.x, io.MouseDelta.y, io.MouseWheel};
}
