#include "ui_backend.h"

#include "imgui.h"
#include "imgui_internal.h" // DockBuilder API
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
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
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

extern "C" void ui_backend_dockspace(const char* controls, const char* globe, const char* net, float net_aspect, bool reset) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const ImGuiID dockspace_id = ImGui::GetID("MainDockSpace");

    if (reset || ImGui::DockBuilderGetNode(dockspace_id) == nullptr) {
        const ImVec2 size = viewport->WorkSize;
        const float title = ImGui::GetFrameHeight();
        const ImVec2 pad = ImGui::GetStyle().WindowPadding;

        // Net along the bottom, tall enough to show the whole net at full
        // width, but never more than half the window.
        float net_h = (size.x - 2 * pad.x) / net_aspect + title + 2 * pad.y;
        net_h = ImMin(net_h, size.y * 0.5f);
        const float top_h = size.y - net_h;
        // Globe square in the top-right; controls take what is left.
        float globe_w = top_h - title - 2 * pad.y + 2 * pad.x;
        globe_w = ImMin(globe_w, size.x - 320.0f);

        ImGui::DockBuilderRemoveNode(dockspace_id);
        ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodePos(dockspace_id, viewport->WorkPos);
        ImGui::DockBuilderSetNodeSize(dockspace_id, size);

        ImGuiID top_id = 0;
        const ImGuiID net_id = ImGui::DockBuilderSplitNode(dockspace_id, ImGuiDir_Down, net_h / size.y, nullptr, &top_id);
        ImGuiID controls_id = 0;
        const ImGuiID globe_id = ImGui::DockBuilderSplitNode(top_id, ImGuiDir_Right, globe_w / size.x, nullptr, &controls_id);

        ImGui::DockBuilderDockWindow(controls, controls_id);
        ImGui::DockBuilderDockWindow(globe, globe_id);
        ImGui::DockBuilderDockWindow(net, net_id);
        ImGui::DockBuilderFinish(dockspace_id);
    }
    ImGui::DockSpaceOverViewport(dockspace_id, viewport, ImGuiDockNodeFlags_None);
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
