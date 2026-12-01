// Thin C wrapper around Dear ImGui's GLFW + WebGPU backends.
//
// cimgui exposes the core ImGui API to Zig, but not the backends, which are
// C++ with C++ structs in their signatures. This file is the only C++ glue.
#pragma once

#include <stdbool.h>
#include <webgpu/webgpu.h>

typedef struct GLFWwindow GLFWwindow;

#ifdef __cplusplus
extern "C" {
#endif

// Creates a WGPUSurface backed by a CAMetalLayer on the window's content view.
WGPUSurface ui_backend_create_surface(WGPUInstance instance, GLFWwindow* window);

// Creates the ImGui context and initialises the GLFW + WebGPU backends.
bool ui_backend_init(GLFWwindow* window, WGPUDevice device, WGPUTextureFormat target_format);

// Starts a new ImGui frame (backends + ImGui::NewFrame).
void ui_backend_new_frame(void);

// Finalises the ImGui frame and records its draw commands into `pass`.
void ui_backend_render(WGPURenderPassEncoder pass);

void ui_backend_shutdown(void);

// This frame's mouse movement and wheel. ImGuiIO itself does not survive Zig's
// C translation (it holds a pointer to an opaque type), so it is read here.
typedef struct UiMouse {
    float dx;
    float dy;
    float wheel;
} UiMouse;
UiMouse ui_backend_mouse(void);

#ifdef __cplusplus
}
#endif
