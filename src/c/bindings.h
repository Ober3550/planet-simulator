// Every C API the Zig side uses, translated once into the `c` module.
#pragma once

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#include "cimgui.h"

#include "ui_backend.h"
