#include "opencl/cl_loader.hpp"

#include <dlfcn.h>

#include <string>
#include <type_traits>

namespace fenrir::cl {
namespace {

constexpr const char* kLibraryCandidates[] = {
    "/vendor/lib64/libOpenCL.so",
    "libOpenCL.so",
#if defined(__APPLE__)
    "/System/Library/Frameworks/OpenCL.framework/OpenCL",
#else
    "/system/vendor/lib64/libOpenCL.so",
    "/system/lib64/libOpenCL.so",
    "libOpenCL.so.1",
#endif
};

struct Loader {
    Api api{};
    bool ok = false;
    std::string error;
    std::string library;

    Loader() {
        void* handle = nullptr;
        for (const char* path : kLibraryCandidates) {
            handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (handle != nullptr) {
                library = path;
                break;
            }
        }
        if (handle == nullptr) {
            error = "no OpenCL library found (tried /vendor/lib64/libOpenCL.so and libOpenCL.so)";
            return;
        }
        bool missing = false;
        const auto bind = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(handle, name));
            if (fn == nullptr && !missing) {
                missing = true;
                error = library + " lacks " + name;
            }
        };
        bind(api.GetPlatformIDs, "clGetPlatformIDs");
        bind(api.GetPlatformInfo, "clGetPlatformInfo");
        bind(api.GetDeviceIDs, "clGetDeviceIDs");
        bind(api.GetDeviceInfo, "clGetDeviceInfo");
        bind(api.CreateContext, "clCreateContext");
        bind(api.ReleaseContext, "clReleaseContext");
        bind(api.CreateCommandQueue, "clCreateCommandQueue");
        bind(api.ReleaseCommandQueue, "clReleaseCommandQueue");
        bind(api.CreateBuffer, "clCreateBuffer");
        bind(api.ReleaseMemObject, "clReleaseMemObject");
        bind(api.CreateProgramWithSource, "clCreateProgramWithSource");
        bind(api.BuildProgram, "clBuildProgram");
        bind(api.GetProgramBuildInfo, "clGetProgramBuildInfo");
        bind(api.ReleaseProgram, "clReleaseProgram");
        bind(api.CreateKernel, "clCreateKernel");
        bind(api.ReleaseKernel, "clReleaseKernel");
        bind(api.SetKernelArg, "clSetKernelArg");
        bind(api.GetKernelWorkGroupInfo, "clGetKernelWorkGroupInfo");
        bind(api.EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
        bind(api.EnqueueReadBuffer, "clEnqueueReadBuffer");
        bind(api.EnqueueWriteBuffer, "clEnqueueWriteBuffer");
        bind(api.Flush, "clFlush");
        bind(api.Finish, "clFinish");
        ok = !missing;
        // The library stays loaded for the life of the process.
    }
};

const Loader& loader() {
    static const Loader instance;
    return instance;
}

}  // namespace

const Api* load_api(std::string* error) {
    const Loader& l = loader();
    if (!l.ok) {
        if (error != nullptr) *error = l.error;
        return nullptr;
    }
    return &l.api;
}

std::string loaded_library() { return loader().ok ? loader().library : std::string(); }

const char* error_name(cl_int err) {
    switch (err) {
        case 0: return "CL_SUCCESS";
        case -1: return "CL_DEVICE_NOT_FOUND";
        case -2: return "CL_DEVICE_NOT_AVAILABLE";
        case -3: return "CL_COMPILER_NOT_AVAILABLE";
        case -4: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case -5: return "CL_OUT_OF_RESOURCES";
        case -6: return "CL_OUT_OF_HOST_MEMORY";
        case -11: return "CL_BUILD_PROGRAM_FAILURE";
        case -30: return "CL_INVALID_VALUE";
        case -32: return "CL_INVALID_PLATFORM";
        case -33: return "CL_INVALID_DEVICE";
        case -34: return "CL_INVALID_CONTEXT";
        case -36: return "CL_INVALID_COMMAND_QUEUE";
        case -38: return "CL_INVALID_MEM_OBJECT";
        case -44: return "CL_INVALID_PROGRAM";
        case -45: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case -46: return "CL_INVALID_KERNEL_NAME";
        case -48: return "CL_INVALID_KERNEL";
        case -49: return "CL_INVALID_ARG_INDEX";
        case -50: return "CL_INVALID_ARG_VALUE";
        case -51: return "CL_INVALID_ARG_SIZE";
        case -52: return "CL_INVALID_KERNEL_ARGS";
        case -53: return "CL_INVALID_WORK_DIMENSION";
        case -54: return "CL_INVALID_WORK_GROUP_SIZE";
        case -55: return "CL_INVALID_WORK_ITEM_SIZE";
        case -56: return "CL_INVALID_GLOBAL_OFFSET";
        case -61: return "CL_INVALID_BUFFER_SIZE";
        case -63: return "CL_INVALID_GLOBAL_WORK_SIZE";
        default: return "CL_ERROR";
    }
}

}  // namespace fenrir::cl
