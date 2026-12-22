#include "opencl/opencl_context.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fenrir::cl {
namespace {

std::string trim_info(std::string s) {
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string device_string(const Api& api, cl_device_id dev, cl_device_info what) {
    size_t n = 0;
    if (api.GetDeviceInfo(dev, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (api.GetDeviceInfo(dev, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    return trim_info(s);
}

std::string platform_string(const Api& api, cl_platform_id p, cl_platform_info what) {
    size_t n = 0;
    if (api.GetPlatformInfo(p, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (api.GetPlatformInfo(p, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    return trim_info(s);
}

template <class T>
T device_value(const Api& api, cl_device_id dev, cl_device_info what) {
    T v{};
    api.GetDeviceInfo(dev, what, sizeof(T), &v, nullptr);
    return v;
}

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

}  // namespace

bool DeviceInfo::has_extension(std::string_view ext) const {
    size_t pos = 0;
    while ((pos = extensions.find(ext, pos)) != std::string::npos) {
        const size_t end = pos + ext.size();
        const bool starts = pos == 0 || extensions[pos - 1] == ' ';
        const bool ends = end == extensions.size() || extensions[end] == ' ';
        if (starts && ends) return true;
        pos = end;
    }
    return false;
}

std::string DeviceInfo::summary() const {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s (OpenCL C %d.%d, %u CUs, %.2f GiB global, max alloc %.2f GiB, %llu KiB local%s%s%s)",
                  name.c_str(), c_major, c_minor, compute_units, static_cast<double>(global_mem) / kGiB,
                  static_cast<double>(max_alloc) / kGiB, static_cast<unsigned long long>(local_mem / 1024),
                  fp16 ? ", fp16" : "", subgroups ? ", subgroups" : "", qcom_dot ? ", qcom dot8" : "");
    return buf;
}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if (this != &o) {
        reset();
        api_ = o.api_;
        counter_ = o.counter_;
        mem_ = o.mem_;
        size_ = o.size_;
        o.mem_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void Buffer::reset() {
    if (mem_ == nullptr) return;
    api_->ReleaseMemObject(mem_);
    if (counter_ != nullptr) counter_->fetch_sub(size_);
    mem_ = nullptr;
    size_ = 0;
}

Kernel& Kernel::operator=(Kernel&& o) noexcept {
    if (this != &o) {
        reset();
        api_ = o.api_;
        kernel_ = o.kernel_;
        max_work_group_ = o.max_work_group_;
        o.kernel_ = nullptr;
    }
    return *this;
}

void Kernel::reset() {
    if (kernel_ == nullptr) return;
    api_->ReleaseKernel(kernel_);
    kernel_ = nullptr;
}

std::unique_ptr<Context> Context::create() {
    std::string err;
    const Api* api = load_api(&err);
    if (api == nullptr) throw std::runtime_error("OpenCL unavailable: " + err);

    cl_uint n_platforms = 0;
    if (api->GetPlatformIDs(0, nullptr, &n_platforms) != CL_SUCCESS || n_platforms == 0) {
        throw std::runtime_error("OpenCL unavailable: no platforms (" + loaded_library() + ")");
    }
    std::vector<cl_platform_id> platforms(n_platforms);
    api->GetPlatformIDs(n_platforms, platforms.data(), nullptr);

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    for (const cl_device_type type : {CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_ALL}) {
        for (cl_platform_id p : platforms) {
            cl_uint n = 0;
            if (api->GetDeviceIDs(p, type, 1, &device, &n) == CL_SUCCESS && n > 0) {
                platform = p;
                break;
            }
            device = nullptr;
        }
        if (device != nullptr) break;
    }
    if (device == nullptr) throw std::runtime_error("OpenCL unavailable: no devices");

    std::unique_ptr<Context> ctx(new Context());
    ctx->api_ = api;
    ctx->device_ = device;
    DeviceInfo& info = ctx->info_;
    info.platform = platform_string(*api, platform, CL_PLATFORM_NAME);
    info.name = device_string(*api, device, CL_DEVICE_NAME);
    info.vendor = device_string(*api, device, CL_DEVICE_VENDOR);
    info.driver_version = device_string(*api, device, CL_DRIVER_VERSION);
    info.device_version = device_string(*api, device, CL_DEVICE_VERSION);
    info.c_version = device_string(*api, device, CL_DEVICE_OPENCL_C_VERSION);
    info.extensions = device_string(*api, device, CL_DEVICE_EXTENSIONS);
    info.compute_units = device_value<cl_uint>(*api, device, CL_DEVICE_MAX_COMPUTE_UNITS);
    info.clock_mhz = device_value<cl_uint>(*api, device, CL_DEVICE_MAX_CLOCK_FREQUENCY);
    info.global_mem = device_value<cl_ulong>(*api, device, CL_DEVICE_GLOBAL_MEM_SIZE);
    info.max_alloc = device_value<cl_ulong>(*api, device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
    info.local_mem = device_value<cl_ulong>(*api, device, CL_DEVICE_LOCAL_MEM_SIZE);
    info.max_work_group = device_value<size_t>(*api, device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    if (std::sscanf(info.c_version.c_str(), "OpenCL C %d.%d", &info.c_major, &info.c_minor) != 2) {
        info.c_major = 1;
        info.c_minor = 2;
    }
    info.fp16 = info.has_extension("cl_khr_fp16");
    info.subgroups = info.has_extension("cl_khr_subgroups");
    info.qcom_dot = info.has_extension("cl_qcom_dot_product8");

    cl_int e = CL_SUCCESS;
    ctx->context_ = api->CreateContext(nullptr, 1, &device, nullptr, nullptr, &e);
    ctx->check(e, "clCreateContext");
    ctx->queue_ = api->CreateCommandQueue(ctx->context_, device, 0, &e);
    ctx->check(e, "clCreateCommandQueue");
    return ctx;
}

Context::~Context() {
    if (queue_ != nullptr) {
        api_->Finish(queue_);
        api_->ReleaseCommandQueue(queue_);
    }
    if (program_ != nullptr) api_->ReleaseProgram(program_);
    if (context_ != nullptr) api_->ReleaseContext(context_);
}

void Context::check(cl_int err, const char* what) const {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("OpenCL ") + what + " failed: " + error_name(err) + " (" +
                                 std::to_string(err) + ")");
    }
}

Buffer Context::buffer(size_t bytes, cl_mem_flags flags) {
    if (bytes == 0) throw std::invalid_argument("OpenCL buffer of 0 bytes");
    if (bytes > info_.max_alloc) {
        throw std::runtime_error("OpenCL buffer of " + std::to_string(bytes) + " bytes exceeds the device maximum allocation (" +
                                 std::to_string(info_.max_alloc) + ")");
    }
    cl_int e = CL_SUCCESS;
    cl_mem mem = api_->CreateBuffer(context_, flags, bytes, nullptr, &e);
    check(e, "clCreateBuffer");
    Buffer b;
    b.api_ = api_;
    b.counter_ = &allocated_;
    b.mem_ = mem;
    b.size_ = bytes;
    allocated_.fetch_add(bytes);
    return b;
}

void Context::write(const Buffer& dst, const void* src, size_t bytes, size_t offset) {
    check(api_->EnqueueWriteBuffer(queue_, dst.get(), CL_TRUE, offset, bytes, src, 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");
}

void Context::write_async(const Buffer& dst, const void* src, size_t bytes, size_t offset) {
    check(api_->EnqueueWriteBuffer(queue_, dst.get(), CL_FALSE, offset, bytes, src, 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");
}

void Context::read(const Buffer& src, void* dst, size_t bytes, size_t offset) {
    check(api_->EnqueueReadBuffer(queue_, src.get(), CL_TRUE, offset, bytes, dst, 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
}

void Context::build(const std::string& source, const std::string& options) {
    const char* src = source.c_str();
    const size_t len = source.size();
    cl_int e = CL_SUCCESS;
    program_ = api_->CreateProgramWithSource(context_, 1, &src, &len, &e);
    check(e, "clCreateProgramWithSource");
    e = api_->BuildProgram(program_, 1, &device_, options.c_str(), nullptr, nullptr);
    if (e != CL_SUCCESS) {
        size_t n = 0;
        api_->GetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, '\0');
        if (n > 0) api_->GetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
        throw std::runtime_error(std::string("OpenCL program build failed (") + error_name(e) + "):\n" + trim_info(log));
    }
}

Kernel Context::kernel(const char* name) const {
    cl_int e = CL_SUCCESS;
    Kernel k;
    k.api_ = api_;
    k.kernel_ = api_->CreateKernel(program_, name, &e);
    check(e, name);
    size_t wg = 0;
    check(api_->GetKernelWorkGroupInfo(k.kernel_, device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr), name);
    k.max_work_group_ = wg;
    return k;
}

void Context::arg(const Kernel& k, cl_uint index, const Buffer& b) const { arg(k, index, b.get()); }

void Context::arg(const Kernel& k, cl_uint index, cl_mem m) const {
    check(api_->SetKernelArg(k.get(), index, sizeof(cl_mem), &m), "clSetKernelArg");
}

void Context::arg(const Kernel& k, cl_uint index, int32_t v) const {
    check(api_->SetKernelArg(k.get(), index, sizeof(v), &v), "clSetKernelArg");
}

void Context::arg(const Kernel& k, cl_uint index, float v) const {
    check(api_->SetKernelArg(k.get(), index, sizeof(v), &v), "clSetKernelArg");
}

void Context::launch(const Kernel& k, cl_uint dims, const size_t* global, const size_t* local) {
    check(api_->EnqueueNDRangeKernel(queue_, k.get(), dims, nullptr, global, local, 0, nullptr, nullptr),
          "clEnqueueNDRangeKernel");
}

void Context::flush() { check(api_->Flush(queue_), "clFlush"); }

void Context::finish() { check(api_->Finish(queue_), "clFinish"); }

}  // namespace fenrir::cl
