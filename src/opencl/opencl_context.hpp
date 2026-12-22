// OpenCL device discovery, context/queue/program ownership and RAII handles.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "opencl/cl_loader.hpp"

namespace fenrir::cl {

struct DeviceInfo {
    std::string platform;
    std::string name;
    std::string vendor;
    std::string driver_version;
    std::string device_version;
    std::string c_version;
    std::string extensions;
    cl_uint compute_units = 0;
    cl_uint clock_mhz = 0;
    uint64_t global_mem = 0;
    uint64_t max_alloc = 0;
    uint64_t local_mem = 0;
    size_t max_work_group = 0;
    int c_major = 1;  // OpenCL C version
    int c_minor = 2;
    bool fp16 = false;       // cl_khr_fp16
    bool subgroups = false;  // cl_khr_subgroups
    bool qcom_dot = false;   // cl_qcom_dot_product8

    bool has_extension(std::string_view ext) const;
    // e.g. "QUALCOMM Adreno(TM) 740 (OpenCL C 3.0, 6 CUs, 7.41 GiB, max alloc 1.00 GiB, fp16)"
    std::string summary() const;
};

class Context;

// Device buffer; released on destruction.
class Buffer {
public:
    Buffer() = default;
    ~Buffer() { reset(); }
    Buffer(Buffer&& o) noexcept { *this = std::move(o); }
    Buffer& operator=(Buffer&& o) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    cl_mem get() const { return mem_; }
    size_t size() const { return size_; }
    explicit operator bool() const { return mem_ != nullptr; }
    void reset();

private:
    friend class Context;
    const Api* api_ = nullptr;
    std::atomic<size_t>* counter_ = nullptr;
    cl_mem mem_ = nullptr;
    size_t size_ = 0;
};

// Kernel object; released on destruction.
class Kernel {
public:
    Kernel() = default;
    ~Kernel() { reset(); }
    Kernel(Kernel&& o) noexcept { *this = std::move(o); }
    Kernel& operator=(Kernel&& o) noexcept;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    cl_kernel get() const { return kernel_; }
    // Largest work-group size this kernel can launch with on the device.
    size_t max_work_group() const { return max_work_group_; }
    void reset();

private:
    friend class Context;
    const Api* api_ = nullptr;
    cl_kernel kernel_ = nullptr;
    size_t max_work_group_ = 0;
};

class Context {
public:
    // Opens the first GPU device (or any device when there is no GPU).
    // Throws std::runtime_error when OpenCL is unavailable.
    static std::unique_ptr<Context> create();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    const Api& api() const { return *api_; }
    const DeviceInfo& info() const { return info_; }

    // Allocates `bytes` (must not exceed the device's max allocation).
    Buffer buffer(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE);
    void write(const Buffer& dst, const void* src, size_t bytes, size_t offset = 0);
    // Non-blocking write: `src` must stay unchanged until the queue is next
    // synchronized by read() or finish().
    void write_async(const Buffer& dst, const void* src, size_t bytes, size_t offset = 0);
    void read(const Buffer& src, void* dst, size_t bytes, size_t offset = 0);

    // Builds the program every kernel() comes from; throws with the build log.
    void build(const std::string& source, const std::string& options);
    Kernel kernel(const char* name) const;

    void arg(const Kernel& k, cl_uint index, const Buffer& b) const;
    void arg(const Kernel& k, cl_uint index, cl_mem m) const;  // nullptr passes a NULL pointer
    void arg(const Kernel& k, cl_uint index, int32_t v) const;
    void arg(const Kernel& k, cl_uint index, float v) const;
    template <class... Args>
    void args(const Kernel& k, const Args&... values) const {
        cl_uint i = 0;
        (arg(k, i++, values), ...);
    }

    // Enqueues `k`; `local` may be nullptr to let the driver choose.
    void launch(const Kernel& k, cl_uint dims, const size_t* global, const size_t* local);
    void flush();
    void finish();

    // Bytes currently held by live buffers from this context.
    size_t allocated_bytes() const { return allocated_.load(); }

    void check(cl_int err, const char* what) const;

private:
    Context() = default;

    const Api* api_ = nullptr;
    DeviceInfo info_;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    std::atomic<size_t> allocated_{0};
};

}  // namespace fenrir::cl
