#include "model/gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace fenrir {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747;  // "GGUF" little-endian
constexpr uint64_t kMaxTensors = 1u << 20;
constexpr uint64_t kMaxKeys = 1u << 20;
constexpr int64_t kMaxAlignment = 1 << 20;  // keeps the data-offset rounding far from overflow

[[noreturn]] void fail(const std::string& path, const std::string& what) {
    throw std::runtime_error("GGUF " + path + ": " + what);
}

class Reader {
public:
    Reader(const std::string& path, const uint8_t* base, size_t size) : path_(path), base_(base), size_(size) {}

    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string_view read_string() {
        const uint64_t n = read<uint64_t>();
        need(n);
        std::string_view s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }

    void skip(uint64_t n) {
        need(n);
        pos_ += static_cast<size_t>(n);
    }

    const uint8_t* cursor() const { return base_ + pos_; }
    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

private:
    void need(uint64_t n) const {
        if (n > size_ - pos_) fail(path_, "truncated file (need " + std::to_string(n) + " bytes at offset " +
                                             std::to_string(pos_) + ")");
    }

    const std::string& path_;
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

size_t scalar_size(GgufValueType t) {
    switch (t) {
        case GgufValueType::UInt8:
        case GgufValueType::Int8:
        case GgufValueType::Bool:
            return 1;
        case GgufValueType::UInt16:
        case GgufValueType::Int16:
            return 2;
        case GgufValueType::UInt32:
        case GgufValueType::Int32:
        case GgufValueType::Float32:
            return 4;
        case GgufValueType::UInt64:
        case GgufValueType::Int64:
        case GgufValueType::Float64:
            return 8;
        case GgufValueType::String:
        case GgufValueType::Array:
            return 0;
    }
    return 0;
}

bool is_integer(GgufValueType t) {
    switch (t) {
        case GgufValueType::UInt8:
        case GgufValueType::Int8:
        case GgufValueType::UInt16:
        case GgufValueType::Int16:
        case GgufValueType::UInt32:
        case GgufValueType::Int32:
        case GgufValueType::UInt64:
        case GgufValueType::Int64:
        case GgufValueType::Bool:
            return true;
        default:
            return false;
    }
}

// Reads one little-endian scalar of type `t` at `p` as integer / double.
int64_t load_int(GgufValueType t, const uint8_t* p) {
    switch (t) {
        case GgufValueType::UInt8: return *p;
        case GgufValueType::Int8: return static_cast<int8_t>(*p);
        case GgufValueType::Bool: return *p != 0;
        case GgufValueType::UInt16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
        case GgufValueType::Int16: { int16_t v; std::memcpy(&v, p, 2); return v; }
        case GgufValueType::UInt32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case GgufValueType::Int32: { int32_t v; std::memcpy(&v, p, 4); return v; }
        case GgufValueType::UInt64: { uint64_t v; std::memcpy(&v, p, 8); return static_cast<int64_t>(v); }
        case GgufValueType::Int64: { int64_t v; std::memcpy(&v, p, 8); return v; }
        default: return 0;
    }
}

double load_float(GgufValueType t, const uint8_t* p) {
    if (t == GgufValueType::Float32) {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    }
    if (t == GgufValueType::Float64) {
        double v;
        std::memcpy(&v, p, 8);
        return v;
    }
    return static_cast<double>(load_int(t, p));
}

bool valid_value_type(uint32_t t) { return t <= static_cast<uint32_t>(GgufValueType::Float64); }

void skip_elements(Reader& r, const std::string& path, GgufValueType et, uint64_t n, int depth);

// Skips an array body: element type, count and payload.
void skip_array(Reader& r, const std::string& path, int depth) {
    if (depth > 8) fail(path, "arrays nested too deeply");
    const uint32_t et = r.read<uint32_t>();
    if (!valid_value_type(et)) fail(path, "invalid array element type " + std::to_string(et));
    const uint64_t n = r.read<uint64_t>();
    skip_elements(r, path, static_cast<GgufValueType>(et), n, depth);
}

void skip_elements(Reader& r, const std::string& path, GgufValueType et, uint64_t n, int depth) {
    if (et == GgufValueType::String) {
        for (uint64_t i = 0; i < n; ++i) r.read_string();
    } else if (et == GgufValueType::Array) {
        for (uint64_t i = 0; i < n; ++i) skip_array(r, path, depth + 1);
    } else {
        const size_t es = scalar_size(et);
        if (n > r.remaining() / es) fail(path, "array runs past end of file");
        r.skip(n * es);
    }
}

void read_value(Reader& r, const std::string& path, GgufValueType type, GgufValue& out) {
    out.type = type;
    if (type == GgufValueType::String) {
        out.str = r.read_string();
        return;
    }
    if (type == GgufValueType::Array) {
        const uint32_t et = r.read<uint32_t>();
        if (!valid_value_type(et)) fail(path, "invalid array element type " + std::to_string(et));
        out.elem_type = static_cast<GgufValueType>(et);
        out.count = r.read<uint64_t>();
        out.data = r.cursor();
        if (out.elem_type == GgufValueType::String) {
            // Every string carries an 8-byte length prefix.
            if (out.count > r.remaining() / 8) fail(path, "string array runs past end of file");
            out.strings.reserve(static_cast<size_t>(out.count));
            for (uint64_t i = 0; i < out.count; ++i) out.strings.push_back(r.read_string());
        } else {
            skip_elements(r, path, out.elem_type, out.count, 0);
        }
        return;
    }
    const size_t n = scalar_size(type);
    const uint8_t* p = r.cursor();
    r.skip(n);
    if (type == GgufValueType::Float32 || type == GgufValueType::Float64) {
        out.f = load_float(type, p);
        out.i = static_cast<int64_t>(out.f);
    } else {
        out.i = load_int(type, p);
        out.f = static_cast<double>(out.i);
    }
}

}  // namespace

std::unique_ptr<GgufFile> GgufFile::open(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("cannot stat " + path + ": " + std::strerror(err));
    }
    const size_t size = static_cast<size_t>(st.st_size);
    if (size < 24) {
        ::close(fd);
        fail(path, "file too small");
    }
    // Demand-paged, no MAP_POPULATE: weights enter the page cache as they are
    // read and stay reclaimable, so a model larger than RAM can stream.
    void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        const int map_err = errno;
        ::close(fd);
        throw std::runtime_error("cannot mmap " + path + ": " + std::strerror(map_err));
    }

    std::unique_ptr<GgufFile> file(new GgufFile());
    file->path_ = path;
    file->fd_ = fd;
    file->base_ = static_cast<const uint8_t*>(map);
    file->size_ = size;
    file->parse();
    return file;
}

GgufFile::~GgufFile() {
    if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
}

void GgufFile::parse() {
    Reader r(path_, base_, size_);
    if (r.read<uint32_t>() != kGgufMagic) fail(path_, "not a GGUF file (bad magic)");
    version_ = r.read<uint32_t>();
    if (version_ == 1) fail(path_, "GGUF v1 is not supported (re-convert with a current llama.cpp)");
    if (version_ != 2 && version_ != 3) {
        if ((version_ & 0xFFFFu) == 0) fail(path_, "big-endian GGUF files are not supported");
        fail(path_, "unsupported GGUF version " + std::to_string(version_));
    }
    const uint64_t n_tensors = r.read<uint64_t>();
    const uint64_t n_kv = r.read<uint64_t>();
    if (n_tensors > kMaxTensors) fail(path_, "implausible tensor count " + std::to_string(n_tensors));
    if (n_kv > kMaxKeys) fail(path_, "implausible metadata count " + std::to_string(n_kv));

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key(r.read_string());
        const uint32_t type = r.read<uint32_t>();
        if (!valid_value_type(type)) fail(path_, "key " + key + " has invalid value type " + std::to_string(type));
        GgufValue value;
        read_value(r, path_, static_cast<GgufValueType>(type), value);
        if (values_.find(key) == values_.end()) key_order_.push_back(key);
        values_[key] = std::move(value);
    }

    if (const auto align = get_int("general.alignment")) {
        if (*align <= 0 || *align > kMaxAlignment || (*align & (*align - 1)) != 0) {
            fail(path_, "general.alignment must be a power of two no larger than 1 MiB");
        }
        alignment_ = static_cast<size_t>(*align);
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = std::string(r.read_string());
        t.n_dims = r.read<uint32_t>();
        if (t.n_dims == 0 || t.n_dims > 4) fail(path_, "tensor " + t.name + " has " + std::to_string(t.n_dims) + " dims");
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = r.read<uint64_t>();
            if (ne == 0 || ne > (1ull << 40)) fail(path_, "tensor " + t.name + " has invalid dimension");
            t.ne[d] = static_cast<int64_t>(ne);
        }
        t.raw_type = r.read<uint32_t>();
        t.offset = r.read<uint64_t>();
        if (t.n_elements() <= 0 || t.n_elements() > (1ll << 40)) fail(path_, "tensor " + t.name + " is too large");
        if (tensor_index_.count(t.name) != 0) fail(path_, "duplicate tensor " + t.name);
        tensor_index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
    }

    data_offset_ = (r.pos() + alignment_ - 1) / alignment_ * alignment_;
    if (!tensors_.empty() && data_offset_ > size_) fail(path_, "data section starts past end of file");

    for (GgufTensor& t : tensors_) {
        if (t.offset % alignment_ != 0) fail(path_, "tensor " + t.name + " data is not aligned");
        if (t.offset > size_ - data_offset_) fail(path_, "tensor " + t.name + " data starts past end of file");
        t.data = base_ + data_offset_ + t.offset;
        if (!t.supported()) continue;
        t.type = static_cast<GgmlType>(t.raw_type);
        const int64_t blk = ggml_block_size(t.type);
        if (t.ne[0] % blk != 0) {
            fail(path_, "tensor " + t.name + " row length " + std::to_string(t.ne[0]) + " is not a multiple of " +
                            std::to_string(blk) + " for " + ggml_type_name(t.type));
        }
        t.nbytes = ggml_row_bytes(t.type, t.ne[0]) * static_cast<size_t>(t.n_rows());
        if (t.nbytes > size_ - data_offset_ - t.offset) fail(path_, "tensor " + t.name + " data runs past end of file");
    }
}

const GgufTensor* GgufFile::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const GgufValue* GgufFile::find_value(std::string_view key) const {
    const auto it = values_.find(key);
    return it == values_.end() ? nullptr : &it->second;
}

std::optional<int64_t> GgufFile::get_int(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || !is_integer(v->type)) return std::nullopt;
    return v->i;
}

std::optional<double> GgufFile::get_float(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr) return std::nullopt;
    if (v->type == GgufValueType::Float32 || v->type == GgufValueType::Float64 || is_integer(v->type)) return v->f;
    return std::nullopt;
}

std::optional<bool> GgufFile::get_bool(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || !is_integer(v->type)) return std::nullopt;
    return v->i != 0;
}

std::optional<std::string_view> GgufFile::get_string(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || v->type != GgufValueType::String) return std::nullopt;
    return v->str;
}

std::vector<std::string_view> GgufFile::get_string_array(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || v->type != GgufValueType::Array || v->elem_type != GgufValueType::String) return {};
    return v->strings;
}

std::vector<float> GgufFile::get_float_array(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || v->type != GgufValueType::Array) return {};
    const size_t es = scalar_size(v->elem_type);
    if (es == 0) return {};
    std::vector<float> out(static_cast<size_t>(v->count));
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(load_float(v->elem_type, v->data + i * es));
    return out;
}

std::vector<int32_t> GgufFile::get_int_array(std::string_view key) const {
    const GgufValue* v = find_value(key);
    if (v == nullptr || v->type != GgufValueType::Array || !is_integer(v->elem_type)) return {};
    const size_t es = scalar_size(v->elem_type);
    std::vector<int32_t> out(static_cast<size_t>(v->count));
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int32_t>(load_int(v->elem_type, v->data + i * es));
    return out;
}

void GgufFile::prefetch() const {
    madvise(const_cast<uint8_t*>(base_), size_, MADV_WILLNEED);
}

void GgufFile::prefetch(const void* ptr, size_t n) const {
    if (n == 0) return;
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t first = begin / page * page;
    const uintptr_t last = (begin + n + page - 1) / page * page;
    madvise(reinterpret_cast<void*>(first), last - first, MADV_WILLNEED);
}

void GgufFile::release_pages(const void* ptr, size_t n) const {
    // Whole pages inside the range only: neighbouring tensors keep theirs.
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t first = (begin + page - 1) / page * page;
    const uintptr_t last = (begin + n) / page * page;
    if (last <= first) return;
    madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
#if defined(__linux__)
    // Unmapped clean pages leave the page cache too instead of waiting for reclaim.
    const auto offset = static_cast<off_t>(first - reinterpret_cast<uintptr_t>(base_));
    posix_fadvise(fd_, offset, static_cast<off_t>(last - first), POSIX_FADV_DONTNEED);
#endif
}

}  // namespace fenrir
