// Zero-copy GGUF (v2/v3) reader backed by a read-only memory mapping.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/string_hash.hpp"
#include "model/quant.hpp"

namespace fenrir {

enum class GgufValueType : uint32_t {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
};

struct GgufValue {
    GgufValueType type = GgufValueType::UInt8;
    int64_t i = 0;           // integer and bool values
    double f = 0.0;          // floating-point values
    std::string_view str;    // String: points into the mapping
    // Array: element type, length and payload (numeric arrays are packed
    // little-endian; string arrays are pre-split into `strings`).
    GgufValueType elem_type = GgufValueType::UInt8;
    uint64_t count = 0;
    const uint8_t* data = nullptr;
    std::vector<std::string_view> strings;
};

struct GgufTensor {
    std::string name;
    uint32_t raw_type = 0;
    GgmlType type = GgmlType::F32;  // meaningful only when supported()
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};   // ne[0] is the contiguous (row) dimension
    uint64_t offset = 0;            // relative to the data section
    const uint8_t* data = nullptr;
    size_t nbytes = 0;              // 0 for unsupported types

    bool supported() const { return ggml_type_supported(raw_type); }
    // Two dimensions, possibly written with trailing unit dimensions.
    bool is_matrix() const { return n_dims >= 2 && ne[2] == 1 && ne[3] == 1; }
    int64_t n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t n_rows() const { return ne[1] * ne[2] * ne[3]; }
    size_t row_bytes() const { return ggml_row_bytes(type, ne[0]); }
    const uint8_t* row(int64_t r) const { return data + static_cast<size_t>(r) * row_bytes(); }
};

class GgufFile {
public:
    // Maps and parses `path`. Throws std::runtime_error on any malformed input.
    static std::unique_ptr<GgufFile> open(const std::string& path);
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    size_t file_size() const { return size_; }
    size_t alignment() const { return alignment_; }
    size_t data_offset() const { return data_offset_; }

    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* find_tensor(std::string_view name) const;

    bool has_key(std::string_view key) const { return find_value(key) != nullptr; }
    const GgufValue* find_value(std::string_view key) const;
    const std::vector<std::string>& keys() const { return key_order_; }

    std::optional<int64_t> get_int(std::string_view key) const;      // any integer or bool type
    std::optional<double> get_float(std::string_view key) const;     // float or integer types
    std::optional<bool> get_bool(std::string_view key) const;
    std::optional<std::string_view> get_string(std::string_view key) const;
    std::vector<std::string_view> get_string_array(std::string_view key) const;
    std::vector<float> get_float_array(std::string_view key) const;
    std::vector<int32_t> get_int_array(std::string_view key) const;

    // Hints the kernel to read the whole mapping ahead of first use.
    void prefetch() const;
    // Starts reading the pages backing [ptr, ptr + n) without waiting.
    void prefetch(const void* ptr, size_t n) const;
    // Drops the pages backing [ptr, ptr + n) from this mapping and, on Linux,
    // from the page cache (they are re-read from the file on next access).
    // Used after weights are copied to the GPU and behind streamed layers.
    void release_pages(const void* ptr, size_t n) const;

private:
    GgufFile() = default;
    void parse();

    std::string path_;
    int fd_ = -1;  // kept open for page-cache advice
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    uint32_t version_ = 0;
    size_t alignment_ = 32;
    size_t data_offset_ = 0;
    std::vector<std::string> key_order_;
    std::unordered_map<std::string, GgufValue, StringHash, std::equal_to<>> values_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t, StringHash, std::equal_to<>> tensor_index_;
};

}  // namespace fenrir
