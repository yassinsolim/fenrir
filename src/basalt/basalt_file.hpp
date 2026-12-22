// Reader for .basalt model packs: the BASALTMF container (a one-file pack,
// format versions 2 and 3), its `meta` JSON and the indexes of the sections
// the Qwen4 engine reads (dense.index, dense_i8, hc_fp8, head_i8,
// experts.layout and the GGUF tensor table).
//
// Container layout (little-endian): a 64-byte FileHeader and n_sections
// 128-byte SectionEntry records fill the first 64 KiB; every section starts at
// a multiple of 2 MiB.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/string_hash.hpp"

namespace fenrir::basalt {

inline constexpr char kBasaltMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
inline constexpr uint64_t kBasaltHeaderBytes = 64ull << 10;
inline constexpr uint64_t kBasaltSectionAlign = 2ull << 20;

struct FileHeader {
    char magic[8];
    uint32_t version;  // 2 or 3
    uint32_t n_sections;
    uint64_t file_bytes;  // for the truncation check
    uint8_t part;         // 0: the first (and here only) file of the pack
    uint8_t extra_parts;  // files after the first; 0 for a one-file pack
    uint8_t reserved[6];
    uint8_t pack_id[32];
};
static_assert(sizeof(FileHeader) == 64);

struct SectionEntry {
    char name[64];  // NUL-padded
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t reserved[15];
};
static_assert(sizeof(SectionEntry) == 128);

// True when `path` is a readable file that starts with the BASALTMF magic.
bool is_basalt_file(const std::string& path);

// A value of the meta JSON. Arrays keep their first kKeepItems elements and
// count the rest without materializing them: meta carries the tokenizer as
// gguf_kv arrays of 248K tokens and 500K merges, which nothing here needs.
struct MetaJson {
    enum class Type : uint8_t { Null, Bool, Int, Float, String, Array, Object };
    static constexpr size_t kKeepItems = 64;

    Type type = Type::Null;
    bool b = false;
    bool neg = false;    // Int: negative
    uint64_t u = 0;      // Int: magnitude
    double f = 0.0;      // Float
    std::string s;       // String
    std::vector<MetaJson> items;  // Array: the first kKeepItems elements
    size_t count = 0;             // Array: every element
    std::map<std::string, MetaJson, std::less<>> members;  // Object

    const MetaJson* get(std::string_view key) const;
    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    bool is_uint() const { return type == Type::Int && !neg; }
    uint64_t as_u64() const;   // integers and non-negative floats, else 0
    int64_t as_i64() const;
    double as_double() const;
};

// Parses a complete JSON document; throws std::runtime_error naming the byte
// offset of the first error. Nesting deeper than 64 levels is rejected.
MetaJson parse_meta_json(std::string_view text);

struct Section {
    std::string name;
    uint64_t offset = 0;  // from the start of the file
    uint64_t bytes = 0;
};

// dense.index tensor kinds.
enum class DenseKind : uint32_t {
    I8 = 0,  // stored in dense_i8 (the dense entry has no bytes)
    F32 = 2,
    BF16 = 4,
    F16 = 5,
};

// One dense.index row; `offset` is relative to the dense section.
struct DenseTensor {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    DenseKind kind = DenseKind::F32;
    uint32_t ne0 = 0;  // columns (input length)
    uint32_t ne1 = 0;  // rows (0 for a vector)
};

// meta.dense_i8.tensors entry: int8 [out][in] codes and fp32 [out] scales,
// offsets relative to the dense_i8 section.
struct I8Tensor {
    uint64_t codes = 0;
    uint64_t scales = 0;
    uint32_t in = 0;
    uint32_t out = 0;
};

// meta.hc_fp8.tensors entry: E4M3 [rows][cols] codes and BF16 [rows] scales,
// offsets relative to the hc_fp8 section.
struct Fp8Tensor {
    uint64_t codes = 0;
    uint64_t scales = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

// meta.head_i8: int8 [out][in] codes at 0 and fp32 [out] scales.
struct HeadI8 {
    uint64_t scales = 0;
    uint32_t in = 0;
    uint32_t out = 0;
};

// One routed expert blob of experts.layout (v8): [gate | up | down | six fp16
// vectors], each matrix STQ-PAIR1 of its own type; `offset` is relative to
// the experts section.
struct ExpertBlob {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
};

// meta.tensors entry (a tensor of the gguf section); `offset` is absolute.
struct GgufTensorInfo {
    uint32_t type_id = 0;
    uint64_t ne0 = 0;  // elements per row
    uint64_t ne1 = 0;  // rows
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

template <class T>
using NameMap = std::unordered_map<std::string, T, StringHash, std::equal_to<>>;

class BasaltFile {
public:
    // Validates the container (magic, version, one-file pack, section bounds
    // and alignment) and parses meta and every index. Throws std::runtime_error.
    explicit BasaltFile(const std::string& path);

    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t file_bytes() const { return file_bytes_; }
    const std::vector<Section>& sections() const { return sections_; }
    const Section* find(std::string_view name) const;
    // The named section; throws when it is missing or empty.
    const Section& section(std::string_view name) const;
    // A whole (small) section's bytes.
    std::string read_section(std::string_view name) const;

    const MetaJson& meta() const { return meta_; }
    // meta.gguf_kv[key], or nullptr.
    const MetaJson* kv(std::string_view key) const;

    const NameMap<DenseTensor>& dense() const { return dense_; }
    const NameMap<I8Tensor>& dense_i8() const { return dense_i8_; }
    const NameMap<Fp8Tensor>& hc_fp8() const { return hc_fp8_; }
    const NameMap<GgufTensorInfo>& gguf_tensors() const { return gguf_tensors_; }
    const HeadI8& head_i8() const { return head_i8_; }

    // Routed experts, experts()[layer * expert_count() + expert].
    const std::vector<ExpertBlob>& experts() const { return experts_; }
    uint32_t expert_layers() const { return expert_layers_; }
    uint32_t expert_count() const { return expert_count_; }
    uint64_t max_expert_bytes() const { return max_expert_bytes_; }
    uint64_t total_expert_bytes() const { return total_expert_bytes_; }

private:
    void read_table();
    void parse_dense_index();
    void parse_dense_i8();
    void parse_hc_fp8();
    void parse_head_i8();
    void parse_gguf_tensors();
    void parse_experts_layout();

    std::string path_;
    uint32_t version_ = 0;
    uint64_t file_bytes_ = 0;
    std::vector<Section> sections_;
    MetaJson meta_;
    NameMap<DenseTensor> dense_;
    NameMap<I8Tensor> dense_i8_;
    NameMap<Fp8Tensor> hc_fp8_;
    NameMap<GgufTensorInfo> gguf_tensors_;
    HeadI8 head_i8_;
    std::vector<ExpertBlob> experts_;
    uint32_t expert_layers_ = 0;
    uint32_t expert_count_ = 0;
    uint64_t max_expert_bytes_ = 0;
    uint64_t total_expert_bytes_ = 0;
};

// Read-only access to a pack for the engine's loaders and streamers. Reads
// through `read()` use the page cache with a random-access hint (small rows of
// the embedding and PLE tables); `read_direct()` bypasses the page cache where
// the OS allows (O_DIRECT on Linux/Android, F_NOCACHE on macOS) so loading
// gigabytes of weights or streaming experts does not also fill the page
// cache. Both are thread-safe.
class FileReader {
public:
    static constexpr size_t kDirectAlign = 4096;

    explicit FileReader(const std::string& path);
    ~FileReader();
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;

    // Exactly `n` bytes at `offset`; throws std::runtime_error on error or EOF.
    void read(uint64_t offset, void* dst, size_t n) const;

    // Reads [offset, offset + n) into `dst`, which must be kDirectAlign-aligned
    // and hold direct_capacity(n) bytes, and returns the index in `dst` of the
    // byte at `offset` (offset % kDirectAlign). Throws on error or EOF.
    size_t read_direct(uint64_t offset, size_t n, uint8_t* dst) const;
    static size_t direct_capacity(size_t n) { return (n + 2 * kDirectAlign - 1) / kDirectAlign * kDirectAlign; }

private:
    std::string path_;
    int fd_ = -1;
    int direct_fd_ = -1;
    mutable std::atomic<bool> direct_ok_{true};
};

// Page-aligned anonymous memory for weights and the expert slab; pages are
// committed when first written.
class PageBuffer {
public:
    PageBuffer() = default;
    explicit PageBuffer(size_t bytes);
    ~PageBuffer();
    PageBuffer(PageBuffer&& o) noexcept;
    PageBuffer& operator=(PageBuffer&& o) noexcept;
    PageBuffer(const PageBuffer&) = delete;
    PageBuffer& operator=(const PageBuffer&) = delete;

    uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

private:
    void release();
    uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

}  // namespace fenrir::basalt
