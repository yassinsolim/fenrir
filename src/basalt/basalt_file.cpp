#include "basalt/basalt_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "model/unicode.hpp"

namespace fenrir::basalt {
namespace {

constexpr int kMaxJsonDepth = 64;

std::string base_name(const std::string& path) {
    const size_t at = path.find_last_of('/');
    return at == std::string::npos ? path : path.substr(at + 1);
}

[[noreturn]] void throw_errno(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

// Reads exactly n bytes at `offset`; false on EOF.
bool pread_full(int fd, void* dst, size_t n, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const size_t chunk = std::min<size_t>(n - done, size_t{64} << 20);
        const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool add_overflows(uint64_t a, uint64_t b) { return a > std::numeric_limits<uint64_t>::max() - b; }

bool mul_overflows(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
    out = a * b;
    return false;
}

// [off, off + n) lies inside a region of `size` bytes.
bool within(uint64_t off, uint64_t n, uint64_t size) { return off <= size && n <= size - off; }

class MetaParser {
public:
    explicit MetaParser(std::string_view text) : begin_(text.data()), p_(text.data()), end_(text.data() + text.size()) {}

    MetaJson parse() {
        MetaJson v;
        value(v, 0);
        ws();
        if (p_ != end_) fail("trailing data");
        return v;
    }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("meta JSON: ") + what + " at byte " + std::to_string(p_ - begin_));
    }

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool eat(char c) {
        ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }

    uint32_t hex4() {
        if (end_ - p_ < 4) fail("bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                fail("bad \\u escape");
            }
        }
        return v;
    }

    // At the opening quote.
    void string(std::string& out) {
        ++p_;
        out.clear();
        for (;;) {
            const char* run = p_;
            while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
            out.append(run, static_cast<size_t>(p_ - run));
            if (p_ >= end_) fail("unterminated string");
            if (*p_++ == '"') return;
            if (p_ >= end_) fail("unterminated string");
            switch (*p_++) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        const uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            unicode::append_utf8(out, cp);
                            cp = lo;
                        }
                    }
                    unicode::append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }

    void skip_string() {
        ++p_;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return;
            if (c == '\\') {
                if (p_ >= end_) break;
                ++p_;
            }
        }
        fail("unterminated string");
    }

    // Scans a number token; returns its first digit and sets `is_float`.
    const char* scan_number(bool& neg, bool& is_float) {
        neg = false;
        is_float = false;
        if (p_ < end_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        const char* digits = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == digits) fail("bad number");
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        return digits;
    }

    void number(MetaJson& v) {
        const char* start = p_;
        bool neg = false, is_float = false;
        const char* digits = scan_number(neg, is_float);
        if (!is_float) {
            const uint64_t limit = neg ? (uint64_t{1} << 63) : std::numeric_limits<uint64_t>::max();
            uint64_t val = 0;
            bool fits = true;
            for (const char* q = digits; q < p_; ++q) {
                const auto d = static_cast<uint64_t>(*q - '0');
                if (val > (limit - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = MetaJson::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                return;
            }
        }
        const std::string tok(start, static_cast<size_t>(p_ - start));
        v.type = MetaJson::Type::Float;
        v.f = std::strtod(tok.c_str(), nullptr);
    }

    bool literal(const char* word, size_t n) {
        if (static_cast<size_t>(end_ - p_) >= n && std::memcmp(p_, word, n) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }

    void value(MetaJson& v, int depth) {
        if (depth > kMaxJsonDepth) fail("nesting too deep");
        ws();
        if (p_ >= end_) fail("unexpected end");
        const char c = *p_;
        if (c == '{') {
            ++p_;
            v.type = MetaJson::Type::Object;
            if (eat('}')) return;
            std::string key;
            for (;;) {
                ws();
                if (p_ >= end_ || *p_ != '"') fail("expected a key");
                string(key);
                if (!eat(':')) fail("expected ':'");
                MetaJson child;
                value(child, depth + 1);
                v.members.insert_or_assign(key, std::move(child));
                if (eat(',')) continue;
                if (eat('}')) return;
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            v.type = MetaJson::Type::Array;
            if (eat(']')) return;
            for (;;) {
                if (v.items.size() < MetaJson::kKeepItems) {
                    v.items.emplace_back();
                    value(v.items.back(), depth + 1);
                } else {
                    skip(depth + 1);
                }
                ++v.count;
                if (eat(',')) continue;
                if (eat(']')) return;
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.type = MetaJson::Type::String;
            string(v.s);
            return;
        }
        if (literal("true", 4)) {
            v.type = MetaJson::Type::Bool;
            v.b = true;
            return;
        }
        if (literal("false", 5)) {
            v.type = MetaJson::Type::Bool;
            return;
        }
        if (literal("null", 4)) return;
        if (c == '-' || (c >= '0' && c <= '9')) {
            number(v);
            return;
        }
        fail("unexpected character");
    }

    // Checks and steps over a value without storing it.
    void skip(int depth) {
        if (depth > kMaxJsonDepth) fail("nesting too deep");
        ws();
        if (p_ >= end_) fail("unexpected end");
        const char c = *p_;
        if (c == '"') {
            skip_string();
        } else if (c == '{') {
            ++p_;
            if (eat('}')) return;
            for (;;) {
                ws();
                if (p_ >= end_ || *p_ != '"') fail("expected a key");
                skip_string();
                if (!eat(':')) fail("expected ':'");
                skip(depth + 1);
                if (eat(',')) continue;
                if (eat('}')) return;
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            ++p_;
            if (eat(']')) return;
            for (;;) {
                skip(depth + 1);
                if (eat(',')) continue;
                if (eat(']')) return;
                fail("expected ',' or ']'");
            }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            bool neg = false, is_float = false;
            scan_number(neg, is_float);
        } else if (!literal("true", 4) && !literal("false", 5) && !literal("null", 4)) {
            fail("unexpected character");
        }
    }

    const char* begin_;
    const char* p_;
    const char* end_;
};

// The next whitespace-separated field of a text line.
std::string_view next_field(std::string_view& line) {
    size_t b = 0;
    while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) ++b;
    size_t e = b;
    while (e < line.size() && line[e] != ' ' && line[e] != '\t') ++e;
    const std::string_view f = line.substr(b, e - b);
    line.remove_prefix(e);
    return f;
}

bool parse_u64(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        const auto d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}

// Calls fn(line) for each line of `text` without its line break.
template <class Fn>
void for_each_line(std::string_view text, Fn&& fn) {
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        fn(line);
        if (nl == std::string_view::npos) break;
        text.remove_prefix(nl + 1);
    }
}

uint64_t member_u64(const MetaJson& obj, const char* key, const std::string& what) {
    const MetaJson* v = obj.get(key);
    if (v == nullptr || !v->is_uint()) throw std::runtime_error(what + " has no non-negative integer '" + key + "'");
    return v->u;
}

}  // namespace

// ---------------------------------------------------------------------------
// MetaJson

const MetaJson* MetaJson::get(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    const auto it = members.find(key);
    return it == members.end() ? nullptr : &it->second;
}

uint64_t MetaJson::as_u64() const {
    if (type == Type::Int) return neg ? 0 : u;
    if (type == Type::Float && f >= 0.0 && f < 1.8e19) return static_cast<uint64_t>(f);
    return 0;
}

int64_t MetaJson::as_i64() const {
    if (type == Type::Int) return neg ? static_cast<int64_t>(uint64_t{0} - u) : static_cast<int64_t>(u);
    if (type == Type::Float) return static_cast<int64_t>(f);
    return 0;
}

double MetaJson::as_double() const {
    if (type == Type::Float) return f;
    if (type == Type::Int) return neg ? -static_cast<double>(u) : static_cast<double>(u);
    return 0.0;
}

MetaJson parse_meta_json(std::string_view text) { return MetaParser(text).parse(); }

// ---------------------------------------------------------------------------
// The container

bool is_basalt_file(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char magic[sizeof(kBasaltMagic)] = {};
    const bool ok = pread_full(fd, magic, sizeof(magic), 0) && std::memcmp(magic, kBasaltMagic, sizeof(magic)) == 0;
    ::close(fd);
    return ok;
}

BasaltFile::BasaltFile(const std::string& path) : path_(path) {
    read_table();
    meta_ = parse_meta_json(read_section("meta"));
    if (!meta_.is_object()) throw std::runtime_error(path_ + ": meta is not a JSON object");
    parse_dense_index();
    parse_dense_i8();
    parse_hc_fp8();
    parse_head_i8();
    parse_gguf_tensors();
    parse_experts_layout();
}

void BasaltFile::read_table() {
    const std::string name = base_name(path_);
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw_errno("cannot open " + path_);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw_errno("cannot stat " + path_);
    }
    const auto actual = static_cast<uint64_t>(st.st_size);
    std::vector<uint8_t> head(kBasaltHeaderBytes);
    const bool got = actual >= kBasaltHeaderBytes && pread_full(fd, head.data(), head.size(), 0);
    ::close(fd);
    if (!got) throw std::runtime_error(name + ": not a .basalt model file (too short)");

    FileHeader h;
    std::memcpy(&h, head.data(), sizeof(h));
    if (std::memcmp(h.magic, kBasaltMagic, sizeof(kBasaltMagic)) != 0) {
        throw std::runtime_error(name + ": not a .basalt model file (bad magic)");
    }
    if (h.version != 2 && h.version != 3) {
        throw std::runtime_error(name + ": .basalt version " + std::to_string(h.version) +
                                 " is not supported (this build reads versions 2 and 3)");
    }
    if (h.part != 0) throw std::runtime_error(name + ": part " + std::to_string(h.part + 1) + " of a pack; open part 1");
    if (h.extra_parts != 0) {
        throw std::runtime_error(name + ": a pack split into " + std::to_string(h.extra_parts + 1) +
                                 " files; only one-file packs are supported");
    }
    if (sizeof(FileHeader) + static_cast<uint64_t>(h.n_sections) * sizeof(SectionEntry) > kBasaltHeaderBytes) {
        throw std::runtime_error(name + ": the section table is too long");
    }
    if (actual < h.file_bytes) {
        throw std::runtime_error(name + ": truncated (" + std::to_string(actual) + " of " + std::to_string(h.file_bytes) +
                                 " bytes)");
    }
    version_ = h.version;
    file_bytes_ = h.file_bytes;
    sections_.clear();
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        SectionEntry e;
        std::memcpy(&e, head.data() + sizeof(FileHeader) + static_cast<size_t>(i) * sizeof(SectionEntry), sizeof(e));
        Section s;
        s.name.assign(e.name, strnlen(e.name, sizeof(e.name)));
        s.offset = e.offset;
        s.bytes = e.bytes;
        if (e.part != 0) throw std::runtime_error(name + ": section '" + s.name + "' is in another part");
        if (s.offset % kBasaltSectionAlign != 0 || s.offset < kBasaltHeaderBytes || !within(s.offset, s.bytes, file_bytes_)) {
            throw std::runtime_error(name + ": section '" + s.name + "' lies outside the file or is misaligned");
        }
        if (find(s.name) != nullptr) throw std::runtime_error(name + ": section '" + s.name + "' appears twice");
        sections_.push_back(std::move(s));
    }
}

const Section* BasaltFile::find(std::string_view name) const {
    for (const Section& s : sections_) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

const Section& BasaltFile::section(std::string_view name) const {
    const Section* s = find(name);
    if (s == nullptr || s->bytes == 0) {
        throw std::runtime_error(base_name(path_) + " has no '" + std::string(name) + "' section");
    }
    return *s;
}

std::string BasaltFile::read_section(std::string_view name) const {
    const Section& s = section(name);
    std::string out(static_cast<size_t>(s.bytes), '\0');
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw_errno("cannot open " + path_);
    const bool ok = pread_full(fd, out.data(), out.size(), s.offset);
    ::close(fd);
    if (!ok) throw std::runtime_error(base_name(path_) + ": short read of section '" + s.name + "'");
    return out;
}

const MetaJson* BasaltFile::kv(std::string_view key) const {
    const MetaJson* kv = meta_.get("gguf_kv");
    return kv != nullptr ? kv->get(key) : nullptr;
}

// dense.index v3: "name f0 kind offset bytes f4 f5 ne0 ne1 ...", offsets in the dense section.
void BasaltFile::parse_dense_index() {
    dense_.clear();
    if (find("dense.index") == nullptr) return;
    const std::string text = read_section("dense.index");
    const uint64_t pool = find("dense") != nullptr ? find("dense")->bytes : 0;
    if (text.rfind("# dense index v3", 0) != 0) {
        throw std::runtime_error(base_name(path_) + ": dense.index is not a '# dense index v3' table");
    }
    for_each_line(text, [&](std::string_view line) {
        if (line.empty() || line[0] == '#') return;
        const std::string_view name = next_field(line);
        uint64_t f[8] = {};
        for (uint64_t& v : f) {
            if (!parse_u64(next_field(line), v)) {
                throw std::runtime_error(base_name(path_) + ": dense.index row '" + std::string(name) + "' is malformed");
            }
        }
        DenseTensor t;
        t.offset = f[2];
        t.bytes = f[3];
        t.ne0 = static_cast<uint32_t>(f[6]);
        t.ne1 = static_cast<uint32_t>(f[7]);
        switch (f[1]) {
            case 0: t.kind = DenseKind::I8; break;
            case 2: t.kind = DenseKind::F32; break;
            case 4: t.kind = DenseKind::BF16; break;
            case 5: t.kind = DenseKind::F16; break;
            default:
                throw std::runtime_error(base_name(path_) + ": dense.index row '" + std::string(name) + "' has unknown kind " +
                                         std::to_string(f[1]));
        }
        if (t.kind != DenseKind::I8 && !within(t.offset, t.bytes, pool)) {
            throw std::runtime_error(base_name(path_) + ": dense tensor '" + std::string(name) + "' lies outside the dense section");
        }
        dense_.insert_or_assign(std::string(name), t);
    });
}

void BasaltFile::parse_dense_i8() {
    dense_i8_.clear();
    const MetaJson* rec = meta_.get("dense_i8");
    if (rec == nullptr) return;
    const uint64_t size = section("dense_i8").bytes;
    const MetaJson* tensors = rec->get("tensors");
    if (tensors == nullptr || !tensors->is_object()) throw std::runtime_error(base_name(path_) + ": meta.dense_i8 has no tensors");
    for (const auto& [name, t] : tensors->members) {
        const std::string what = "meta.dense_i8." + name;
        I8Tensor e;
        e.codes = member_u64(t, "offset", what);
        e.scales = member_u64(t, "scales_offset", what);
        const uint64_t in = member_u64(t, "in", what), out = member_u64(t, "out", what);
        uint64_t codes = 0, scales = 0;
        if (in > UINT32_MAX || out > UINT32_MAX || mul_overflows(in, out, codes) || mul_overflows(out, 4, scales) ||
            !within(e.codes, codes, size) || !within(e.scales, scales, size)) {
            throw std::runtime_error(base_name(path_) + ": " + what + " lies outside the dense_i8 section");
        }
        e.in = static_cast<uint32_t>(in);
        e.out = static_cast<uint32_t>(out);
        dense_i8_.emplace(name, e);
    }
}

void BasaltFile::parse_hc_fp8() {
    hc_fp8_.clear();
    const MetaJson* rec = meta_.get("hc_fp8");
    if (rec == nullptr) return;
    const uint64_t size = section("hc_fp8").bytes;
    const MetaJson* tensors = rec->get("tensors");
    if (tensors == nullptr || !tensors->is_object()) throw std::runtime_error(base_name(path_) + ": meta.hc_fp8 has no tensors");
    for (const auto& [name, t] : tensors->members) {
        const std::string what = "meta.hc_fp8." + name;
        Fp8Tensor e;
        e.codes = member_u64(t, "codes", what);
        e.scales = member_u64(t, "scales", what);
        const uint64_t rows = member_u64(t, "rows", what), cols = member_u64(t, "cols", what);
        uint64_t codes = 0, scales = 0;
        if (rows > UINT32_MAX || cols > UINT32_MAX || mul_overflows(rows, cols, codes) || mul_overflows(rows, 2, scales) ||
            !within(e.codes, codes, size) || !within(e.scales, scales, size)) {
            throw std::runtime_error(base_name(path_) + ": " + what + " lies outside the hc_fp8 section");
        }
        e.rows = static_cast<uint32_t>(rows);
        e.cols = static_cast<uint32_t>(cols);
        hc_fp8_.emplace(name, e);
    }
}

void BasaltFile::parse_head_i8() {
    head_i8_ = {};
    const MetaJson* rec = meta_.get("head_i8");
    if (rec == nullptr) return;
    const uint64_t size = section("head_i8").bytes;
    const uint64_t in = member_u64(*rec, "in", "meta.head_i8"), out = member_u64(*rec, "out", "meta.head_i8");
    head_i8_.scales = member_u64(*rec, "scales_offset", "meta.head_i8");
    uint64_t codes = 0, scales = 0;
    if (in > UINT32_MAX || out > UINT32_MAX || mul_overflows(in, out, codes) || mul_overflows(out, 4, scales) ||
        codes > head_i8_.scales || !within(head_i8_.scales, scales, size)) {
        throw std::runtime_error(base_name(path_) + ": meta.head_i8 lies outside the head_i8 section");
    }
    head_i8_.in = static_cast<uint32_t>(in);
    head_i8_.out = static_cast<uint32_t>(out);
}

void BasaltFile::parse_gguf_tensors() {
    gguf_tensors_.clear();
    const MetaJson* tensors = meta_.get("tensors");
    if (tensors == nullptr) return;
    if (!tensors->is_object()) throw std::runtime_error(base_name(path_) + ": meta.tensors is not an object");
    const Section* gg = find("gguf");
    for (const auto& [name, t] : tensors->members) {
        const std::string what = "meta.tensors." + name;
        if (gg == nullptr) throw std::runtime_error(base_name(path_) + ": " + what + " but no gguf section");
        GgufTensorInfo e;
        const uint64_t type_id = member_u64(t, "type_id", what);
        const uint64_t off = member_u64(t, "offset", what);
        e.bytes = member_u64(t, "bytes", what);
        const MetaJson* shape = t.get("shape");
        if (type_id > UINT32_MAX || shape == nullptr || !shape->is_array() || shape->count < 1 || shape->count > 2 ||
            shape->items.size() != shape->count) {
            throw std::runtime_error(base_name(path_) + ": " + what + " is malformed");
        }
        for (const MetaJson& d : shape->items) {
            if (!d.is_uint()) throw std::runtime_error(base_name(path_) + ": " + what + " has a bad dimension");
        }
        e.type_id = static_cast<uint32_t>(type_id);
        e.ne0 = shape->items[0].u;
        e.ne1 = shape->count == 2 ? shape->items[1].u : 1;
        if (!within(off, e.bytes, gg->bytes)) {
            throw std::runtime_error(base_name(path_) + ": " + what + " runs past the end of the gguf section");
        }
        e.offset = gg->offset + off;
        gguf_tensors_.emplace(name, e);
    }
}

// experts.layout v8:
//   "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert N, total B)"
//   "<layer> <gu_type> <d_type> <offset> <max_blob_bytes> <up_type>"   starts a layer's blobs at <offset>
//   "e <layer> <expert> <gu_type> <d_type> <up_type> <bytes>"          the next blob of that layer
void BasaltFile::parse_experts_layout() {
    experts_.clear();
    expert_layers_ = expert_count_ = 0;
    max_expert_bytes_ = total_expert_bytes_ = 0;
    if (find("experts.layout") == nullptr) return;
    const std::string text = read_section("experts.layout");
    const uint64_t pool = section("experts").bytes;
    const std::string what = base_name(path_) + ": experts.layout";
    if (text.rfind("# experts v8", 0) != 0) throw std::runtime_error(what + " is not a '# experts v8' layout");

    struct Row {
        uint32_t layer, expert;
        ExpertBlob blob;
    };
    std::vector<Row> rows;
    std::vector<uint64_t> cursor;
    std::vector<bool> layer_open;
    for_each_line(text, [&](std::string_view line) {
        if (line.empty() || line[0] == '#') return;
        std::string_view rest = line;
        const std::string_view first = next_field(rest);
        uint64_t f[6] = {};
        if (first == "e") {
            for (uint64_t& v : f) {
                if (!parse_u64(next_field(rest), v)) throw std::runtime_error(what + " has a malformed line: " + std::string(line));
            }
            const uint64_t l = f[0], e = f[1];
            if (l >= cursor.size() || !layer_open[l] || e > 65535) {
                throw std::runtime_error(what + " lists an expert of a layer without a layer line: " + std::string(line));
            }
            Row r{static_cast<uint32_t>(l), static_cast<uint32_t>(e), {}};
            r.blob.offset = cursor[l];
            r.blob.bytes = f[5];
            r.blob.gate_type = static_cast<uint32_t>(f[2]);
            r.blob.down_type = static_cast<uint32_t>(f[3]);
            r.blob.up_type = static_cast<uint32_t>(f[4]);
            if (r.blob.bytes == 0 || add_overflows(cursor[l], r.blob.bytes) || !within(r.blob.offset, r.blob.bytes, pool)) {
                throw std::runtime_error(what + ": expert " + std::to_string(e) + " of layer " + std::to_string(l) +
                                         " lies outside the experts section");
            }
            cursor[l] += r.blob.bytes;
            rows.push_back(r);
            return;
        }
        uint64_t l = 0;
        if (!parse_u64(first, l) || l > 4096) throw std::runtime_error(what + " has a malformed line: " + std::string(line));
        for (int i = 0; i < 5; ++i) {
            if (!parse_u64(next_field(rest), f[i])) throw std::runtime_error(what + " has a malformed line: " + std::string(line));
        }
        if (l >= cursor.size()) {
            cursor.resize(l + 1, 0);
            layer_open.resize(l + 1, false);
        }
        cursor[l] = f[2];
        layer_open[l] = true;
    });
    if (rows.empty()) throw std::runtime_error(what + " lists no experts");
    uint32_t n_layers = 0, n_expert = 0;
    for (const Row& r : rows) {
        n_layers = std::max(n_layers, r.layer + 1);
        n_expert = std::max(n_expert, r.expert + 1);
    }
    experts_.assign(static_cast<size_t>(n_layers) * n_expert, ExpertBlob{});
    for (const Row& r : rows) {
        ExpertBlob& slot = experts_[static_cast<size_t>(r.layer) * n_expert + r.expert];
        if (slot.bytes != 0) {
            throw std::runtime_error(what + " lists expert " + std::to_string(r.expert) + " of layer " +
                                     std::to_string(r.layer) + " twice");
        }
        slot = r.blob;
        max_expert_bytes_ = std::max(max_expert_bytes_, r.blob.bytes);
        total_expert_bytes_ += r.blob.bytes;
    }
    for (size_t i = 0; i < experts_.size(); ++i) {
        if (experts_[i].bytes == 0) {
            throw std::runtime_error(what + " has no entry for expert " + std::to_string(i % n_expert) + " of layer " +
                                     std::to_string(i / n_expert));
        }
    }
    expert_layers_ = n_layers;
    expert_count_ = n_expert;
}

// ---------------------------------------------------------------------------
// FileReader

FileReader::FileReader(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw_errno("cannot open " + path);
#if defined(__APPLE__)
    ::fcntl(fd_, F_RDAHEAD, 0);
    direct_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (direct_fd_ >= 0) ::fcntl(direct_fd_, F_NOCACHE, 1);
#else
    ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    direct_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
#endif
}

FileReader::~FileReader() {
    if (fd_ >= 0) ::close(fd_);
    if (direct_fd_ >= 0) ::close(direct_fd_);
}

void FileReader::read(uint64_t offset, void* dst, size_t n) const {
    if (!pread_full(fd_, dst, n, offset)) {
        throw std::runtime_error("short read of " + std::to_string(n) + " bytes at offset " + std::to_string(offset) +
                                 " of " + base_name(path_));
    }
}

size_t FileReader::read_direct(uint64_t offset, size_t n, uint8_t* dst) const {
    const uint64_t start = offset / kDirectAlign * kDirectAlign;
    const auto lead = static_cast<size_t>(offset - start);
    const size_t want = lead + n;
    if (direct_fd_ >= 0 && direct_ok_.load(std::memory_order_relaxed)) {
        const size_t len = (want + kDirectAlign - 1) / kDirectAlign * kDirectAlign;
        size_t done = 0;
        bool supported = true;
        while (done < want) {
            const size_t chunk = std::min<size_t>(len - done, size_t{16} << 20);
            const ssize_t r = ::pread(direct_fd_, dst + done, chunk, static_cast<off_t>(start + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL && done == 0) {
                    supported = false;  // this file system refuses unbuffered reads
                    break;
                }
                throw_errno("read of " + base_name(path_) + " at offset " + std::to_string(start + done));
            }
            if (r == 0) break;
            done += static_cast<size_t>(r);
            if (static_cast<size_t>(r) % kDirectAlign != 0) break;  // end of file
        }
        if (supported) {
            if (done < want) {
                throw std::runtime_error("short read of " + std::to_string(n) + " bytes at offset " +
                                         std::to_string(offset) + " of " + base_name(path_));
            }
            return lead;
        }
        direct_ok_.store(false, std::memory_order_relaxed);
    }
    read(offset, dst + lead, n);
    return lead;
}

// ---------------------------------------------------------------------------
// PageBuffer

PageBuffer::PageBuffer(size_t bytes) {
    if (bytes == 0) return;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        throw std::runtime_error("cannot allocate " + std::to_string(bytes >> 20) + " MiB: " + std::strerror(errno));
    }
    data_ = static_cast<uint8_t*>(p);
    size_ = bytes;
}

PageBuffer::~PageBuffer() { release(); }

PageBuffer::PageBuffer(PageBuffer&& o) noexcept : data_(o.data_), size_(o.size_) {
    o.data_ = nullptr;
    o.size_ = 0;
}

PageBuffer& PageBuffer::operator=(PageBuffer&& o) noexcept {
    if (this != &o) {
        release();
        data_ = o.data_;
        size_ = o.size_;
        o.data_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void PageBuffer::release() {
    if (data_ != nullptr) ::munmap(data_, size_);
    data_ = nullptr;
    size_ = 0;
}

}  // namespace fenrir::basalt
