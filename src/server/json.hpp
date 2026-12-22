// Small JSON document model, parser and serializer for the HTTP server.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fenrir::json {

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : type_(Type::Bool), bool_(b) {}
    Value(double n) : type_(Type::Number), number_(n) {}
    Value(int n) : type_(Type::Number), number_(n) {}
    Value(int64_t n) : type_(Type::Number), number_(static_cast<double>(n)) {}
    Value(std::string s) : type_(Type::String), string_(std::move(s)) {}
    Value(std::string_view s) : type_(Type::String), string_(s) {}
    Value(const char* s) : type_(Type::String), string_(s) {}

    static Value array() { Value v; v.type_ = Type::Array; return v; }
    static Value object() { Value v; v.type_ = Type::Object; return v; }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool fallback = false) const { return is_bool() ? bool_ : fallback; }
    double as_number(double fallback = 0.0) const { return is_number() ? number_ : fallback; }
    const std::string& as_string() const;  // empty unless a string

    // Array elements (empty unless an array).
    const std::vector<Value>& items() const { return array_; }
    void push_back(Value v) { array_.push_back(std::move(v)); }

    // Object members in insertion order (empty unless an object).
    const std::vector<std::pair<std::string, Value>>& members() const { return object_; }
    const Value* find(std::string_view key) const;
    // Inserts or replaces a member; the value must be an object.
    Value& set(std::string key, Value v);

    std::string dump() const;
    void dump_to(std::string& out) const;
    // Python json.dumps style (", " and ": " separators, UTF-8 kept), the
    // `tojson` filter of Jinja chat templates.
    std::string dump_spaced() const;
    void dump_to(std::string& out, bool spaced) const;

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Value> array_;
    std::vector<std::pair<std::string, Value>> object_;
};

// Parses a complete JSON document. Throws std::runtime_error on bad input.
Value parse(std::string_view text);

// Appends `s` as a quoted JSON string; invalid UTF-8 bytes become U+FFFD.
void write_string(std::string& out, std::string_view s);

}  // namespace fenrir::json
