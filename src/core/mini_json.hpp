#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace assistvoxflow::core {

class JsonValue {
public:
    enum class Kind {
        Null,
        Bool,
        Int,
        UInt,
        Double,
        String,
        Array,
        Object,
    };

    using Array  = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;

    JsonValue() : data_(std::monostate{}) {}
    JsonValue(std::nullptr_t) : data_(std::monostate{}) {}
    JsonValue(bool v) : data_(v) {}
    JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data_(v) {}
    JsonValue(uint64_t v) : data_(v) {}
    JsonValue(double v) : data_(v) {}
    JsonValue(const char * v) : data_(std::string(v ? v : "")) {}
    JsonValue(std::string v) : data_(std::move(v)) {}
    JsonValue(Array v) : data_(std::move(v)) {}
    JsonValue(Object v) : data_(std::move(v)) {}

    static JsonValue make_object() { return JsonValue(Object{}); }
    static JsonValue make_array() { return JsonValue(Array{}); }

    Kind kind() const noexcept {
        return static_cast<Kind>(data_.index());
    }

    bool is_null() const noexcept { return std::holds_alternative<std::monostate>(data_); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(data_); }
    bool is_integer() const noexcept {
        return std::holds_alternative<int64_t>(data_) || std::holds_alternative<uint64_t>(data_);
    }
    bool is_unsigned() const noexcept {
        return std::holds_alternative<uint64_t>(data_) ||
               (std::holds_alternative<int64_t>(data_) && std::get<int64_t>(data_) >= 0);
    }
    bool is_number() const noexcept {
        return is_integer() || std::holds_alternative<double>(data_);
    }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    bool empty() const noexcept {
        if (is_array()) return std::get<Array>(data_).empty();
        if (is_object()) return std::get<Object>(data_).empty();
        if (is_string()) return std::get<std::string>(data_).empty();
        return is_null();
    }

    size_t size() const noexcept {
        if (is_array()) return std::get<Array>(data_).size();
        if (is_object()) return std::get<Object>(data_).size();
        if (is_string()) return std::get<std::string>(data_).size();
        return is_null() ? 0 : 1;
    }

    bool as_bool() const {
        if (!is_bool()) throw std::runtime_error("JSON value is not a boolean");
        return std::get<bool>(data_);
    }

    const std::string & as_string() const {
        if (!is_string()) throw std::runtime_error("JSON value is not a string");
        return std::get<std::string>(data_);
    }

    int64_t as_i64() const {
        if (auto * p = std::get_if<int64_t>(&data_)) return *p;
        if (auto * p = std::get_if<uint64_t>(&data_)) {
            if (*p > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("JSON integer overflows int64_t");
            }
            return static_cast<int64_t>(*p);
        }
        throw std::runtime_error("JSON value is not an integer");
    }

    uint64_t as_u64() const {
        if (auto * p = std::get_if<uint64_t>(&data_)) return *p;
        if (auto * p = std::get_if<int64_t>(&data_)) {
            if (*p < 0) throw std::runtime_error("JSON integer is negative");
            return static_cast<uint64_t>(*p);
        }
        throw std::runtime_error("JSON value is not an unsigned integer");
    }

    double as_double() const {
        if (auto * p = std::get_if<double>(&data_)) return *p;
        if (auto * p = std::get_if<int64_t>(&data_)) return static_cast<double>(*p);
        if (auto * p = std::get_if<uint64_t>(&data_)) return static_cast<double>(*p);
        throw std::runtime_error("JSON value is not a number");
    }

    float as_float() const {
        return static_cast<float>(as_double());
    }

    const Array & as_array() const {
        if (!is_array()) throw std::runtime_error("JSON value is not an array");
        return std::get<Array>(data_);
    }

    const Object & as_object() const {
        if (!is_object()) throw std::runtime_error("JSON value is not an object");
        return std::get<Object>(data_);
    }

    const JsonValue * find(std::string_view key) const noexcept {
        if (auto * obj = std::get_if<Object>(&data_)) {
            auto it = obj->find(key);
            return it != obj->end() ? &it->second : nullptr;
        }
        return nullptr;
    }

    bool contains(std::string_view key) const noexcept {
        return find(key) != nullptr;
    }

    const JsonValue & at(std::string_view key) const {
        const JsonValue * v = find(key);
        if (!v) throw std::runtime_error("JSON object missing key: " + std::string(key));
        return *v;
    }

    JsonValue & operator[](const std::string & key) {
        if (is_null()) data_ = Object{};
        auto * obj = std::get_if<Object>(&data_);
        if (!obj) throw std::runtime_error("JSON value is not an object");
        return (*obj)[key];
    }

    const JsonValue & operator[](const std::string & key) const {
        return at(key);
    }

    const JsonValue & operator[](size_t idx) const {
        const auto & arr = as_array();
        if (idx >= arr.size()) throw std::runtime_error("JSON array index out of range");
        return arr[idx];
    }

    double value_double(std::string_view key, double def) const noexcept {
        const JsonValue * v = find(key);
        if (!v || !v->is_number()) return def;
        return v->as_double();
    }

    int value_int(std::string_view key, int def) const noexcept {
        const JsonValue * v = find(key);
        if (!v || !v->is_integer()) return def;
        try {
            const int64_t n = v->as_i64();
            if (n < std::numeric_limits<int>::min() || n > std::numeric_limits<int>::max()) return def;
            return static_cast<int>(n);
        } catch (...) {
            return def;
        }
    }

    std::string dump(int indent = -1) const {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        dump_into(oss, indent, 0);
        return oss.str();
    }

    static JsonValue parse(std::string_view text) {
        Parser p(text);
        JsonValue val = p.parse_value(0);
        p.skip_ws();
        if (!p.eof()) {
            throw std::runtime_error("Unexpected trailing characters in JSON");
        }
        return val;
    }

    static JsonValue parse(std::istream & is) {
        std::ostringstream ss;
        ss << is.rdbuf();
        return parse(ss.str());
    }

private:
    static constexpr int kMaxDepth = 64;

    using Variant = std::variant<
        std::monostate,
        bool,
        int64_t,
        uint64_t,
        double,
        std::string,
        Array,
        Object>;
    Variant data_;

    static void escape_string(std::ostringstream & oss, const std::string & s) {
        oss << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (c < 0x20) {
                        oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                            << static_cast<unsigned>(c) << std::dec;
                    } else {
                        oss << static_cast<char>(c);
                    }
                    break;
            }
        }
        oss << '"';
    }

    void dump_into(std::ostringstream & oss, int indent, int depth) const {
        switch (kind()) {
            case Kind::Null:
                oss << "null";
                break;
            case Kind::Bool:
                oss << (std::get<bool>(data_) ? "true" : "false");
                break;
            case Kind::Int:
                oss << std::get<int64_t>(data_);
                break;
            case Kind::UInt:
                oss << std::get<uint64_t>(data_);
                break;
            case Kind::Double: {
                const double d = std::get<double>(data_);
                if (!std::isfinite(d)) {
                    oss << "null";
                } else if (d == 0.0 && std::signbit(d)) {
                    oss << "-0.0";
                } else {
                    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << d;
                }
                break;
            }
            case Kind::String:
                escape_string(oss, std::get<std::string>(data_));
                break;
            case Kind::Array: {
                const auto & arr = std::get<Array>(data_);
                if (arr.empty()) {
                    oss << "[]";
                    break;
                }
                oss << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) oss << ',';
                    if (indent >= 0) {
                        oss << '\n' << std::string(static_cast<size_t>((depth + 1) * indent), ' ');
                    }
                    arr[i].dump_into(oss, indent, depth + 1);
                }
                if (indent >= 0) {
                    oss << '\n' << std::string(static_cast<size_t>(depth * indent), ' ');
                }
                oss << ']';
                break;
            }
            case Kind::Object: {
                const auto & obj = std::get<Object>(data_);
                if (obj.empty()) {
                    oss << "{}";
                    break;
                }
                oss << '{';
                size_t i = 0;
                for (const auto & [k, v] : obj) {
                    if (i++ > 0) oss << ',';
                    if (indent >= 0) {
                        oss << '\n' << std::string(static_cast<size_t>((depth + 1) * indent), ' ');
                    }
                    escape_string(oss, k);
                    oss << (indent >= 0 ? ": " : ":");
                    v.dump_into(oss, indent, depth + 1);
                }
                if (indent >= 0) {
                    oss << '\n' << std::string(static_cast<size_t>(depth * indent), ' ');
                }
                oss << '}';
                break;
            }
        }
    }

    struct Parser {
        std::string_view sv;
        size_t pos = 0;

        explicit Parser(std::string_view s) : sv(s) {}

        bool eof() const noexcept { return pos >= sv.size(); }

        void skip_ws() noexcept {
            while (pos < sv.size()) {
                const char c = sv[pos];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
                else break;
            }
        }

        char peek() const {
            if (eof()) throw std::runtime_error("Unexpected end of JSON");
            return sv[pos];
        }

        char get() {
            const char c = peek();
            ++pos;
            return c;
        }

        void expect(std::string_view lit) {
            if (sv.substr(pos, lit.size()) != lit) {
                throw std::runtime_error("Unexpected JSON literal");
            }
            pos += lit.size();
        }

        uint32_t parse_hex4() {
            if (pos + 4 > sv.size()) throw std::runtime_error("Incomplete \\uXXXX escape in JSON");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                const char c = sv[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
                else throw std::runtime_error("Invalid hex digit in \\uXXXX escape");
            }
            return v;
        }

        static void append_utf8(std::string & out, uint32_t cp) {
            if (cp <= 0x7F) {
                out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FF) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0x10FFFF) {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                throw std::runtime_error("Invalid Unicode code point in JSON");
            }
        }

        std::string parse_string() {
            if (get() != '"') throw std::runtime_error("Expected '\"' in JSON string");
            std::string out;
            while (!eof()) {
                const char c = get();
                if (c == '"') return out;
                if (static_cast<unsigned char>(c) < 0x20) {
                    throw std::runtime_error("Unescaped control character in JSON string");
                }
                if (c == '\\') {
                    const char esc = get();
                    switch (esc) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = parse_hex4();
                            if (cp >= 0xD800 && cp <= 0xDBFF) {
                                if (pos + 2 <= sv.size() && sv[pos] == '\\' && sv[pos + 1] == 'u') {
                                    pos += 2;
                                    const uint32_t lo = parse_hex4();
                                    if (lo < 0xDC00 || lo > 0xDFFF) {
                                        throw std::runtime_error("Invalid low surrogate in JSON");
                                    }
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                } else {
                                    throw std::runtime_error("Unpaired high surrogate in JSON");
                                }
                            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                                throw std::runtime_error("Unexpected low surrogate in JSON");
                            }
                            append_utf8(out, cp);
                            break;
                        }
                        default:
                            throw std::runtime_error("Invalid escape sequence in JSON string");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated JSON string");
        }

        JsonValue parse_number() {
            const size_t start = pos;
            bool neg = false;
            if (sv[pos] == '-') {
                neg = true;
                ++pos;
            }
            if (eof()) throw std::runtime_error("Invalid JSON number");
            if (sv[pos] == '0') {
                ++pos;
                if (!eof() && sv[pos] >= '0' && sv[pos] <= '9') {
                    throw std::runtime_error("Leading zeros not allowed in JSON number");
                }
            } else if (sv[pos] >= '1' && sv[pos] <= '9') {
                while (!eof() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            } else {
                throw std::runtime_error("Invalid JSON number");
            }

            bool is_float = false;
            if (!eof() && sv[pos] == '.') {
                is_float = true;
                ++pos;
                if (eof() || sv[pos] < '0' || sv[pos] > '9') {
                    throw std::runtime_error("Invalid fraction in JSON number");
                }
                while (!eof() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            }
            if (!eof() && (sv[pos] == 'e' || sv[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (!eof() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
                if (eof() || sv[pos] < '0' || sv[pos] > '9') {
                    throw std::runtime_error("Invalid exponent in JSON number");
                }
                while (!eof() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            }

            const std::string_view tok = sv.substr(start, pos - start);
            if (!is_float) {
                if (!neg) {
                    uint64_t u = 0;
                    auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), u);
                    if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                        if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                            return JsonValue(static_cast<int64_t>(u));
                        }
                        return JsonValue(u);
                    }
                } else {
                    int64_t i = 0;
                    auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), i);
                    if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                        return JsonValue(i);
                    }
                }
            }

            double d = 0.0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
            auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), d);
            if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(d)) {
                throw std::runtime_error("Invalid or out-of-range JSON float");
            }
#else
            std::istringstream iss{std::string(tok)};
            iss.imbue(std::locale::classic());
            if (!(iss >> d) || !iss.eof() || !std::isfinite(d)) {
                throw std::runtime_error("Invalid or out-of-range JSON float");
            }
#endif
            return JsonValue(d);
        }

        JsonValue parse_value(int depth) {
            if (depth > kMaxDepth) throw std::runtime_error("JSON nesting depth exceeded");
            skip_ws();
            const char c = peek();
            if (c == 'n') {
                expect("null");
                return JsonValue(nullptr);
            }
            if (c == 't') {
                expect("true");
                return JsonValue(true);
            }
            if (c == 'f') {
                expect("false");
                return JsonValue(false);
            }
            if (c == '"') {
                return JsonValue(parse_string());
            }
            if (c == '[') {
                ++pos;
                Array arr;
                skip_ws();
                if (peek() == ']') {
                    ++pos;
                    return JsonValue(std::move(arr));
                }
                for (;;) {
                    arr.push_back(parse_value(depth + 1));
                    skip_ws();
                    const char sep = get();
                    if (sep == ']') break;
                    if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
                }
                return JsonValue(std::move(arr));
            }
            if (c == '{') {
                ++pos;
                Object obj;
                skip_ws();
                if (peek() == '}') {
                    ++pos;
                    return JsonValue(std::move(obj));
                }
                for (;;) {
                    skip_ws();
                    std::string key = parse_string();
                    skip_ws();
                    if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
                    obj[std::move(key)] = parse_value(depth + 1);
                    skip_ws();
                    const char sep = get();
                    if (sep == '}') break;
                    if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
                }
                return JsonValue(std::move(obj));
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                return parse_number();
            }
            throw std::runtime_error("Unexpected character in JSON");
        }
    };
};

} // namespace assistvoxflow::core
