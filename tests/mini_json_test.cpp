#include "core/mini_json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

#define CHECK_THROWS(expr) do { \
    bool threw = false; \
    try { (void)(expr); } catch (const std::runtime_error &) { threw = true; } \
    if (!threw) { \
        std::fprintf(stderr, "CHECK_THROWS FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::abort(); \
    } \
} while (0)

using assistvoxflow::core::JsonValue;

int main() {
    // 1. Parse scalars, escapes, UTF-16 surrogate pairs, numbers, arrays, objects
    const std::string raw = R"json({
        "name": "F1 \"Turkish\" \u0041\uD83D\uDE00",
        "ok": true,
        "flag": false,
        "empty": null,
        "neg": -42,
        "big": 18446744073709551610,
        "flt": 1.25e-2,
        "arr": [1, 2.5, "x\ny\tz", {"nested": [true, false]}]
    })json";

    const JsonValue v = JsonValue::parse(raw);
    CHECK(v.is_object());
    CHECK(v.at("name").is_string());
    CHECK(v.at("name").as_string() == "F1 \"Turkish\" A\xF0\x9F\x98\x80");
    CHECK(v.at("ok").is_bool());
    CHECK(v.at("empty").is_null());
    CHECK(v.at("neg").is_integer());
    CHECK(!v.at("neg").is_unsigned());
    CHECK(v.at("neg").as_i64() == -42);
    CHECK(v.at("big").is_integer());
    CHECK(v.at("big").is_unsigned());
    CHECK(v.at("big").as_u64() == 18446744073709551610ULL);
    CHECK(v.at("flt").is_number());
    CHECK(std::fabs(v.at("flt").as_double() - 0.0125) < 1e-12);
    CHECK(v.value_double("flt", -1.0) > 0.0);
    CHECK(v.value_int("neg", 0) == -42);
    CHECK(v.value_int("missing", 99) == 99);

    const auto & arr = v.at("arr");
    CHECK(arr.is_array());
    CHECK(arr.size() == 4);
    CHECK(arr[0].as_i64() == 1);
    CHECK(std::fabs(arr[1].as_double() - 2.5) < 1e-12);
    CHECK(arr[2].as_string() == "x\ny\tz");
    CHECK(arr[3].at("nested").size() == 2);

    // 2. Serialize & round-trip parse
    JsonValue obj = JsonValue::make_object();
    obj["rtf_ema"] = 0.215;
    obj["samples"] = 7;
    obj["note"] = "line1\n\"quoted\"";
    const std::string dumped = obj.dump(2);
    const JsonValue reparsed = JsonValue::parse(dumped);
    CHECK(reparsed.is_object());
    CHECK(reparsed.value_int("samples", 0) == 7);
    CHECK(std::fabs(reparsed.value_double("rtf_ema", 0.0) - 0.215) < 1e-9);
    CHECK(reparsed.at("note").as_string() == "line1\n\"quoted\"");
    const double neighbor = std::nextafter(1.0, 2.0);
    CHECK(JsonValue::parse(JsonValue(neighbor).dump()).as_double() == neighbor);
    CHECK(std::signbit(JsonValue::parse(JsonValue(-0.0).dump()).as_double()));
    CHECK(v.find(std::string_view("arr")) == &v.at("arr"));

    // 3. Reject malformed JSON inputs cleanly
    CHECK_THROWS(JsonValue::parse(""));
    CHECK_THROWS(JsonValue::parse("{\"a\":1} trailing"));
    CHECK_THROWS(JsonValue::parse("{\"a\":01}"));
    CHECK_THROWS(JsonValue::parse("{\"a\":\"unterminated}"));
    CHECK_THROWS(JsonValue::parse("{\"a\":\"bad\\qescape\"}"));
    CHECK_THROWS(JsonValue::parse("{\"a\":1,}"));
    CHECK_THROWS(JsonValue::parse("[1 2]"));
    CHECK_THROWS(JsonValue::parse("{\"a\":\"\x01\"}"));
    CHECK_THROWS(v.at("neg").as_u64());

    // 4. Reject excessive nesting depth (> 64)
    std::string deep(80, '[');
    deep += "1";
    deep.append(80, ']');
    CHECK_THROWS(JsonValue::parse(deep));

    std::printf("mini_json tests PASSED.\n");
    return 0;
}
