// Host-side conformance test of solvers/<track>/tpow_device.cuh (runs on the CPU; no GPU needed).
//
// Emulates the baseline solver's pipeline on the host using the SAME
// __host__ __device__ functions and the SAME cuBLASLt argument mapping
// (tpow::layer_gemm_args) fed into a literal column-major BLAS emulator, then
// compares PRG blocks, weights, biases, q edge cases and unit digests against
// tests/vectors/<file>.json from the Rust reference.
//
// Works with nvcc or any C++17 compiler (tpow_device.cuh guards CUDA attributes):
//   nvcc -O3 -std=c++17 -arch=sm_90a -I solvers/h100-sxm tools/cuda-host-test/host_test.cu -o build/host_test
//   build/host_test tests/vectors/tpow-tiny.json [max_units]
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tpow_device.cuh"

static std::string slurp(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "host_test: cannot open %s\n", path);
        std::exit(2);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static size_t find_matching(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string::npos;
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (c == '\\' && i + 1 < s.size()) { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_ch) ++depth;
        else if (c == close_ch && --depth == 0) return i;
    }
    return std::string::npos;
}

static size_t find_key_value(const std::string& s, const std::string& key, size_t from, size_t end) {
    std::string needle = "\"" + key + "\"";
    size_t p = from;
    while (p < end) {
        p = s.find(needle, p);
        if (p == std::string::npos || p >= end) return std::string::npos;
        size_t q = p + needle.size();
        while (q < end && std::isspace(static_cast<unsigned char>(s[q]))) ++q;
        if (q < end && s[q] == ':') {
            ++q;
            while (q < end && std::isspace(static_cast<unsigned char>(s[q]))) ++q;
            return q;
        }
        p += needle.size();
    }
    return std::string::npos;
}

static uint64_t json_u64(const std::string& s, const std::string& key, size_t from = 0,
                         size_t end = std::string::npos) {
    if (end == std::string::npos) end = s.size();
    size_t p = find_key_value(s, key, from, end);
    if (p == std::string::npos || p >= end || !std::isdigit(static_cast<unsigned char>(s[p]))) {
        std::fprintf(stderr, "host_test: missing unsigned integer key %s\n", key.c_str());
        std::exit(2);
    }
    char* stop = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str() + p, &stop, 10);
    if (errno == ERANGE || stop == s.c_str() + p) {
        std::fprintf(stderr, "host_test: invalid unsigned integer for key %s\n", key.c_str());
        std::exit(2);
    }
    return static_cast<uint64_t>(v);
}

static std::string json_string(const std::string& s, const std::string& key, size_t from = 0,
                               size_t end = std::string::npos) {
    if (end == std::string::npos) end = s.size();
    size_t p = find_key_value(s, key, from, end);
    if (p == std::string::npos || p >= end || s[p] != '"') {
        std::fprintf(stderr, "host_test: missing string key %s\n", key.c_str());
        std::exit(2);
    }
    size_t q = s.find('"', p + 1);
    if (q == std::string::npos || q > end) {
        std::fprintf(stderr, "host_test: unterminated string for key %s\n", key.c_str());
        std::exit(2);
    }
    return s.substr(p + 1, q - (p + 1));
}

static std::vector<uint64_t> json_u64_array(const std::string& s, const std::string& key, size_t from, size_t end) {
    size_t p = find_key_value(s, key, from, end);
    if (p == std::string::npos || p >= end || s[p] != '[') {
        std::fprintf(stderr, "host_test: missing array key %s\n", key.c_str());
        std::exit(2);
    }
    size_t close = s.find(']', p + 1);
    if (close == std::string::npos || close > end) {
        std::fprintf(stderr, "host_test: unterminated array for key %s\n", key.c_str());
        std::exit(2);
    }
    std::vector<uint64_t> out;
    size_t cur = p + 1;
    while (cur < close) {
        while (cur < close && (std::isspace(static_cast<unsigned char>(s[cur])) || s[cur] == ',')) ++cur;
        if (cur >= close) break;
        if (!std::isdigit(static_cast<unsigned char>(s[cur]))) {
            std::fprintf(stderr, "host_test: expected unsigned integer in array %s\n", key.c_str());
            std::exit(2);
        }
        char* stop = nullptr;
        errno = 0;
        unsigned long long v = std::strtoull(s.c_str() + cur, &stop, 10);
        if (errno == ERANGE || stop == s.c_str() + cur) {
            std::fprintf(stderr, "host_test: invalid integer in array %s\n", key.c_str());
            std::exit(2);
        }
        out.push_back(static_cast<uint64_t>(v));
        cur = static_cast<size_t>(stop - s.c_str());
    }
    return out;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void parse_hex_bytes(const std::string& h, uint8_t* out, size_t nbytes) {
    if (h.size() != nbytes * 2) {
        std::fprintf(stderr, "host_test: expected %zu hex chars, got %zu\n", nbytes * 2, h.size());
        std::exit(2);
    }
    for (size_t i = 0; i < nbytes; ++i) {
        int hi = hexval(h[2 * i]), lo = hexval(h[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            std::fprintf(stderr, "host_test: invalid hex string\n");
            std::exit(2);
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
}

static std::string hex(const uint8_t* b, size_t n) {
    static const char* H = "0123456789abcdef";
    std::string r;
    r.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        r += H[b[i] >> 4];
        r += H[b[i] & 15];
    }
    return r;
}

static uint32_t load_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Byte-exact emulation of prg_fill_kernel.
static void prg_fill(const tpow::SeedWords& sw, uint32_t stream, uint64_t first_block, uint64_t n, uint8_t* out) {
    for (uint64_t blk = 0; blk * 32 < n; ++blk) {
        uint32_t w[8];
        tpow::prg_block(sw, stream, first_block + blk, w);
        for (int j = 0; j < 32 && blk * 32 + j < n; ++j)
            out[blk * 32 + j] = uint8_t(w[j >> 2] >> (24 - 8 * (j & 3)));
    }
}

// Literal column-major BLAS semantics: C(m x n) = op(A) op(B).
static void blas_gemm_i8(const tpow::GemmArgs& g, const int8_t* A, const int8_t* B, int32_t* C) {
    for (int j = 0; j < g.n; ++j)
        for (int i = 0; i < g.m; ++i) {
            int64_t acc = 0;
            for (int p = 0; p < g.k; ++p) {
                int a = g.transa ? A[p + (size_t)i * g.lda] : A[i + (size_t)p * g.lda];
                int b = g.transb ? B[j + (size_t)p * g.ldb] : B[p + (size_t)j * g.ldb];
                acc += a * b;
            }
            C[i + (size_t)j * g.ldc] = int32_t(acc);
        }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: host_test <vectors.json> [max_units]\n");
        return 2;
    }
    const std::string js = slurp(argv[1]);
    int max_units = INT_MAX;
    if (argc > 2) {
        char* end = nullptr;
        errno = 0;
        long v = std::strtol(argv[2], &end, 10);
        if (errno != 0 || end == argv[2] || *end != '\0' || v <= 0 || v > INT_MAX) {
            std::fprintf(stderr, "host_test: max_units must be a positive integer\n");
            return 2;
        }
        max_units = static_cast<int>(v);
    }

    const size_t params_pos = find_key_value(js, "params", 0, js.size());
    const size_t params_end = params_pos != std::string::npos ? find_matching(js, params_pos, '{', '}') : std::string::npos;
    if (params_end == std::string::npos) {
        std::fprintf(stderr, "host_test: missing or malformed params object\n");
        return 2;
    }
    const uint32_t d = uint32_t(json_u64(js, "d", params_pos, params_end));
    const uint32_t L = uint32_t(json_u64(js, "hidden_layers", params_pos, params_end));
    const uint32_t e = uint32_t(json_u64(js, "e", params_pos, params_end));
    const uint32_t h = uint32_t(json_u64(js, "h", params_pos, params_end));
    const uint32_t m = uint32_t(json_u64(js, "m", params_pos, params_end));
    if (d == 0 || e == 0 || (e % 32) != 0 || h == 0 || m == 0) {
        std::fprintf(stderr, "host_test: invalid params\n");
        return 2;
    }

    uint8_t seed[32];
    parse_hex_bytes(json_string(js, "seed"), seed, 32);
    tpow::SeedWords sw = tpow::seed_words(seed);
    int failures = 0;

    // 1. Raw PRG block of stream X.
    {
        uint8_t b[32];
        prg_fill(sw, tpow::STREAM_X, 0, 32, b);
        std::string want = json_string(js, "x_prg_block0");
        if (hex(b, 32) != want) {
            std::printf("FAIL x_prg_block0 %s != %s\n", hex(b, 32).c_str(), want.c_str());
            ++failures;
        } else {
            std::printf("ok   x_prg_block0\n");
        }
    }

    // 2. q edge cases (mirror src/spec.rs tests + signed/unsigned boundary values).
    {
        auto want_q = [](int32_t c, uint32_t b) -> int8_t {
            uint32_t v = (static_cast<uint32_t>(c) + b) * tpow::Q_MUL;
            return static_cast<int8_t>(static_cast<uint8_t>(v >> 24));
        };
        const bool ok_q =
            tpow::q(0, 0) == 0 &&
            tpow::q(1, 0) == static_cast<int8_t>(0x9Eu) &&
            tpow::q(0, 1) == tpow::q(1, 0) &&
            tpow::q(-1, 0) == want_q(-1, 0) &&
            tpow::q(INT32_MIN, 0) == want_q(INT32_MIN, 0) &&
            tpow::q(INT32_MAX, UINT32_MAX) == want_q(INT32_MAX, UINT32_MAX);
        if (!ok_q) {
            std::printf("FAIL q edge cases\n");
            ++failures;
        } else {
            std::printf("ok   q edge cases\n");
        }
    }

    // 3. Weights / biases (explicit little-endian decode + mandatory KAT cross-check).
    const int nl = int(L) + 2;
    std::vector<std::vector<int8_t>> W(nl);
    std::vector<std::vector<uint32_t>> Bv(nl);
    std::vector<int> outd(nl), ind(nl);
    const size_t layers_pos = find_key_value(js, "layers", 0, js.size());
    const size_t layers_end = layers_pos != std::string::npos ? find_matching(js, layers_pos, '[', ']') : std::string::npos;
    if (layers_end == std::string::npos) {
        std::fprintf(stderr, "host_test: missing or malformed layers array\n");
        return 2;
    }
    size_t layer_cursor = layers_pos + 1;
    for (int l = 0; l < nl; ++l) {
        outd[l] = l == 0 ? int(d) : (l <= int(L) ? int(d) : int(h));
        ind[l] = l == 0 ? int(e) : int(d);
        W[l].resize(size_t(outd[l]) * ind[l]);
        Bv[l].resize(outd[l]);
        prg_fill(sw, tpow::stream_w(l), 0, W[l].size(), reinterpret_cast<uint8_t*>(W[l].data()));
        std::vector<uint8_t> b_raw(size_t(outd[l]) * 4);
        prg_fill(sw, tpow::stream_b(l), 0, b_raw.size(), b_raw.data());
        for (int j = 0; j < outd[l]; ++j) Bv[l][j] = load_le32(b_raw.data() + size_t(j) * 4);

        size_t obj_start = js.find('{', layer_cursor);
        size_t obj_end = obj_start != std::string::npos ? js.find('}', obj_start) : std::string::npos;
        if (obj_start == std::string::npos || obj_end == std::string::npos || obj_end > layers_end) {
            std::fprintf(stderr, "host_test: missing layer %d entry in layers array\n", l);
            return 2;
        }
        std::string want_w16 = json_string(js, "w_first16", obj_start, obj_end);
        std::string got_w16 = hex(reinterpret_cast<const uint8_t*>(W[l].data()), 16);
        if (got_w16 != want_w16) {
            std::printf("FAIL layer %d w_first16 %s != %s\n", l, got_w16.c_str(), want_w16.c_str());
            ++failures;
        }
        auto want_b4 = json_u64_array(js, "b_first4", obj_start, obj_end);
        if (want_b4.empty() || want_b4.size() > Bv[l].size()) {
            std::fprintf(stderr, "host_test: invalid b_first4 length for layer %d\n", l);
            return 2;
        }
        for (size_t k = 0; k < want_b4.size(); ++k) {
            if (Bv[l][k] != want_b4[k]) {
                std::printf("FAIL layer %d b[%zu] %u != %llu\n", l, k, Bv[l][k],
                            (unsigned long long)want_b4[k]);
                ++failures;
            }
        }
        layer_cursor = obj_end + 1;
    }

    // 4. Unit digests through the emulated pipeline (order-independent object parsing).
    const size_t dig_pos = find_key_value(js, "digests", 0, js.size());
    const size_t dig_end = dig_pos != std::string::npos ? find_matching(js, dig_pos, '[', ']') : std::string::npos;
    if (dig_end == std::string::npos) {
        std::fprintf(stderr, "host_test: missing or malformed digests array\n");
        return 2;
    }
    const uint64_t blocks_per_unit = uint64_t(m) * uint64_t(e / 32);
    const unsigned __int128 unit_limit = ((unsigned __int128)1 << 64) / blocks_per_unit;
    size_t pos = dig_pos + 1;
    int checked = 0;
    while (checked < max_units) {
        size_t obj_start = js.find('{', pos);
        if (obj_start == std::string::npos || obj_start >= dig_end) break;
        size_t obj_end = js.find('}', obj_start);
        if (obj_end == std::string::npos || obj_end > dig_end) {
            std::fprintf(stderr, "host_test: malformed digest object\n");
            return 2;
        }
        pos = obj_end + 1;

        std::string want = json_string(js, "digest", obj_start, obj_end);
        uint64_t unit = json_u64(js, "unit", obj_start, obj_end);
        if (static_cast<unsigned __int128>(unit) >= unit_limit) {
            std::fprintf(stderr, "host_test: unit %llu outside valid domain (SPEC.md §5)\n",
                         (unsigned long long)unit);
            return 2;
        }
        std::vector<int8_t> x(size_t(m) * e);
        prg_fill(sw, tpow::STREAM_X, unit * blocks_per_unit, x.size(), reinterpret_cast<uint8_t*>(x.data()));
        for (int l = 0; l < nl; ++l) {
            tpow::GemmArgs g = tpow::layer_gemm_args(outd[l], ind[l], int(m));
            std::vector<int32_t> C(size_t(m) * outd[l]);
            blas_gemm_i8(g, W[l].data(), x.data(), C.data());
            std::vector<int8_t> y(C.size());
            for (size_t t = 0; t < C.size(); ++t) y[t] = tpow::q(C[t], Bv[l][t % outd[l]]);
            x.swap(y);
        }
        uint8_t dig[16];
        tpow::unit_digest(seed, unit, x.data(), uint32_t(x.size()), dig);
        bool ok = hex(dig, 16) == want;
        std::printf("%s unit %llu digest %s\n", ok ? "ok  " : "FAIL", (unsigned long long)unit, hex(dig, 16).c_str());
        failures += !ok;
        ++checked;
    }
    if (checked == 0) {
        std::printf("FAIL: no digests checked\n");
        return 1;
    }
    std::printf(failures ? "HOST TEST FAILED (%d)\n" : "HOST TEST OK (%d units)\n", failures ? failures : checked);
    return failures ? 1 : 0;
}
