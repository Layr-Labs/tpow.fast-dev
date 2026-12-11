/*
 * Protected worker main: speaks the TPoW worker protocol on stdin/stdout and
 * calls the contestant's solver through worker/tpow_solver.h.
 *
 * PROTECTED FILE: submissions may not modify anything under worker/.
 * This file is a convenience, not a trust boundary: it is compiled into the
 * untrusted solver binary. Trust comes from the external harness (tpow-bench).
 *
 *   stdin : "PARAMS d=.. L=.. e=.. h=.. m=..\n", later "RUN <seed hex> <first> <n>\n"
 *   stdout: "READY tpow-v1\n", later exactly n*16 raw digest bytes
 *   stderr: free-form logs (bounded by the harness)
 */
#include "tpow_solver.h"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

struct EmitState {
    uint64_t expected = 0;
    uint64_t emitted = 0;
};

bool read_line(std::string& out) {
    out.clear();
    for (;;) {
        errno = 0;
        int c = std::getchar();
        if (c == EOF) {
            if (std::ferror(stdin) && errno == EINTR) {
                std::clearerr(stdin);
                continue;
            }
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return !out.empty();
        }
        if (c == '\n') {
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }
        out.push_back(static_cast<char>(c));
        if (out.size() > 4096) return false;
    }
}

int write_all(const uint8_t* p, size_t n) {
    while (n > 0) {
        ssize_t k = ::write(STDOUT_FILENO, p, n);
        if (k < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (k == 0) return -1;
        p += k;
        n -= static_cast<size_t>(k);
    }
    return 0;
}

int emit(void* ctx, const uint8_t* digests, uint64_t n_units) {
    if (n_units == 0) return 0;
    if (!ctx || !digests) return -1;
    auto* st = static_cast<EmitState*>(ctx);
    if (n_units > st->expected - st->emitted) {
        std::fprintf(stderr, "worker: solver emitted too many digests (%llu + %llu > %llu)\n",
                     (unsigned long long)st->emitted, (unsigned long long)n_units,
                     (unsigned long long)st->expected);
        return -1;
    }
    if (n_units > std::numeric_limits<size_t>::max() / TPOW_DIGEST_BYTES) {
        std::fprintf(stderr, "worker: emit byte count overflow\n");
        return -1;
    }
    if (write_all(digests, static_cast<size_t>(n_units) * TPOW_DIGEST_BYTES) != 0) return -1;
    st->emitted += n_units;
    return 0;
}

int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> tok;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
        if (j > i) tok.push_back(line.substr(i, j - i));
        i = j;
    }
    return tok;
}

bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32_strict(const std::string& s, uint32_t& out) {
    uint64_t v = 0;
    if (!parse_u64_strict(s, v) || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_params(const std::string& line, tpow_params_t& p) {
    auto tok = split_ws(line);
    if (tok.size() != 6 || tok[0] != "PARAMS") return false;
    bool have_d = false, have_L = false, have_e = false, have_h = false, have_m = false;
    for (size_t i = 1; i < tok.size(); ++i) {
        auto eq = tok[i].find('=');
        if (eq == std::string::npos || eq == 0) return false;
        std::string k = tok[i].substr(0, eq);
        uint32_t v = 0;
        if (!parse_u32_strict(tok[i].substr(eq + 1), v)) return false;
        if (k == "d" && !have_d) { p.d = v; have_d = true; }
        else if (k == "L" && !have_L) { p.hidden_layers = v; have_L = true; }
        else if (k == "e" && !have_e) { p.e = v; have_e = true; }
        else if (k == "h" && !have_h) { p.h = v; have_h = true; }
        else if (k == "m" && !have_m) { p.m = v; have_m = true; }
        else return false;
    }
    if (!(have_d && have_L && have_e && have_h && have_m)) return false;
    if (p.d == 0 || p.e == 0 || p.h == 0 || p.m == 0) return false;
    if (p.e % 32 != 0 || p.d % 64 != 0 || p.e % 64 != 0 || p.h % 16 != 0) return false;
    // Exact signed int32 accumulation (|c| < 2^31) and 24-bit layer stream IDs (SPEC.md §5).
    if (p.d >= 131072u || p.e >= 131072u || p.hidden_layers > 0x00FFFFFDu) return false;
    return true;
}

}  // namespace

int main() {
    std::string line;
    if (!read_line(line)) return 1;
    tpow_params_t p{};
    if (!parse_params(line, p)) {
        std::fprintf(stderr, "worker: bad PARAMS line\n");
        return 1;
    }
    if (tpow_init(&p) != 0) {
        std::fprintf(stderr, "worker: tpow_init failed\n");
        return 1;
    }
    static const char kReady[] = "READY tpow-v1\n";
    if (write_all(reinterpret_cast<const uint8_t*>(kReady), sizeof(kReady) - 1) != 0) {
        return 1;
    }

    while (read_line(line)) {
        if (line.empty()) continue;
        auto tok = split_ws(line);
        if (tok.size() != 4 || tok[0] != "RUN" || tok[1].size() != 64) {
            std::fprintf(stderr, "worker: bad RUN line\n");
            return 1;
        }
        uint64_t first = 0, n = 0;
        if (!parse_u64_strict(tok[2], first) || !parse_u64_strict(tok[3], n)) {
            std::fprintf(stderr, "worker: bad RUN unit range\n");
            return 1;
        }
        uint8_t seed[32];
        for (int i = 0; i < 32; ++i) {
            int hi = hexval(tok[1][2 * i]), lo = hexval(tok[1][2 * i + 1]);
            if (hi < 0 || lo < 0) return 1;
            seed[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        // Unit domain (SPEC.md §5): every PRG block index of every unit must fit
        // in the u64 counter, i.e. first + n <= 2^64 / (m*e/32). Beyond that the
        // counter wraps and units alias each other.
        const unsigned __int128 limit =
            ((unsigned __int128)1 << 64) / ((unsigned __int128)p.m * (p.e / 32));
        if ((unsigned __int128)first + n > limit || (n == 0 && (unsigned __int128)first >= limit)) {
            std::fprintf(stderr, "worker: unit range [%llu, %llu + %llu) outside the domain u < 2^64/(m*e/32)\n",
                         (unsigned long long)first, (unsigned long long)first, (unsigned long long)n);
            return 1;
        }
        EmitState st;
        st.expected = n;
        if (tpow_run(seed, first, n, emit, &st) != 0) {
            std::fprintf(stderr, "worker: tpow_run failed\n");
            return 1;
        }
        if (st.emitted != n) {
            std::fprintf(stderr, "worker: solver emitted %llu of %llu digests\n",
                         (unsigned long long)st.emitted, (unsigned long long)n);
            return 1;
        }
    }
    return 0;
}
