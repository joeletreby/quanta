#include "nnue.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef NET_FILE
#if defined(__APPLE__)
#define NET_SECTION ".const_data\n"
#define NET_SYM(x) "_" x
#elif defined(_WIN32)
#define NET_SECTION ".section .rdata,\"dr\"\n"
#define NET_SYM(x) x
#else
#define NET_SECTION ".section .rodata\n"
#define NET_SYM(x) x
#endif
__asm__(NET_SECTION ".balign 64\n.globl " NET_SYM("quanta_net") "\n" NET_SYM("quanta_net") ":\n.incbin \"" NET_FILE "\"\n"
        ".globl " NET_SYM("quanta_net_end") "\n" NET_SYM("quanta_net_end") ":\n.byte 0\n.balign 8\n.text\n");
extern "C" const unsigned char quanta_net[], quanta_net_end[];
#endif

namespace nnue {
constexpr std::size_t VALUES = std::size_t(INPUTS + 1) * HIDDEN + BUCKETS * (2 * HIDDEN + 1);

static const Net* parse(const char* p, std::size_t n) {
    if (n < 2 * VALUES) return nullptr;
    auto net = std::make_unique<Net>();
    auto take = [&](void* dst, std::size_t b) { std::memcpy(dst, p, b); p += b; };
    take(net->in_w, sizeof net->in_w);
    take(&net->in_b, sizeof net->in_b);
    take(net->out_w, sizeof net->out_w);
    take(net->out_b, sizeof net->out_b);
    return net.release();
}
const Net* embedded() {
#ifdef NET_FILE
    static const Net* net = parse(reinterpret_cast<const char*>(quanta_net), std::size_t(quanta_net_end - quanta_net));
    return net;
#else
    return nullptr;
#endif
}
const Net* load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    return parse(b.data(), b.size());
}

static void find_sets(const Position& p, U64 (*sets)[12]) {
#if THREATS
    const U64 thr[2] = {p.threats(WHITE), p.threats(BLACK)};
    for (int pc = 0; pc < 12; ++pc) {
        const U64 b = p.pieces(pc / 6, pc % 6), attacked = thr[pc < 6], defended = thr[pc >= 6];
        sets[0][pc] = b & ~attacked & ~defended;
        sets[1][pc] = b & attacked & ~defended;
        sets[2][pc] = b & ~attacked & defended;
        sets[3][pc] = b & attacked & defended;
    }
#else
    for (int pc = 0; pc < 12; ++pc) sets[0][pc] = p.pieces(pc / 6, pc % 6);
#endif
}

void Stack::reset(const Position& p) {
    top_ = 0;
    for (auto& a : cache_) for (auto& c : a) { c.acc = net->in_b; std::memset(c.sets, 0, sizeof c.sets); }
    set_mirror(p);
}

// Applies the listed changes in blocks that fit in registers, so each block is loaded and stored once.
static void apply(const Row& from, Row& to, const std::int16_t* const* add, int na, const std::int16_t* const* sub, int ns) {
    typedef std::int16_t Vec __attribute__((vector_size(64)));
    #ifdef __AVX512BW__
    constexpr int REGISTERS = 12;
#else
    constexpr int REGISTERS = 4;
#endif
    constexpr int LANES = 32, BLOCK = HIDDEN % (LANES * REGISTERS) == 0 ? REGISTERS : 4;
    for (int i = 0; i < HIDDEN; i += LANES * BLOCK) {
        Vec r[BLOCK];
        for (int j = 0; j < BLOCK; ++j) r[j] = reinterpret_cast<const Vec*>(from.v + i)[j];
        for (int k = 0; k < na; ++k) for (int j = 0; j < BLOCK; ++j) r[j] += reinterpret_cast<const Vec*>(add[k] + i)[j];
        for (int k = 0; k < ns; ++k) for (int j = 0; j < BLOCK; ++j) r[j] -= reinterpret_cast<const Vec*>(sub[k] + i)[j];
        for (int j = 0; j < BLOCK; ++j) reinterpret_cast<Vec*>(to.v + i)[j] = r[j];
    }
}

struct Changes { std::uint16_t on[128], off[128]; int n_on = 0, n_off = 0; }; // state * 768 + piece * 64 + square

static void compare(const U64 (*old)[12], const U64 (*now)[12], Changes& c) {
    const U64 *a = old[0], *b = now[0];
    for (int i = 0; i < 12 * STATES; i += 4) {
        if (!((a[i] ^ b[i]) | (a[i + 1] ^ b[i + 1]) | (a[i + 2] ^ b[i + 2]) | (a[i + 3] ^ b[i + 3]))) continue;
        for (int j = i; j < i + 4; ++j) {
            for (U64 x = b[j] & ~a[j]; x;) c.on[c.n_on++] = std::uint16_t(j * 64 + ::pop(x));
            for (U64 x = a[j] & ~b[j]; x;) c.off[c.n_off++] = std::uint16_t(j * 64 + ::pop(x));
        }
    }
}

void Stack::update(int side, bool mirror, const Row& from, const Changes& c, Row& to) const {
    const std::int16_t *add[128], *sub[128];
    const int flip = (side ? 56 : 0) ^ (mirror ? 7 : 0);
    static const auto swap = [] { // the same input with colours exchanged
        struct { std::uint16_t v[INPUTS]; } t;
        for (int i = 0; i < INPUTS; ++i) t.v[i] = std::uint16_t(i / 768 * 768 + (i % 768 + 384) % 768);
        return t;
    }();
    auto row = [&](int i) {
        const std::int16_t* w = net->in_w[(side ? swap.v[i] : i) ^ flip].v;
        __builtin_prefetch(w); __builtin_prefetch(w + 32); __builtin_prefetch(w + 64); __builtin_prefetch(w + 96);
        return w;
    };
    for (int k = 0; k < c.n_on; ++k) add[k] = row(c.on[k]);
    for (int k = 0; k < c.n_off; ++k) sub[k] = row(c.off[k]);
    apply(from, to, add, c.n_on, sub, c.n_off);
}

static std::int32_t dot(const std::int16_t* x, const std::int16_t* w) {
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), top = _mm512_set1_epi16(QA);
    __m512i sum = zero;
    for (int i = 0; i < HIDDEN; i += 32) {
        const __m512i v = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(x + i), zero), top);
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(v, _mm512_mullo_epi16(v, _mm512_load_si512(w + i))));
    }
    return _mm512_reduce_add_epi32(sum);
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), top = _mm256_set1_epi16(QA);
    __m256i sum = zero;
    for (int i = 0; i < HIDDEN; i += 16) {
        const __m256i v = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(x + i)), zero), top);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, _mm256_mullo_epi16(v, _mm256_loadu_si256((const __m256i*)(w + i)))));
    }
    const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    const __m128i b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xB1)));
#else
    std::int32_t sum = 0;
    for (int i = 0; i < HIDDEN; ++i) {
        const std::int32_t v = std::clamp<std::int32_t>(x[i], 0, QA);
        sum += v * std::int16_t(v * w[i]);
    }
    return sum;
#endif
}

int Stack::evaluate(const Position& p) {
    Entry& e = e_[top_];
    if (!e.ready[0] || !e.ready[1]) {
        find_sets(p, e.sets);
        Changes shared;
        int shared_from = -1;
        for (int s : {WHITE, BLACK}) {
            if (e.ready[s]) continue;
            int i = top_ - 1;
            const int stop = std::max(0, top_ - 6);
            while (i >= stop && !(e_[i].ready[s] && e_[i].mirror[s] == e.mirror[s])) --i;
            if (i >= stop) {
                if (i != shared_from) { shared.n_on = shared.n_off = 0; compare(e_[i].sets, e.sets, shared); shared_from = i; }
                update(s, e.mirror[s], e_[i].acc[s], shared, e.acc[s]);
            } else {
                Cache& c = cache_[s][e.mirror[s]];
                Changes own;
                compare(c.sets, e.sets, own);
                update(s, e.mirror[s], c.acc, own, c.acc);
                std::memcpy(c.sets, e.sets, sizeof c.sets);
                e.acc[s] = c.acc;
            }
            e.ready[s] = true;
        }
    }
    const int b = (count(p.occ()) - 2) / 4;
    const std::int64_t raw = std::int64_t(dot(e.acc[p.stm].v, net->out_w[b][0].v)) + dot(e.acc[!p.stm].v, net->out_w[b][1].v);
    return int((raw / QA + net->out_b[b]) * SCALE / (QA * QB));
}
} // namespace nnue
