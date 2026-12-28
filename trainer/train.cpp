// Trains Quanta's network on its own games. CPU only, no libraries.
//   train out.nnue passes learning_rate look_ahead result_weight decay data.bin [more.bin ...]
// look_ahead is how much of each target comes from later positions in the same game (0 to 1).
#include "../cpp/position.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#ifndef HIDDEN_SIZE
#define HIDDEN_SIZE 384
#endif
#ifndef THREATS
#define THREATS 1
#endif
constexpr int H = HIDDEN_SIZE, B = 8, QA = 255, QB = 64, IN = THREATS ? 3072 : 768;
constexpr float SCALE = 400.0f;

struct Raw { U64 occ; std::uint8_t pcs[16]; std::int16_t score; std::uint8_t result, pad[5]; };
static_assert(sizeof(Raw) == 32);
struct Sample { U64 occ, state; std::uint8_t pcs[16]; float target; std::int16_t score; std::uint8_t result, n; }; // 40 bytes

struct alignas(64) Params { float w[IN][H], b[H], ow[B][2 * H], ob[B]; };
constexpr std::size_t N = sizeof(Params) / sizeof(float);

// Shared knowledge: every real input's weights are a sum of broader parts, so rare cases borrow from common ones.
constexpr int V_SQ = 768, V_ST = THREATS ? 3072 : 0, V_RANK = 4 * 12 * 8, V_FILE = 4 * 12 * 8, V_PC = 4 * 12;
constexpr int NV = V_SQ + V_ST + V_RANK + V_FILE + V_PC;
struct alignas(64) Virtual { float w[NV][H], b[H], ow[B][2 * H], ob[B]; };
constexpr std::size_t NVF = sizeof(Virtual) / sizeof(float);
static int parts(int i, int* v) {
    const int st = i / 768, pc = i % 768 / 64, sq = i % 64;
    int n = 0, at = 0;
    v[n++] = i % 768; at = V_SQ;
    if (THREATS) v[n++] = at + i;
    at += V_ST; v[n++] = at + (st * 12 + pc) * 8 + sq / 8;
    at += V_RANK; v[n++] = at + (st * 12 + pc) * 8 + sq % 8;
    at += V_FILE; v[n++] = at + st * 12 + pc;
    return n;
}
static void fold(const Virtual& v, Params& p, int a, int b) {
    for (int i = a; i < b; ++i) {
        int k[8]; const int n = parts(i, k);
        for (int j = 0; j < H; ++j) { float x = 0; for (int q = 0; q < n; ++q) x += v.w[k[q]][j]; p.w[i][j] = std::min(std::max(x, -1.98f), 1.98f); }
    }
}

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Two bits a piece: attacked by the other side, defended by its own side.
static U64 states(const Raw& r) {
    U64 by[12] = {};
    int sq[32], pc[32], n = 0;
    for (U64 o = r.occ; o; ++n) { sq[n] = pop(o); pc[n] = r.pcs[n / 2] >> (n % 2 * 4) & 15; by[pc[n]] |= bit(sq[n]); }
    U64 att[2] = {};
    for (int c = 0; c < 2; ++c) {
        const U64* p = by + 6 * c;
        const U64 nl = p[PAWN] & ~0x0101010101010101ULL, nr = p[PAWN] & ~0x8080808080808080ULL;
        U64 a = c == 0 ? (nl << 7 | nr << 9) : (nl >> 9 | nr >> 7);
        for (U64 b = p[KNIGHT]; b;) a |= knight_att[pop(b)];
        for (U64 b = p[BISHOP] | p[QUEEN]; b;) a |= bishop_attacks(pop(b), r.occ);
        for (U64 b = p[ROOK] | p[QUEEN]; b;) a |= rook_attacks(pop(b), r.occ);
        att[c] = a | king_att[lsb(p[KING])];
    }
    U64 s = 0;
    for (int i = 0; i < n; ++i) {
        const int c = pc[i] / 6;
        s |= ((att[!c] >> sq[i] & 1) | (att[c] >> sq[i] & 1) << 1) << (2 * i);
    }
    return s;
}
static void board_of(const Raw& r, std::uint8_t* b, bool flip) {
    std::memset(b, 12, 64);
    int n = 0;
    for (U64 o = r.occ; o; ++n) {
        const int s = pop(o), pc = r.pcs[n / 2] >> (n % 2 * 4) & 15;
        b[flip ? s ^ 56 : s] = std::uint8_t(flip ? (pc + 6) % 12 : pc);
    }
}
// 0: a new game. 1: same side to move as before. -1: the other side.
static int relation(const Raw& a, const Raw& b) {
    if (a.pad[0] && b.pad[0]) return b.pad[1] == 0 ? 0 : a.pad[0] == b.pad[0] ? 1 : -1; // newer files say so directly
    if (a.pad[0] || b.pad[0]) return 0;
    const int na = count(a.occ), nb = count(b.occ);
    if (nb > na) return 0;
    std::uint8_t x[64], y[64], z[64];
    board_of(a, x, false); board_of(b, y, false); board_of(b, z, true);
    int same = 0, other = 0;
    for (int i = 0; i < 64; ++i) if (x[i] != 12) { same += x[i] == y[i]; other += x[i] == z[i]; }
    if (std::max(same, other) < nb - 6 || std::max(same, other) * 2 < nb) return 0;
    if (a.result != 1 || b.result != 1) { // decisive games reveal the side directly
        if ((a.result == 1) != (b.result == 1)) return 0;
        return a.result == b.result ? 1 : -1;
    }
    return other >= same ? -1 : 1;
}

static int features(const Sample& s, int* us, int* them) {
    int n = 0, ku = 0, kt = 0, sq[32], pc[32];
    for (U64 o = s.occ; o; ++n) {
        sq[n] = pop(o);
        pc[n] = s.pcs[n / 2] >> (n % 2 * 4) & 15;
        if (pc[n] == 5) ku = sq[n];
        if (pc[n] == 11) kt = sq[n];
    }
    const int mu = ku % 8 > 3 ? 7 : 0, mt = kt % 8 > 3 ? 7 : 0;
    for (int i = 0; i < n; ++i) {
        const int st = THREATS ? int(s.state >> (2 * i) & 3) * 768 : 0;
        us[i] = st + pc[i] * 64 + (sq[i] ^ mu);
        them[i] = st + (pc[i] + 6) % 12 * 64 + (sq[i] ^ 56 ^ mt);
    }
    return n;
}

static float forward(const Params& p, const Sample& s, int f[2][32], int& n, int& bk, float a[2][H]) {
    n = features(s, f[0], f[1]); bk = (n - 2) / 4;
    float out = p.ob[bk];
    for (int c = 0; c < 2; ++c) {
        float* __restrict v = a[c];
        std::memcpy(v, p.b, sizeof p.b);
        for (int i = 0; i < n; ++i) { const float* w = p.w[f[c][i]]; for (int j = 0; j < H; ++j) v[j] += w[j]; }
        const float* ow = p.ow[bk] + c * H;
        float sum = 0;
        for (int j = 0; j < H; ++j) { const float x = std::min(std::max(v[j], 0.0f), 1.0f); sum += x * x * ow[j]; }
        out += sum;
    }
    return out;
}
static float step(const Params& p, Params* g, const Sample& s) {
    int f[2][32], n, bk;
    alignas(64) float a[2][H], back[H];
    const float y = sigmoid(forward(p, s, f, n, bk, a)), e = y - s.target, d = 2 * e * y * (1 - y);
    g->ob[bk] += d;
    for (int c = 0; c < 2; ++c) {
        const float *__restrict v = a[c], *ow = p.ow[bk] + c * H;
        float* __restrict go = g->ow[bk] + c * H;
        for (int j = 0; j < H; ++j) {
            const float x = std::min(std::max(v[j], 0.0f), 1.0f);
            go[j] += d * x * x;
            back[j] = v[j] > 0.0f && v[j] < 1.0f ? 2 * d * x * ow[j] : 0.0f;
        }
        for (int i = 0; i < n; ++i) { float* __restrict gw = g->w[f[c][i]]; for (int j = 0; j < H; ++j) gw[j] += back[j]; }
        for (int j = 0; j < H; ++j) g->b[j] += back[j];
    }
    return e * e;
}

static void save(const Params& p, const std::string& path) {
    std::ofstream o(path, std::ios::binary);
    auto put = [&](const float* x, std::size_t n, float q) {
        std::vector<std::int16_t> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = std::int16_t(std::lround(x[i] * q));
        o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(2 * n));
    };
    put(&p.w[0][0], std::size_t(IN) * H, QA); put(p.b, H, QA); put(&p.ow[0][0], B * 2 * H, QB); put(p.ob, B, float(QA * QB));
}

int main(int argc, char** argv) {
    if (argc < 8) return std::puts("usage: train out.nnue passes learning_rate look_ahead result_weight decay data.bin [more.bin ...]"), 1;
    init_attacks();
    const int epochs = std::atoi(argv[2]);
    const float lr0 = float(std::atof(argv[3])), lambda = float(std::atof(argv[4])), wdl = float(std::atof(argv[5])), decay = float(std::atof(argv[6]));
    std::vector<Sample> data, val;
    std::size_t games = 0;
    for (int i = 7; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        std::vector<Raw> r(std::size_t(f.tellg()) / 32);
        f.seekg(0); f.read(reinterpret_cast<char*>(r.data()), std::streamsize(r.size() * 32));
        std::vector<Sample> s(r.size());
        float next = 0; // the following position's target, from its own side's view
        for (std::size_t k = r.size(); k-- > 0;) {
            const int rel = k + 1 < r.size() ? relation(r[k], r[k + 1]) : 0;
            games += rel == 0;
            const float z = r[k].result * 0.5f, v = sigmoid(r[k].score / SCALE);
            const float ahead = rel == 0 ? z : rel > 0 ? next : 1 - next;
            const float t = (1 - lambda) * v + lambda * ahead;
            next = t;
            s[k].occ = r[k].occ; std::memcpy(s[k].pcs, r[k].pcs, 16);
            s[k].state = THREATS ? states(r[k]) : 0;
            s[k].target = (1 - wdl) * t + wdl * z;
            s[k].score = r[k].score; s[k].result = r[k].result;
        }
        // The last file's tail is the shared exam for every experiment.
        const std::size_t nv = i == argc - 1 ? std::min<std::size_t>(200000, s.size() / 10) : 0;
        data.insert(data.end(), s.begin(), s.end() - std::ptrdiff_t(nv));
        val.assign(s.end() - std::ptrdiff_t(nv), s.end());
    }
    std::printf("%zu positions, %zu games, inputs %d, hidden %d, lambda %.2f wdl %.2f\n", data.size(), games, IN, H, lambda, wdl);
    std::mt19937_64 rng(1);
    auto p = std::make_unique<Params>();
    auto x = std::make_unique<Virtual>(), m = std::make_unique<Virtual>(), v = std::make_unique<Virtual>(), gv = std::make_unique<Virtual>();
    for (auto* q : {x.get(), m.get(), v.get()}) std::memset(static_cast<void*>(q), 0, sizeof(Virtual));
    std::uniform_real_distribution<float> U(-1, 1);
    for (int i = 0; i < V_SQ; ++i) for (float& q : x->w[i]) q = U(rng) * 0.08f;
    for (float& q : x->b) q = 0.1f + U(rng) * 0.05f;
    for (auto& r : x->ow) for (float& q : r) q = U(rng) * 0.08f;
    auto refresh = [&] { fold(*x, *p, 0, IN); std::memcpy(p->b, x->b, sizeof x->b + sizeof x->ow + sizeof x->ob); };
    refresh();
    const int T = 2;
    const std::size_t batch = 16384, steps = data.size() / batch, total = steps * std::size_t(epochs);
    std::vector<std::unique_ptr<Params>> gs;
    for (int i = 0; i < T; ++i) gs.push_back(std::make_unique<Params>());
    auto parallel = [&](auto fn) { std::thread t(fn, 1); fn(0); t.join(); };
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t it = 0;
    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(data.begin(), data.end(), rng);
        double loss = 0;
        for (std::size_t s = 0; s < steps; ++s) {
            ++it;
            double ls[2] = {};
            parallel([&](int t) {
                std::memset(static_cast<void*>(gs[t].get()), 0, sizeof(Params));
                for (std::size_t i = s * batch + batch * t / T; i < s * batch + batch * (t + 1) / T; ++i) ls[t] += step(*p, gs[t].get(), data[i]);
            });
            loss += ls[0] + ls[1];
            const float prog = float(it) / float(total);
            const float lr = lr0 * std::min(1.0f, float(it) / 200.0f) * (0.01f + 0.99f * 0.5f * (1 + std::cos(3.14159265f * prog)));
            const float c1 = 1 - std::pow(0.9f, float(it)), c2 = 1 - std::pow(0.999f, float(it));
            Params& g0 = *gs[0]; const Params& g1 = *gs[1];
            std::memset(static_cast<void*>(gv.get()), 0, sizeof(Virtual));
            for (int i = 0; i < IN; ++i) {
                int k[8]; const int n = parts(i, k);
                for (int j = 0; j < H; ++j) g0.w[i][j] += g1.w[i][j];
                for (int q = 0; q < n; ++q) for (int j = 0; j < H; ++j) gv->w[k[q]][j] += g0.w[i][j];
            }
            for (int j = 0; j < H; ++j) gv->b[j] = g0.b[j] + g1.b[j];
            for (int k = 0; k < B; ++k) {
                gv->ob[k] = g0.ob[k] + g1.ob[k];
                for (int j = 0; j < 2 * H; ++j) gv->ow[k][j] = g0.ow[k][j] + g1.ow[k][j];
            }
            parallel([&](int t) {
                float *P = &x->w[0][0], *M = &m->w[0][0], *V = &v->w[0][0]; const float* G = &gv->w[0][0];
                for (std::size_t i = NVF * t / T; i < NVF * (t + 1) / T; ++i) {
                    const float g = G[i] / float(batch), dk = i >= std::size_t(V_SQ) * H && i < std::size_t(V_SQ + V_ST) * H ? decay : 0.0f;
                    M[i] = 0.9f * M[i] + 0.1f * g;
                    V[i] = 0.999f * V[i] + 0.001f * g * g;
                    P[i] = std::min(std::max(P[i] * (1 - lr * dk) - lr * (M[i] / c1) / (std::sqrt(V[i] / c2) + 1e-8f), -1.98f), 1.98f);
                }
            });
            refresh();
        }
        if (ep % 2 == 0 || ep == epochs) {
            double e[2][3] = {};
            parallel([&](int t) {
                for (std::size_t i = val.size() * t / T; i < val.size() * (t + 1) / T; ++i) {
                    int f[2][32], n, bk; alignas(64) float a[2][H];
                    const float y = sigmoid(forward(*p, val[i], f, n, bk, a)), z = val[i].result * 0.5f, q = sigmoid(val[i].score / SCALE);
                    e[t][0] += (y - z) * (y - z); e[t][1] += (y - q) * (y - q); e[t][2] += (y - val[i].target) * (y - val[i].target);
                }
            });
            const double k = 1.0 / double(val.size());
            std::printf("epoch %2d train %.5f | held-out: result %.5f  score %.5f  target %.5f | %.0fs\n", ep, loss / double(steps * batch), (e[0][0] + e[1][0]) * k,
                        (e[0][1] + e[1][1]) * k, (e[0][2] + e[1][2]) * k, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        }
        save(*p, argv[1]);
    }
}
