// The engine tunes its own search: SPSA over many tiny fixed-node games against perturbed copies of itself.
#include "search.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <random>

namespace {
struct Item { const char* name; int Settings::*field; int low, high, step; };
const Item ITEMS[] = {
#define X(name, value, low, high, step) {#name, &Settings::name, low, high, step},
    QUANTA_SETTINGS(X)
#undef X
};
constexpr int N = int(std::size(ITEMS));

// One game from `start`. Returns 1, 0 or -1 from the point of view of `white`.
int play(SearchShared& white, SearchShared& black, const Position& start, U64 nodes) {
    SearchShared* side[2] = {&white, &black};
    for (auto* s : side) s->new_game();
    Position p = start;
    std::vector<U64> keys{p.key};
    Limits l;
    l.soft_nodes = nodes;
    l.nodes = nodes * 10;
    int win = 0, draw = 0;
    for (int ply = 0; ply < 300; ++ply) {
        MoveList ml;
        p.generate(ml, false);
        bool any = false;
        for (int i = 0; i < ml.n && !any; ++i) any = p.legal(ml.m[i]);
        if (!any) return p.checkers ? (p.stm ? 1 : -1) : 0;
        if (p.halfmove >= 100 || p.insufficient_material() || std::count(keys.begin(), keys.end(), p.key) >= 3) return 0;
        SearchShared& s = *side[p.stm];
        const Move m = s.go(p, keys, l);
        const int sc = p.stm ? -s.workers[0]->score : s.workers[0]->score;
        win = std::abs(sc) > 700 ? (win * sc > 0 ? win + (sc > 0 ? 1 : -1) : (sc > 0 ? 1 : -1)) : 0;
        if (std::abs(win) >= 5) return win > 0 ? 1 : -1;
        draw = std::abs(sc) < 10 && ply > 60 ? draw + 1 : 0;
        if (draw >= 10) return 0;
        Dirty d;
        p.make(m, d);
        keys.push_back(p.key);
    }
    return 0;
}
bool opening(std::mt19937_64& rng, SearchShared& judge, Position& p) {
    p.set_fen(START_FEN);
    for (int i = 0; i < 8; ++i) {
        MoveList l;
        p.generate(l, false);
        Move ok[MAX_MOVES];
        int n = 0;
        for (int j = 0; j < l.n; ++j) if (p.legal(l.m[j])) ok[n++] = l.m[j];
        if (!n) return false;
        Dirty d;
        p.make(ok[rng() % U64(n)], d);
    }
    Limits l;
    l.soft_nodes = 3000; l.nodes = 30000;
    judge.new_game();
    return judge.go(p, {p.key}, l) && std::abs(judge.workers[0]->score) < 90;
}
} // namespace

// tune threads seconds nodes pairs_planned file [seed]
void tune(int threads, double seconds, U64 nodes, double planned, const std::string& file, U64 seed) {
    double theta[N];
    const Settings base;
    for (int i = 0; i < N; ++i) theta[i] = base.*ITEMS[i].field;
    double k = 0;
    if (std::FILE* f = std::fopen(file.c_str(), "r")) { // carry on from an earlier run
        if (std::fscanf(f, "%lf", &k) == 1) for (double& t : theta) if (std::fscanf(f, "%*s %lf", &t) != 1) break;
        std::fclose(f);
    }
    const double big_a = planned * 0.1, ratio_end = 0.004;
    std::mutex mu;
    int w = 0, l = 0, dr = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto run = [&](int id) {
        std::mt19937_64 rng(seed * 100 + U64(id) + U64(k) * 7919);
        SearchShared a(4, 1), b(4, 1);
        a.silent = b.silent = true;
        while (secs() < seconds) {
            double c[N], sign[N];
            {
                std::lock_guard g(mu);
                const double n = ++k;
                for (int i = 0; i < N; ++i) {
                    c[i] = ITEMS[i].step * std::pow(planned / n, 0.101);
                    sign[i] = rng() & 1 ? 1 : -1;
                    auto value = [&](double s) {
                        const double x = std::clamp(theta[i] + s * c[i] * sign[i], double(ITEMS[i].low), double(ITEMS[i].high));
                        return int(std::floor(x + double(rng() % 1000) / 1000.0)); // round at random, so small moves still count
                    };
                    a.set.*ITEMS[i].field = value(1);
                    b.set.*ITEMS[i].field = value(-1);
                }
            }
            a.apply_settings();
            b.apply_settings();
            Position p;
            while (!opening(rng, a, p)) {}
            const int r1 = play(a, b, p, nodes), r2 = -play(b, a, p, nodes), r = r1 + r2;
            std::lock_guard g(mu);
            for (int x : {r1, r2}) { w += x > 0; l += x < 0; dr += x == 0; }
            const double rate = ratio_end * std::pow((big_a + planned) / (big_a + k), 0.602) * std::pow(planned / k, -0.202);
            for (int i = 0; i < N; ++i) theta[i] = std::clamp(theta[i] + rate * c[i] * r * sign[i], double(ITEMS[i].low), double(ITEMS[i].high));
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i) pool.emplace_back(run, i);
    for (auto& t : pool) t.join();
    if (std::FILE* f = std::fopen(file.c_str(), "w")) {
        std::fprintf(f, "%.0f\n", k);
        for (int i = 0; i < N; ++i) std::fprintf(f, "%s %.4f\n", ITEMS[i].name, theta[i]);
        std::fclose(f);
    }
    std::printf("%.0f pairs so far, this run %d-%d-%d in %.0fs\n", k, w, l, dr, secs());
    for (int i = 0; i < N; ++i) std::printf("%s %d->%.0f%s", ITEMS[i].name, base.*ITEMS[i].field, theta[i], i % 6 == 5 ? "\n" : "  ");
    std::puts("");
}
