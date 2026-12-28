// Self-play: writes training positions with the search score and the game result.
#include "search.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>

#pragma pack(push, 1)
struct Sample {        // 32 bytes, always from the side to move's point of view
    U64 occ;
    std::uint8_t pcs[16]; // 4 bits a piece, in square order; 0-5 ours, 6-11 theirs
    std::int16_t score;
    std::uint8_t result;  // 0 loss, 1 draw, 2 win
    std::uint8_t side;    // 128 + the side to move, so targets can follow a game
    std::uint8_t ply;     // positions since the opening, capped; 0 starts a game
    std::uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(Sample) == 32);

static Sample pack(const Position& p, int score) {
    Sample s{};
    int i = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int pc = p.board[p.stm ? sq ^ 56 : sq];
        if (pc == NO_PIECE) continue;
        s.occ |= bit(sq);
        s.pcs[i / 2] |= std::uint8_t(((pc / 6 != p.stm) * 6 + pc % 6) << (i % 2 * 4));
        ++i;
    }
    s.score = std::int16_t(score);
    return s;
}

void datagen(int threads, double seconds, const std::string& path, U64 soft, U64 seed, const nnue::Net* net) {
    std::FILE* out = std::fopen(path.c_str(), "ab");
    if (!out) { std::puts("cannot open output"); return; }
    std::mutex mu;
    U64 total = 0, games = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto run = [&](int id) {
        std::mt19937_64 rng(seed * 1000 + U64(id));
        SearchShared s(8, 1);
        s.silent = true;
        s.net = net;
        Limits lim;
        lim.soft_nodes = soft;
        lim.nodes = soft * 20;
        while (secs() < seconds) {
            Position p;
            p.set_fen(START_FEN);
            std::vector<U64> keys{p.key};
            bool ok = true;
            const int plies = 7 + int(rng() % 4);
            for (int i = 0; i < plies && ok; ++i) {
                MoveList l, g;
                p.generate(l, false);
                for (int j = 0; j < l.n; ++j) if (p.legal(l.m[j])) g.m[g.n++] = l.m[j];
                if (!g.n) { ok = false; break; }
                Dirty d;
                p.make(g.m[rng() % U64(g.n)], d);
                keys.push_back(p.key);
            }
            if (!ok) continue;
            s.new_game();
            std::vector<Sample> game;
            std::vector<int> stms;
            int result = -1, win = 0, draw = 0; // result: 0 black, 1 draw, 2 white
            for (int ply = 0; result < 0; ++ply) {
                MoveList l;
                p.generate(l, false);
                bool any = false;
                for (int j = 0; j < l.n && !any; ++j) any = p.legal(l.m[j]);
                if (!any) { result = p.checkers ? (p.stm ? 2 : 0) : 1; break; }
                int reps = 0;
                for (std::size_t j = 0; j < keys.size(); ++j) reps += keys[j] == p.key;
                if (reps >= 3 || p.halfmove >= 100 || p.insufficient_material() || ply > 400) { result = 1; break; }
                const Move m = s.go(p, keys, lim);
                const int sc = s.workers[0]->score, white = p.stm ? -sc : sc;
                if (ply == 0 && std::abs(sc) > 300) { ok = false; break; } // opening too lopsided
                win = std::abs(sc) > 1800 ? win + 1 : 0;
                draw = std::abs(sc) < 8 && ply > 80 ? draw + 1 : 0;
                if (std::abs(sc) >= MATE_BOUND || win >= 5) { result = white > 0 ? 2 : 0; break; }
                if (draw >= 12) { result = 1; break; }
                if (!p.checkers && !is_noisy(m)) { game.push_back(pack(p, sc)); stms.push_back(p.stm); }
                Dirty d;
                p.make(m, d);
                keys.push_back(p.key);
            }
            if (!ok || game.empty()) continue;
            for (std::size_t i = 0; i < game.size(); ++i) {
                game[i].result = std::uint8_t(stms[i] ? 2 - result : result);
                game[i].side = std::uint8_t(128 + stms[i]);
                game[i].ply = std::uint8_t(std::min<std::size_t>(i, 255));
            }
            std::lock_guard g(mu);
            std::fwrite(game.data(), sizeof(Sample), game.size(), out);
            total += game.size(); ++games;
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i) pool.emplace_back(run, i);
    for (auto& t : pool) t.join();
    std::fclose(out);
    std::printf("%llu positions from %llu games in %.0fs\n", (unsigned long long)total, (unsigned long long)games, secs());
}
