// Alpha-beta search with a shared transposition table.
#pragma once
#include "nnue.h"
#include "position.h"
#include "settings.h"
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

constexpr int INF = 32001, MATE = 32000, MATE_BOUND = MATE - 2 * MAX_PLY, NO_EVAL = 32002;
enum Bound { NONE, UPPER, LOWER, EXACT };

struct Limits {
    int depth = MAX_PLY - 8;
    std::int64_t movetime = 0, time[2] = {0, 0}, inc[2] = {0, 0};
    int movestogo = 0;
    U64 nodes = 0, soft_nodes = 0;
    bool infinite = false;
};

struct TTEntry {
    std::uint16_t key;
    Move move;
    std::int16_t score, eval;
    std::uint8_t depth, gen_bound; // generation << 3 | was_pv << 2 | bound
};

class TransTable {
public:
    void resize(std::size_t mb);
    void clear();
    void new_search() { gen_ = (gen_ + 1) & 31; }
    TTEntry* probe(U64 key, bool& hit);
    void store(TTEntry* e, U64 key, Move m, int score, int eval, int depth, Bound b, bool pv);
    void prefetch(U64 key) const { __builtin_prefetch(&t_[index(key)]); }
    int hashfull() const;

private:
    struct alignas(32) Cluster { TTEntry e[3]; char pad[2]; };
    std::size_t index(U64 key) const { return std::size_t((static_cast<unsigned __int128>(key) * n_) >> 64); }
    std::unique_ptr<Cluster[]> t_;
    std::size_t n_ = 0;
    int gen_ = 0;
};

using PieceTo = std::int16_t[12][64];

struct Histories {
    std::int16_t quiet[2][2][2][4096];     // side, origin attacked, target attacked, from-to
    std::int16_t capture[12][64][7];       // piece, target, victim
    std::int16_t cont[13][64][12][64];     // previous piece-to, this piece-to
    std::int16_t corr_pawn[2][16384], corr_np[2][2][16384], corr_cont[2][12][64];
};

struct Frame {
    PieceTo* cont;
    int eval;
    Move move, excluded;
    int piece, to;
    int cutoffs;
    bool tt_pv;
};

struct SearchShared;

struct Worker {
    int id = 0;
    SearchShared* shared = nullptr;
    Position root;
    std::vector<U64> keys; // positions since the start of the game, for repetitions
    std::unique_ptr<Histories> h = std::make_unique<Histories>();
    std::unique_ptr<nnue::Stack> net = std::make_unique<nnue::Stack>();
    std::atomic<U64> nodes{0};
    int sel_depth = 0, root_depth = 0, nmp_min_ply = 0;
    Move best = NO_MOVE;
    int score = 0;
    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pv_len[MAX_PLY + 1];
    U64 move_nodes[4096];

    void clear();
    void iterate();
    int evaluate(const Position& p);

private:
    template <bool PV> int search(const Position& p, Frame* f, int ply, int alpha, int beta, int depth, bool cut);
    template <bool PV> int qsearch(const Position& p, Frame* f, int ply, int alpha, int beta);
    int corrected(const Position& p, const Frame* f, int raw) const;
    void correct(const Position& p, const Frame* f, int diff, int depth);
    int quiet_history(const Position& p, const Frame* f, Move m, U64 threats) const;
    void update_quiet(const Position& p, Frame* f, Move m, U64 threats, int bonus);
    void do_move(const Position& p, Position& q, Frame* f, Move m);
    void undo_move() { net->pop(); keys.pop_back(); }
    bool is_draw(const Position& p, int ply) const;
    bool stopped();
};

struct SearchShared {
    TransTable tt;
    std::atomic<bool> stop{false};
    Limits lim;
    std::chrono::steady_clock::time_point start;
    std::int64_t soft_ms = 0, hard_ms = 0; // 0 means no limit
    bool silent = false;
    const nnue::Net* net = nnue::embedded();
    Settings set;
    int lmr[2][64][64];
    void apply_settings(); // call after changing `set`
    std::vector<std::unique_ptr<Worker>> workers;

    explicit SearchShared(std::size_t mb = 16, int threads = 1);
    void set_threads(int n);
    void new_game();
    Move go(const Position& p, const std::vector<U64>& keys, const Limits& l); // blocks until done
    U64 total_nodes() const;
    std::int64_t elapsed_ms() const;
};

extern int MOVE_OVERHEAD;
