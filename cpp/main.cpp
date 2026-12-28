// UCI front end.
#include "search.h"
#include <cstdio>
#include <iostream>
#include <sstream>

void datagen(int threads, double seconds, const std::string& path, U64 soft, U64 seed, const nnue::Net* net);

void tune(int threads, double seconds, U64 nodes, double planned, const std::string& file, U64 seed);

static const char* TESTS[][3] = {
    {START_FEN, "5", "4865609"},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "4", "4085603"},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "6", "11030083"},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", "5", "15833292"},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", "5", "89941194"},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", "5", "164075551"}};

// Incremental network updates must equal a fresh computation at every position.
static bool check_net(const Position& p, nnue::Stack& st, int depth) {
    static auto fresh = std::make_unique<nnue::Stack>();
    fresh->net = st.net;
    fresh->reset(p);
    if (st.evaluate(p) != fresh->evaluate(p)) return false;
    if (!depth) return true;
    MoveList l;
    p.generate(l, false);
    for (int i = 0; i < l.n; ++i) {
        if (!p.legal(l.m[i])) continue;
        Position q = p;
        Dirty d;
        q.make(l.m[i], d);
        st.push(q);
        const bool ok = check_net(q, st, depth - 1);
        st.pop();
        if (!ok) return false;
    }
    return true;
}

static int self_test() {
    int bad = 0;
    for (auto& t : TESTS) {
        Position p;
        p.set_fen(t[0]);
        const U64 n = perft(p, std::atoi(t[1]));
        const bool ok = n == std::strtoull(t[2], nullptr, 10);
        bad += !ok;
        std::printf("perft  %s  %llu\n", ok ? "ok " : "BAD", (unsigned long long)n);
        if (nnue::embedded()) {
            auto st = std::make_unique<nnue::Stack>();
            st->net = nnue::embedded();
            st->reset(p);
            const bool same = check_net(p, *st, 3);
            bad += !same;
            std::printf("net    %s\n", same ? "ok " : "BAD");
        }
    }
    // {position, best move}: mates and simple tactics every correct engine must find.
    const char* mates[][2] = {{"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"},
                              {"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"},
                              {"r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", "f6a6"}};
    SearchShared s(16, 1);
    s.silent = true;
    for (auto& m : mates) {
        Position p;
        p.set_fen(m[0]);
        Limits l;
        l.depth = 14;
        s.new_game();
        const std::string got = move_str(s.go(p, {p.key}, l));
        const bool ok = got == m[1] && s.workers[0]->score >= MATE_BOUND;
        bad += !ok;
        std::printf("mate   %s  %s\n", ok ? "ok " : "BAD", got.c_str());
    }
    std::puts(bad ? "FAILED" : "all tests passed");
    return bad != 0;
}

static void bench(int depth) {
    SearchShared s(16, 1);
    s.silent = true;
    U64 n = 0;
    std::int64_t ms = 0;
    for (auto& t : TESTS) {
        Position p;
        p.set_fen(t[0]);
        Limits l;
        l.depth = depth;
        s.new_game();
        s.go(p, {p.key}, l);
        n += s.total_nodes();
        ms += s.elapsed_ms();
    }
    std::printf("%llu nodes %llu nps\n", (unsigned long long)n, (unsigned long long)(n * 1000 / U64(std::max<std::int64_t>(1, ms))));
}

int main(int argc, char** argv) {
    init_attacks();
    auto arg = [&](int i, const char* d) { return std::string(argc > i ? argv[i] : d); };
    const std::string cmd = arg(1, "");
    if (cmd == "test") return self_test();
    if (cmd == "bench") return bench(std::stoi(arg(2, "12"))), 0;
    if (cmd == "datagen") { // datagen threads seconds file soft_nodes seed [net]
        const nnue::Net* net = argc > 7 ? nnue::load_file(argv[7]) : nnue::embedded();
        if (argc > 7 && !net) return std::puts("bad net"), 1;
        datagen(std::stoi(arg(2, "2")), std::stod(arg(3, "60")), arg(4, "data.bin"), std::stoull(arg(5, "1500")), std::stoull(arg(6, "1")), net);
        return 0;
    }

    if (cmd == "tune") { // tune threads seconds nodes planned_pairs file [seed]
        tune(std::stoi(arg(2, "2")), std::stod(arg(3, "600")), std::stoull(arg(4, "4000")), std::stod(arg(5, "20000")), arg(6, "tuned.txt"), std::stoull(arg(7, "1")));
        return 0;
    }

    SearchShared s(16, 1);
    Position p;
    p.set_fen(START_FEN);
    std::vector<U64> keys{p.key};
    std::thread th;
    auto halt = [&] { s.stop = true; if (th.joinable()) th.join(); };
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string t;
        in >> t;
        if (t == "uci") {
            std::puts("id name Quanta 2.1\nid author Youssef Eletreby\n"
                      "option name Hash type spin default 16 min 1 max 65536\n"
                      "option name Threads type spin default 1 min 1 max 256\n"
                      "option name Move Overhead type spin default 20 min 0 max 5000\n"
                      "option name EvalFile type string default <embedded>\nuciok");
        } else if (t == "isready") std::puts("readyok");
        else if (t == "ucinewgame") { halt(); s.new_game(); }
        else if (t == "setoption") {
            halt();
            std::string w, name, value;
            in >> w;
            while (in >> w && w != "value") name += (name.empty() ? "" : " ") + w;
            std::getline(in >> std::ws, value);
            if (name == "Hash") s.tt.resize(std::stoull(value));
            else if (name == "Threads") s.set_threads(std::stoi(value));
            else if (name == "Move Overhead") MOVE_OVERHEAD = std::stoi(value);
            else if (name == "EvalFile" && value != "<embedded>") {
                if (const auto* n = nnue::load_file(value)) s.net = n; else std::puts("info string could not load network");
            }
        } else if (t == "position") {
            halt();
            std::string w, fen;
            in >> w;
            if (w == "startpos") { fen = START_FEN; in >> w; }
            else while (in >> w && w != "moves") fen += w + ' ';
            if (!p.set_fen(fen)) { std::puts("info string bad position"); p.set_fen(START_FEN); }
            keys = {p.key};
            while (in >> w) {
                const Move m = parse_move(p, w);
                if (!m) break;
                Dirty d;
                p.make(m, d);
                keys.push_back(p.key);
            }
        } else if (t == "go") {
            halt();
            Limits l;
            std::string w;
            while (in >> w) {
                if (w == "depth") in >> l.depth;
                else if (w == "nodes") in >> l.nodes;
                else if (w == "movetime") in >> l.movetime;
                else if (w == "wtime") in >> l.time[0];
                else if (w == "btime") in >> l.time[1];
                else if (w == "winc") in >> l.inc[0];
                else if (w == "binc") in >> l.inc[1];
                else if (w == "movestogo") in >> l.movestogo;
                else if (w == "infinite") l.infinite = true;
            }
            s.stop = false;
            th = std::thread([&, l] {
                const Move m = s.go(p, keys, l);
                std::printf("bestmove %s\n", move_str(m).c_str());
                std::fflush(stdout);
            });
        } else if (t == "stop") halt();
        else if (t == "eval") {
            auto& w = *s.workers[0];
            w.net->net = s.net;
            if (s.net) w.net->reset(p);
            std::printf("%d\n", w.evaluate(p));
        } else if (t == "d") std::puts(p.fen().c_str());
        else if (t == "quit") break;
        std::fflush(stdout);
    }
    halt();
}
