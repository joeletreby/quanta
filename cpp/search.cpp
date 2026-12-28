#include "search.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int MOVE_OVERHEAD = 20;

void SearchShared::apply_settings() {
    std::memset(lmr, 0, sizeof lmr);
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) {
            lmr[0][d][m] = int(set.lmr_q_base + 102400 * std::log(d) * std::log(m) / set.lmr_q_div); // quiet moves
            lmr[1][d][m] = int(set.lmr_c_base + 102400 * std::log(d) * std::log(m) / set.lmr_c_div); // captures
        }
}

// ---------------------------------------------------------------- transposition table

void TransTable::resize(std::size_t mb) {
    n_ = std::max<std::size_t>(1, mb * 1024 * 1024 / sizeof(Cluster));
    t_ = std::make_unique<Cluster[]>(n_);
}
void TransTable::clear() { std::memset(static_cast<void*>(t_.get()), 0, n_ * sizeof(Cluster)); gen_ = 0; }

TTEntry* TransTable::probe(U64 key, bool& hit) {
    TTEntry* e = t_[index(key)].e;
    const auto k = std::uint16_t(key);
    for (int i = 0; i < 3; ++i)
        if (e[i].key == k && (e[i].gen_bound & 3)) { hit = true; return e + i; }
    hit = false;
    auto worth = [&](const TTEntry& x) { return x.depth - 4 * ((gen_ - (x.gen_bound >> 3)) & 31) - ((x.gen_bound & 3) ? 0 : 1000); };
    TTEntry* r = e;
    for (int i = 1; i < 3; ++i) if (worth(e[i]) < worth(*r)) r = e + i;
    return r;
}
void TransTable::store(TTEntry* e, U64 key, Move m, int score, int eval, int depth, Bound b, bool pv) {
    const auto k = std::uint16_t(key);
    const bool same = e->key == k;
    if (m || !same) e->move = m;
    if (b == EXACT || !same || depth + 4 + 2 * pv > e->depth || (e->gen_bound >> 3) != gen_) {
        e->key = k; e->score = std::int16_t(score); e->eval = std::int16_t(eval);
        e->depth = std::uint8_t(std::max(depth, 0));
        e->gen_bound = std::uint8_t(gen_ << 3 | pv << 2 | b);
    }
}
int TransTable::hashfull() const {
    int c = 0;
    for (std::size_t i = 0; i < std::min<std::size_t>(334, n_); ++i)
        for (auto& e : t_[i].e) c += (e.gen_bound & 3) && (e.gen_bound >> 3) == gen_;
    return std::min(1000, c);
}

static int to_tt(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
static int from_tt(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }

// ---------------------------------------------------------------- evaluation

// Used only to bootstrap the first network: material plus a mild pull to the centre.
static int simple_eval(const Position& p) {
    static const int val[6] = {100, 320, 335, 500, 950, 0};
    int s = 0;
    const bool endgame = count(p.occ()) < 14;
    for (U64 b = p.occ(); b;) {
        const int sq = pop(b), pc = p.board[sq], c = pc / 6, t = pc % 6;
        const int r = c ? 7 - sq / 8 : sq / 8, f = sq % 8;
        const int centre = 6 - std::abs(2 * f - 7) / 2 - std::abs(2 * r - 7) / 2;
        int v = val[t];
        if (t == PAWN) v += r * r * (endgame ? 3 : 1) + (r > 1 ? centre * 3 : 0);
        else if (t == KNIGHT) v += centre * 9 - 25;
        else if (t == BISHOP) v += centre * 5 - 10;
        else if (t == ROOK) v += r == 6 ? 20 : 0;
        else if (t == QUEEN) v += centre * 2;
        else v += endgame ? centre * 9 : -centre * 9 - r * 10;
        s += c == p.stm ? v : -v;
    }
    return s + 12;
}

int Worker::evaluate(const Position& p) {
    int v = net->net ? net->evaluate(p) : simple_eval(p);
    if (net->net) {
        const int mat = 3 * count(p.by_type[KNIGHT]) + 3 * count(p.by_type[BISHOP]) + 5 * count(p.by_type[ROOK]) + 9 * count(p.by_type[QUEEN]);
        v = v * (10 * shared->set.mat_base + shared->set.mat_mul * mat) / 10240;
    }
    v = v * (220 - p.halfmove) / 220;
    return std::clamp(v, -MATE_BOUND + 1, MATE_BOUND - 1);
}

static int corr_index(U64 k) { return int(k & 16383); }

int Worker::corrected(const Position& p, const Frame* f, int raw) const {
    const int s = p.stm;
    int c = shared->set.corr_pawn * h->corr_pawn[s][corr_index(p.pawn_key)] + shared->set.corr_np * (h->corr_np[s][0][corr_index(p.non_pawn_key[0])] +
            h->corr_np[s][1][corr_index(p.non_pawn_key[1])]);
    if ((f - 1)->piece < 12) c += shared->set.corr_cont * h->corr_cont[s][(f - 1)->piece][(f - 1)->to];
    return std::clamp(raw + c / 65536, -MATE_BOUND + 1, MATE_BOUND - 1);
}
void Worker::correct(const Position& p, const Frame* f, int diff, int depth) {
    const int bonus = std::clamp(diff * depth / 8, -256, 256), s = p.stm;
    auto upd = [&](std::int16_t& e) { e = std::int16_t(e + bonus * 8 - e * std::abs(bonus) / 1024); };
    upd(h->corr_pawn[s][corr_index(p.pawn_key)]);
    upd(h->corr_np[s][0][corr_index(p.non_pawn_key[0])]);
    upd(h->corr_np[s][1][corr_index(p.non_pawn_key[1])]);
    if ((f - 1)->piece < 12) upd(h->corr_cont[s][(f - 1)->piece][(f - 1)->to]);
}

// ---------------------------------------------------------------- move history

static void gravity(std::int16_t& e, int bonus) { e = std::int16_t(e + bonus - e * std::abs(bonus) / 16384); }

int Worker::quiet_history(const Position& p, const Frame* f, Move m, U64 thr) const {
    const int a = from_sq(m), t = to_sq(m), pc = p.board[a];
    return h->quiet[p.stm][thr >> a & 1][thr >> t & 1][m & 4095] + (*(f - 1)->cont)[pc][t] + (*(f - 2)->cont)[pc][t] +
           (*(f - 4)->cont)[pc][t] / 2;
}
void Worker::update_quiet(const Position& p, Frame* f, Move m, U64 thr, int bonus) {
    const int a = from_sq(m), t = to_sq(m), pc = p.board[a];
    gravity(h->quiet[p.stm][thr >> a & 1][thr >> t & 1][m & 4095], bonus);
    for (int i : {1, 2, 4}) if ((f - i)->piece < 12) gravity((*(f - i)->cont)[pc][t], bonus);
}

// ---------------------------------------------------------------- helpers

void Worker::clear() {
    std::memset(static_cast<void*>(h.get()), 0, sizeof(Histories));
}
void Worker::do_move(const Position& p, Position& q, Frame* f, Move m) {
    f->move = m;
    f->piece = p.board[from_sq(m)];
    f->to = to_sq(m);
    f->cont = &h->cont[f->piece][f->to];
    q = p;
    Dirty d;
    q.make(m, d);
    shared->tt.prefetch(q.key);
    net->push(q);
    keys.push_back(q.key);
    nodes.store(nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}
bool Worker::is_draw(const Position& p, int ply) const {
    if (p.insufficient_material()) return true;
    if (p.halfmove >= 100) {
        if (!p.checkers) return true;
        MoveList l;
        p.generate(l, false);
        for (int i = 0; i < l.n; ++i) if (p.legal(l.m[i])) return true;
        return false;
    }
    const int n = int(keys.size()) - 1;
    int reps = 0;
    for (int i = 4; i <= p.halfmove && i <= n; i += 2)
        if (keys[n - i] == p.key && (i < ply || ++reps == 2)) return true; // once inside the search, twice before it
    return false;
}
bool Worker::stopped() {
    if (shared->stop.load(std::memory_order_relaxed)) return true;
    if (id || root_depth <= 1) return false;
    const U64 n = nodes.load(std::memory_order_relaxed);
    if (shared->lim.nodes && n >= shared->lim.nodes) return shared->stop = true;
    if ((n & 1023) == 0 && shared->hard_ms && shared->elapsed_ms() >= shared->hard_ms) return shared->stop = true;
    return false;
}

static const int victim_value[7] = {100, 320, 330, 500, 950, 0, 0};

static Move next_move(MoveList& l, int i) {
    int b = i;
    for (int j = i + 1; j < l.n; ++j) if (l.score[j] > l.score[b]) b = j;
    std::swap(l.m[i], l.m[b]);
    std::swap(l.score[i], l.score[b]);
    return l.m[i];
}

// ---------------------------------------------------------------- quiescence

template <bool PV>
int Worker::qsearch(const Position& p, Frame* f, int ply, int alpha, int beta) {
    if (PV) pv_len[ply] = 0;
    if (stopped()) return 0;
    if (is_draw(p, ply)) return 0;
    sel_depth = std::max(sel_depth, ply);
    if (ply >= MAX_PLY - 4) return p.checkers ? 0 : evaluate(p);

    bool hit;
    TTEntry* e = shared->tt.probe(p.key, hit);
    const TTEntry tte = *e;
    const int tts = hit ? from_tt(tte.score, ply) : 0;
    const int bound = hit ? tte.gen_bound & 3 : 0;
    if (!PV && bound && (bound == EXACT || (bound == LOWER && tts >= beta) || (bound == UPPER && tts <= alpha))) return tts;
    f->tt_pv = PV || (hit && (tte.gen_bound & 4));

    const int alpha0 = alpha;
    int raw = NO_EVAL, best, futility = -INF;
    if (p.checkers) best = -MATE + ply;
    else {
        raw = hit && tte.eval != NO_EVAL ? tte.eval : evaluate(p);
        best = f->eval = corrected(p, f, raw);
        if (bound && std::abs(tts) < MATE_BOUND && (bound == EXACT || (bound == LOWER ? tts > best : tts < best))) best = tts;
        if (best >= beta) {
            if (!hit) shared->tt.store(e, p.key, NO_MOVE, to_tt(best, ply), raw, 0, LOWER, f->tt_pv);
            return best;
        }
        alpha = std::max(alpha, best);
        futility = best + shared->set.qs_fut;
    }

    MoveList l;
    p.generate(l, !p.checkers);
    const Move ttm = hit ? tte.move : NO_MOVE;
    for (int i = 0; i < l.n; ++i) {
        const Move m = l.m[i];
        if (m == ttm) l.score[i] = 1 << 30;
        else if (is_noisy(m)) l.score[i] = (1 << 20) + 16 * victim_value[p.captured_type(m)] + (is_promo(m) ? 10000 : 0) + h->capture[p.board[from_sq(m)]][to_sq(m)][p.captured_type(m)];
        else l.score[i] = h->cont[(f - 1)->piece][(f - 1)->to][p.board[from_sq(m)]][to_sq(m)] - (1 << 16);
    }

    Move best_move = NO_MOVE;
    int legal = 0;
    Position q;
    for (int i = 0; i < l.n; ++i) {
        const Move m = next_move(l, i);
        if (!p.legal(m)) continue;
        ++legal;
        if (best > -MATE_BOUND) {
            if (p.checkers && !is_noisy(m)) break; // one safe evasion is enough
            if (!p.checkers) {
                if (!is_promo(m) && to_sq(m) != (f - 1)->to) {
                    if (legal > 3) continue;
                    if (futility + victim_value[p.captured_type(m)] <= alpha) { best = std::max(best, futility + victim_value[p.captured_type(m)]); continue; }
                }
                if (!p.see(m, -shared->set.qs_see)) continue;
            }
        }
        do_move(p, q, f, m);
        const int s = -qsearch<PV>(q, f + 1, ply + 1, -beta, -alpha);
        undo_move();
        if (shared->stop.load(std::memory_order_relaxed)) return 0;
        if (s > best) {
            best = s;
            if (s > alpha) {
                best_move = m;
                if (PV) {
                    pv[ply][0] = m;
                    std::copy(pv[ply + 1], pv[ply + 1] + pv_len[ply + 1], pv[ply] + 1);
                    pv_len[ply] = pv_len[ply + 1] + 1;
                }
                if (s >= beta) break;
                alpha = s;
            }
        }
    }
    if (p.checkers && !legal) return -MATE + ply;
    if (best >= beta && std::abs(best) < MATE_BOUND) best = (best + beta) / 2;
    shared->tt.store(e, p.key, best_move, to_tt(best, ply), raw, 0, best >= beta ? LOWER : UPPER, f->tt_pv);
    (void)alpha0;
    return best;
}

// ---------------------------------------------------------------- main search

template <bool PV>
int Worker::search(const Position& p, Frame* f, int ply, int alpha, int beta, int depth, bool cut) {
    const Settings& t = shared->set;
    if (depth <= 0) return qsearch<PV>(p, f, ply, alpha, beta);
    if (PV) pv_len[ply] = 0;
    if (stopped()) return 0;
    const bool root_node = ply == 0;
    sel_depth = std::max(sel_depth, ply);
    if (!root_node) {
        if (is_draw(p, ply)) return int(nodes.load(std::memory_order_relaxed) & 2) - 1;
        if (ply >= MAX_PLY - 4) return p.checkers ? 0 : evaluate(p);
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }
    const Move excluded = f->excluded;
    (f + 2)->cutoffs = 0;

    bool hit = false;
    TTEntry* e = shared->tt.probe(p.key, hit);
    const TTEntry tte = *e;
    const Move ttm = root_node && best ? best : hit ? tte.move : NO_MOVE;
    const int tts = hit ? from_tt(tte.score, ply) : 0, bound = hit ? tte.gen_bound & 3 : 0;
    if (!excluded) f->tt_pv = PV || (hit && (tte.gen_bound & 4));
    if (!PV && !excluded && bound && tte.depth >= depth + (tts >= beta) && p.halfmove < 90 && (cut == (tts >= beta) || depth <= 5) &&
        (bound == EXACT || (bound == LOWER && tts >= beta) || (bound == UPPER && tts <= alpha)))
        return tts;

    const bool in_check = p.checkers;
    int raw = NO_EVAL, eval = 0;
    bool improving = false;
    if (in_check) f->eval = NO_EVAL;
    else if (excluded) eval = f->eval;
    else {
        raw = hit && tte.eval != NO_EVAL ? tte.eval : evaluate(p);
        eval = f->eval = corrected(p, f, raw);
        if (bound && std::abs(tts) < MATE_BOUND && (bound == EXACT || (bound == LOWER ? tts > eval : tts < eval))) eval = tts;
    }
    if (!in_check) improving = (f - 2)->eval != NO_EVAL ? f->eval > (f - 2)->eval : (f - 4)->eval != NO_EVAL ? f->eval > (f - 4)->eval : true;

    Position q;
    if (!PV && !in_check && !excluded) {
        // The position is so good that a shallow search is very unlikely to change the verdict.
        if (depth <= 9 && std::abs(beta) < MATE_BOUND && eval < MATE_BOUND && eval - t.rfp_mul * (depth - improving) >= beta) return beta + (eval - beta) / 3;
        // So bad that only tactics could save it.
        if (depth <= 4 && eval + t.razor_mul * depth + t.razor_add < alpha) {
            const int s = qsearch<false>(p, f, ply, alpha, alpha + 1);
            if (s <= alpha) return s;
        }
        // Null move: if passing still fails high, a real move will too.
        if (cut && (f - 1)->move != NULL_MOVE && eval >= beta && f->eval >= beta - t.nmp_stat_mul * depth + t.nmp_stat_add && p.has_pieces(p.stm) && ply >= nmp_min_ply && beta > -MATE_BOUND) {
            const int r = (t.nmp_base + t.nmp_depth * depth) / 1024 + std::min((eval - beta) / t.nmp_eval, 3);
            f->move = NULL_MOVE; f->piece = 12; f->to = 0; f->cont = &h->cont[12][0];
            q = p;
            q.make_null();
            shared->tt.prefetch(q.key);
            net->push_null();
            keys.push_back(q.key);
            const int s = -search<false>(q, f + 1, ply + 1, -beta, -beta + 1, depth - r, false);
            undo_move();
            if (shared->stop.load(std::memory_order_relaxed)) return 0;
            if (s >= beta && s < MATE_BOUND) {
                if (depth < 15 || nmp_min_ply) return s;
                nmp_min_ply = ply + 3 * (depth - r) / 4; // verify at high depth to avoid zugzwang mistakes
                const int v = search<false>(p, f, ply, beta - 1, beta, depth - r, false);
                nmp_min_ply = 0;
                if (v >= beta) return s;
            }
        }
        // A good capture that beats beta by a margin at reduced depth is trusted.
        const int pb = beta + t.pc_margin - t.pc_improving * improving;
        if (depth >= 5 && std::abs(beta) < MATE_BOUND && !(bound && tte.depth >= depth - 3 && tts < pb)) {
            MoveList l;
            p.generate(l, true);
            for (int i = 0; i < l.n; ++i) l.score[i] = l.m[i] == ttm ? 1 << 30 : 16 * victim_value[p.captured_type(l.m[i])] + h->capture[p.board[from_sq(l.m[i])]][to_sq(l.m[i])][p.captured_type(l.m[i])];
            for (int i = 0; i < l.n; ++i) {
                const Move m = next_move(l, i);
                if (!p.legal(m) || !p.see(m, pb - f->eval)) continue;
                do_move(p, q, f, m);
                int s = -qsearch<false>(q, f + 1, ply + 1, -pb, -pb + 1);
                if (s >= pb) s = -search<false>(q, f + 1, ply + 1, -pb, -pb + 1, depth - 4, !cut);
                undo_move();
                if (shared->stop.load(std::memory_order_relaxed)) return 0;
                if (s >= pb) {
                    shared->tt.store(e, p.key, m, to_tt(s, ply), raw, depth - 3, LOWER, f->tt_pv);
                    return std::abs(s) < MATE_BOUND ? s - (pb - beta) : s;
                }
            }
        }
    }
    // Without a remembered move, a shallower search now will find one for next time.
    if (depth >= 4 && !ttm && (PV || cut) && !excluded) --depth;

    const U64 threats = p.threats(!p.stm);
    MoveList l;
    p.generate(l, false);
    for (int i = 0; i < l.n; ++i) {
        const Move m = l.m[i];
        if (m == ttm) l.score[i] = 1 << 30;
        else if (is_noisy(m)) {
            const int v = p.captured_type(m), hist = h->capture[p.board[from_sq(m)]][to_sq(m)][v];
            const int s = 16 * victim_value[v] + hist + (is_promo(m) ? 12000 : 0);
            l.score[i] = p.see(m, -s / 160) ? (1 << 22) + s : -(1 << 22) + s;
        } else if (is_promo(m)) l.score[i] = -(1 << 23);
        else {
            l.score[i] = quiet_history(p, f, m, threats) + h->quiet[p.stm][threats >> from_sq(m) & 1][threats >> to_sq(m) & 1][m & 4095];
        }
    }

    const int alpha0 = alpha;
    int best_score = -INF, moves = 0;
    Move best_move = NO_MOVE;
    Move quiets[64], caps[32];
    int nq = 0, nc = 0;
    bool skip_quiets = false;
    for (int i = 0; i < l.n; ++i) {
        const Move m = next_move(l, i);
        if (m == excluded || !p.legal(m)) continue;
        const bool noisy = is_noisy(m);
        if (skip_quiets && !noisy) continue;
        ++moves;
        const int victim = p.captured_type(m);
        const int hist = noisy ? h->capture[p.board[from_sq(m)]][to_sq(m)][victim] : quiet_history(p, f, m, threats);
        int r = shared->lmr[noisy][std::min(depth, 63)][std::min(moves, 63)];

        if (!root_node && best_score > -MATE_BOUND && p.has_pieces(p.stm)) {
            const int ld = std::max(0, depth - (r - hist / 12) / 1024);
            if (!noisy) {
                if (moves >= (t.lmp_base + t.lmp_mul * depth * depth) / (improving ? 100 : 200)) { skip_quiets = true; continue; }
                if (!in_check && ld <= 9 && f->eval + t.fut_add + t.fut_mul * ld <= alpha) { skip_quiets = true; continue; }
                if (ld <= 5 && hist < -t.hist_prune * depth) { skip_quiets = true; continue; }
                if (!p.see(m, -t.see_quiet * ld * ld)) continue;
            } else {
                if (!in_check && ld <= 6 && f->eval + t.cfut_add + t.cfut_mul * ld + victim_value[victim] + hist / 30 <= alpha) continue;
                if (!p.see(m, -t.see_cap * depth)) continue;
            }
        }

        // If every alternative is clearly worse than the remembered move, look deeper at it.
        int ext = 0;
        if (!root_node && ply < 2 * root_depth && m == ttm && !excluded && depth >= 6 && (bound & LOWER) && tte.depth >= depth - 3 && std::abs(tts) < MATE_BOUND) {
            const int sb = tts - depth * (f->tt_pv && !PV ? 2 : 1) * t.sing_mul / 100;
            f->excluded = m;
            const int s = search<false>(p, f, ply, sb - 1, sb, (depth - 1) / 2, cut);
            f->excluded = NO_MOVE;
            if (s < sb) ext = 1 + (!PV && s < sb - t.sing_double) + (!PV && !noisy && s < sb - t.sing_triple);
            else if (s >= beta && std::abs(s) < MATE_BOUND) return s;
            else if (tts >= beta) ext = -3 + PV;
            else if (cut) ext = -2;
        }

        const U64 before = nodes.load(std::memory_order_relaxed);
        do_move(p, q, f, m);
        const int nd = depth - 1 + ext;
        int s = 0;
        if (depth >= 2 && moves > 1 + root_node) {
            r += t.r_cut * cut - t.r_ttpv * f->tt_pv - t.r_pv * PV + t.r_worse * !improving - t.r_check * bool(q.checkers);
            r += (ttm && is_capture(ttm) && !noisy) ? t.r_ttcap : 0;
            r += (f + 1)->cutoffs > 3 ? t.r_cutoffs : 0;
            r -= hist * (noisy ? t.hist_c : t.hist_q) / 1024;
            const int d = std::clamp(nd - r / 1024, 1, nd + (PV || cut));
            s = -search<false>(q, f + 1, ply + 1, -alpha - 1, -alpha, d, true);
            if (s > alpha && d < nd) {
                const int nd2 = nd + (s > best_score + t.deeper) - (s < best_score + t.shallower);
                if (nd2 > d) s = -search<false>(q, f + 1, ply + 1, -alpha - 1, -alpha, nd2, !cut);
                if (!noisy) for (int k : {1, 2, 4}) if (int(k) <= 4 && (f - k)->piece < 12) gravity((*(f - k)->cont)[f->piece][f->to], s > alpha ? 1200 : -800);
            }
        } else if (!PV || moves > 1)
            s = -search<false>(q, f + 1, ply + 1, -alpha - 1, -alpha, nd, !cut);
        if (PV && (moves == 1 || s > alpha)) s = -search<true>(q, f + 1, ply + 1, -beta, -alpha, nd, false);
        undo_move();
        if (shared->stop.load(std::memory_order_relaxed)) return 0;
        if (root_node) move_nodes[m & 4095] += nodes.load(std::memory_order_relaxed) - before;

        if (s > best_score) {
            best_score = s;
            if (s > alpha) {
                best_move = m;
                if (root_node) best = m;
                if (PV) {
                    pv[ply][0] = m;
                    std::copy(pv[ply + 1], pv[ply + 1] + pv_len[ply + 1], pv[ply] + 1);
                    pv_len[ply] = pv_len[ply + 1] + 1;
                }
                if (s >= beta) { ++f->cutoffs; break; }
                alpha = s;
                if (depth > 3 && depth < 14 && std::abs(s) < MATE_BOUND) --depth; // later moves are unlikely to be better still
            }
        }
        if (m != best_move) {
            if (noisy) { if (nc < 32) caps[nc++] = m; }
            else if (nq < 64) quiets[nq++] = m;
        }
    }
    if (!moves) return excluded ? alpha : in_check ? -MATE + ply : 0;

    if (best_score >= beta || best_move) {
        const int bonus = std::min(t.bonus_mul * depth - 60, t.bonus_max), malus = std::min(t.malus_mul * depth - 40, t.malus_max);
        auto cap_entry = [&](Move m) -> std::int16_t& { return h->capture[p.board[from_sq(m)]][to_sq(m)][p.captured_type(m)]; };
        if (best_score >= beta) {
            if (is_noisy(best_move)) gravity(cap_entry(best_move), bonus);
            else {
                update_quiet(p, f, best_move, threats, bonus);
                for (int i = 0; i < nq; ++i) update_quiet(p, f, quiets[i], threats, -malus);
            }
            for (int i = 0; i < nc; ++i) gravity(cap_entry(caps[i]), -malus);
        }
    } else if (!root_node && (f - 1)->piece < 12 && !in_check && (f - 1)->move != NULL_MOVE && !is_noisy((f - 1)->move) && (f - 2)->piece < 12) {
        gravity((*(f - 2)->cont)[(f - 1)->piece][(f - 1)->to], std::min(100 * depth, 1000)); // the move leading here was good
    }
    if (best_score >= beta && std::abs(best_score) < MATE_BOUND && std::abs(alpha) < MATE_BOUND) best_score = (best_score * depth + beta) / (depth + 1);

    if (!excluded) {
        const Bound b = best_score >= beta ? LOWER : alpha > alpha0 ? EXACT : UPPER;
        shared->tt.store(e, p.key, best_move, to_tt(best_score, ply), raw, depth, b, f->tt_pv);
        if (!in_check && (!best_move || !is_noisy(best_move)) && std::abs(best_score) < MATE_BOUND && !(b == LOWER && best_score <= f->eval) && !(b == UPPER && best_score >= f->eval))
            correct(p, f, best_score - f->eval, depth);
    }
    return best_score;
}

// ---------------------------------------------------------------- iterative deepening

static std::string score_str(int s) {
    if (std::abs(s) >= MATE_BOUND) return "mate " + std::to_string(s > 0 ? (MATE - s + 1) / 2 : -(MATE + s) / 2);
    return "cp " + std::to_string(s);
}

void Worker::iterate() {
    Frame frames[MAX_PLY + 12];
    std::memset(static_cast<void*>(frames), 0, sizeof frames);
    for (auto& x : frames) { x.cont = &h->cont[12][0]; x.piece = 12; x.eval = NO_EVAL; }
    Frame* f = frames + 6;
    nodes = 0; best = NO_MOVE; score = 0; nmp_min_ply = 0;
    std::memset(move_nodes, 0, sizeof move_nodes);
    net->net = shared->net;
    if (net->net) net->reset(root);
    int stable = 0, prev_score = 0;
    Move last_best = NO_MOVE;
    for (int d = 1; d <= shared->lim.depth; ++d) {
        root_depth = d; sel_depth = 0;
        int delta = shared->set.aspiration + std::abs(score) / 40, a = -INF, b = INF, dd = d;
        if (d >= 4) { a = std::max(score - delta, -INF); b = std::min(score + delta, INF); }
        while (true) {
            const int s = search<true>(root, f, 0, a, b, std::max(1, dd), false);
            if (shared->stop) break;
            if (s <= a) { b = (a + b) / 2; a = std::max(s - delta, -INF); dd = d; }
            else if (s >= b) { b = std::min(s + delta, INF); if (std::abs(s) < MATE_BOUND) dd = std::max(dd - 1, d - 3); }
            else { score = s; break; }
            delta += delta / 2;
            if (delta > 800) { a = -INF; b = INF; }
        }
        if (shared->stop) break;
        if (id) continue;
        if (!shared->silent) {
            const std::int64_t ms = std::max<std::int64_t>(1, shared->elapsed_ms());
            const U64 n = shared->total_nodes();
            std::string line;
            for (int i = 0; i < pv_len[0]; ++i) line += ' ' + move_str(pv[0][i]);
            std::printf("info depth %d seldepth %d score %s nodes %llu nps %llu hashfull %d time %lld pv%s\n", d, sel_depth, score_str(score).c_str(),
                        (unsigned long long)n, (unsigned long long)(n * 1000 / ms), shared->tt.hashfull(), (long long)ms, line.c_str());
            std::fflush(stdout);
        }
        stable = best == last_best ? std::min(stable + 1, 8) : 0;
        last_best = best;
        if (shared->lim.soft_nodes && nodes >= shared->lim.soft_nodes) break;
        if (shared->soft_ms) {
            // Spend less when the choice is settled, more when it is contested or the score drops.
            const double share = double(move_nodes[best & 4095]) / double(std::max<U64>(1, nodes));
            const double k = (d >= 7 ? 2.1 - 1.5 * share : 1.0) * (1.25 - 0.05 * stable) * std::clamp(1.0 + (prev_score - score) / 150.0, 0.8, 1.5);
            if (shared->elapsed_ms() >= std::int64_t(double(shared->soft_ms) * k)) break;
        }
        prev_score = score;
    }
    if (!id) shared->stop = true;
}

SearchShared::SearchShared(std::size_t mb, int threads) { tt.resize(mb); set_threads(threads); new_game(); apply_settings(); }
void SearchShared::set_threads(int n) {
    workers.clear();
    for (int i = 0; i < n; ++i) {
        workers.push_back(std::make_unique<Worker>());
        workers.back()->id = i;
        workers.back()->shared = this;
        workers.back()->clear();
    }
}
void SearchShared::new_game() { tt.clear(); for (auto& w : workers) w->clear(); }
U64 SearchShared::total_nodes() const { U64 n = 0; for (auto& w : workers) n += w->nodes; return n; }
std::int64_t SearchShared::elapsed_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
}

Move SearchShared::go(const Position& p, const std::vector<U64>& keys, const Limits& l) {
    start = std::chrono::steady_clock::now();
    lim = l;
    lim.depth = std::clamp(lim.depth, 1, MAX_PLY - 8);
    soft_ms = hard_ms = 0;
    if (l.movetime) hard_ms = std::max<std::int64_t>(1, l.movetime - MOVE_OVERHEAD);
    else if (l.time[p.stm] > 0) {
        const std::int64_t left = std::max<std::int64_t>(1, l.time[p.stm] - MOVE_OVERHEAD), inc = l.inc[p.stm];
        const double base = l.movestogo ? double(left) / std::min(l.movestogo + 1, 40) + 0.7 * double(inc) : double(left) / 21 + 0.75 * double(inc);
        hard_ms = std::max<std::int64_t>(1, std::int64_t(std::min(base * 4.5, double(left) * 0.6)));
        soft_ms = std::max<std::int64_t>(1, std::min(std::int64_t(base * 0.72), hard_ms));
    }
    tt.new_search();
    stop = false;
    for (auto& w : workers) { w->root = p; w->keys = keys; w->nodes = 0; }
    std::vector<std::thread> pool;
    for (std::size_t i = 1; i < workers.size(); ++i) pool.emplace_back([&, i] { workers[i]->iterate(); });
    workers[0]->iterate();
    for (auto& t : pool) t.join();
    Move m = workers[0]->best;
    if (!m) { // nothing finished: play any legal move
        MoveList ml;
        p.generate(ml, false);
        for (int i = 0; i < ml.n && !m; ++i) if (p.legal(ml.m[i])) m = ml.m[i];
    }
    return m;
}
