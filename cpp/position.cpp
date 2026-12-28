#include "position.h"
#include <cstring>
#include <sstream>
#include <vector>

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
U64 knight_att[64], king_att[64], pawn_att[2][64];
static U64 between_bb[64][64], line_bb[64][64];
static U64 z_piece[12][64], z_castle[16], z_ep[8], z_stm;

struct Magic { U64 mask, magic; U64* att; int shift; };
static Magic b_magic[64], r_magic[64];
static U64 b_table[5248], r_table[102400];

U64 bishop_attacks(int s, U64 o) { auto& m = b_magic[s]; return m.att[(o & m.mask) * m.magic >> m.shift]; }
U64 rook_attacks(int s, U64 o) { auto& m = r_magic[s]; return m.att[(o & m.mask) * m.magic >> m.shift]; }

static U64 rng_state = 0x9E3779B97F4A7C15ULL;
static U64 rnd() {
    U64 z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ z >> 27) * 0x94D049BB133111EBULL;
    return z ^ z >> 31;
}

static U64 ray_attacks(int s, U64 occ, const int d[4][2]) {
    U64 a = 0;
    for (int i = 0; i < 4; ++i)
        for (int f = s % 8 + d[i][0], r = s / 8 + d[i][1]; f >= 0 && f < 8 && r >= 0 && r < 8; f += d[i][0], r += d[i][1]) {
            a |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
        }
    return a;
}

static void init_magics(Magic* ms, U64* table, const int d[4][2]) {
    for (int s = 0; s < 64; ++s) {
        const U64 edges = ((0xFFULL | 0xFFULL << 56) & ~(0xFFULL << s / 8 * 8)) |
                          ((0x0101010101010101ULL | 0x8080808080808080ULL) & ~(0x0101010101010101ULL << s % 8));
        Magic& m = ms[s];
        m.mask = ray_attacks(s, 0, d) & ~edges;
        const int bits = count(m.mask), size = 1 << bits;
        m.shift = 64 - bits;
        m.att = table;
        table += size;
        std::vector<U64> occs(size), refs(size);
        U64 b = 0;
        for (int i = 0; i < size; ++i) {
            occs[i] = b; refs[i] = ray_attacks(s, b, d);
            b = (b - m.mask) & m.mask;
        }
        std::vector<int> stamp(size, 0);
        for (int tries = 1;; ++tries) {
            m.magic = rnd() & rnd() & rnd();
            if (count((m.mask * m.magic) >> 56) < 6) continue;
            int i = 0;
            for (; i < size; ++i) {
                const int idx = int(occs[i] * m.magic >> m.shift);
                if (stamp[idx] != tries) { stamp[idx] = tries; m.att[idx] = refs[i]; }
                else if (m.att[idx] != refs[i]) break;
            }
            if (i == size) break;
        }
    }
}

void init_attacks() {
    static const int bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}, rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static const int nd[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
    init_magics(b_magic, b_table, bd);
    init_magics(r_magic, r_table, rd);
    auto on = [](int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8 ? bit(r * 8 + f) : 0ULL; };
    for (int s = 0; s < 64; ++s) {
        const int f = s % 8, r = s / 8;
        for (auto& d : nd) knight_att[s] |= on(f + d[0], r + d[1]);
        for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) if (x || y) king_att[s] |= on(f + x, r + y);
        pawn_att[WHITE][s] = on(f - 1, r + 1) | on(f + 1, r + 1);
        pawn_att[BLACK][s] = on(f - 1, r - 1) | on(f + 1, r - 1);
    }
    for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b) {
            if (a == b) continue;
            for (auto att : {bishop_attacks, rook_attacks})
                if (att(a, 0) & bit(b)) {
                    line_bb[a][b] = (att(a, 0) & att(b, 0)) | bit(a) | bit(b);
                    between_bb[a][b] = att(a, bit(b)) & att(b, bit(a));
                }
        }
    for (auto& p : z_piece) for (U64& x : p) x = rnd();
    for (U64& x : z_castle) x = rnd();
    for (U64& x : z_ep) x = rnd();
    z_stm = rnd();
    z_castle[0] = 0;
}

void Position::put(int pc, int s) {
    by_type[pc % 6] |= bit(s); by_color[pc / 6] |= bit(s); board[s] = std::uint8_t(pc);
    key ^= z_piece[pc][s];
    if (pc % 6 == PAWN) pawn_key ^= z_piece[pc][s]; else non_pawn_key[pc / 6] ^= z_piece[pc][s];
}
void Position::remove(int s) {
    const int pc = board[s];
    by_type[pc % 6] ^= bit(s); by_color[pc / 6] ^= bit(s); board[s] = NO_PIECE;
    key ^= z_piece[pc][s];
    if (pc % 6 == PAWN) pawn_key ^= z_piece[pc][s]; else non_pawn_key[pc / 6] ^= z_piece[pc][s];
}

U64 Position::attackers(int s, U64 o) const {
    return (pawn_att[BLACK][s] & pieces(WHITE, PAWN)) | (pawn_att[WHITE][s] & pieces(BLACK, PAWN)) |
           (knight_att[s] & by_type[KNIGHT]) | (king_att[s] & by_type[KING]) |
           (bishop_attacks(s, o) & (by_type[BISHOP] | by_type[QUEEN])) |
           (rook_attacks(s, o) & (by_type[ROOK] | by_type[QUEEN]));
}

U64 Position::find_threats(int c) const {
    const U64 o = occ(), p = pieces(c, PAWN);
    const U64 nl = p & ~0x0101010101010101ULL, nr = p & ~0x8080808080808080ULL;
    U64 a = c == WHITE ? (nl << 7 | nr << 9) : (nl >> 9 | nr >> 7);
    for (U64 b = pieces(c, KNIGHT); b;) a |= knight_att[pop(b)];
    for (U64 b = by_color[c] & (by_type[BISHOP] | by_type[QUEEN]); b;) a |= bishop_attacks(pop(b), o);
    for (U64 b = by_color[c] & (by_type[ROOK] | by_type[QUEEN]); b;) a |= rook_attacks(pop(b), o);
    return a | king_att[king(c)];
}

void Position::update_checks() {
    const int us = stm, them = !us, k = king(us);
    thr_known = false;
    checkers = attackers(k, occ()) & by_color[them];
    pinned = 0;
    U64 snipers = ((bishop_attacks(k, 0) & (by_type[BISHOP] | by_type[QUEEN])) |
                   (rook_attacks(k, 0) & (by_type[ROOK] | by_type[QUEEN]))) & by_color[them];
    while (snipers) {
        const U64 b = between_bb[k][pop(snipers)] & occ();
        if (count(b) == 1) pinned |= b & by_color[us];
    }
}

static const auto castle_mask = [] {
    struct T { int m[64]; } t;
    for (int& x : t.m) x = 15;
    t.m[0] = 15 & ~WQ; t.m[7] = 15 & ~WK; t.m[4] = 15 & ~(WK | WQ);
    t.m[56] = 15 & ~BQ; t.m[63] = 15 & ~BK; t.m[60] = 15 & ~(BK | BQ);
    return t;
}();

void Position::make(Move m, Dirty& d) {
    const int us = stm, them = !us, f = from_sq(m), t = to_sq(m), fl = flag_of(m), pc = board[f];
    d.na = d.ns = 0;
    auto sub = [&](int s) { d.sub_pc[d.ns] = board[s]; d.sub_sq[d.ns++] = std::uint8_t(s); remove(s); };
    auto add = [&](int p, int s) { d.add_pc[d.na] = std::uint8_t(p); d.add_sq[d.na++] = std::uint8_t(s); put(p, s); };

    if (ep != NO_SQ) { key ^= z_ep[ep % 8]; ep = NO_SQ; }
    ++halfmove; ++game_ply;
    sub(f);
    if (fl == EN_PASSANT) sub(t ^ 8);
    else if (is_capture(m)) sub(t);
    add(is_promo(m) ? us * 6 + promo_type(m) : pc, t);
    if (fl == CASTLE_K) { sub(t + 1); add(us * 6 + ROOK, t - 1); }
    else if (fl == CASTLE_Q) { sub(t - 2); add(us * 6 + ROOK, t + 1); }

    if (is_capture(m) || pc % 6 == PAWN) halfmove = 0;
    // Record en passant only when an enemy pawn can use it, so repetitions compare correctly.
    if (fl == DOUBLE_PUSH && (pawn_att[us][t ^ 8] & pieces(them, PAWN))) { ep = t ^ 8; key ^= z_ep[ep % 8]; }
    const int nc = castling & castle_mask.m[f] & castle_mask.m[t];
    key ^= z_castle[castling] ^ z_castle[nc];
    castling = nc;
    stm = them; key ^= z_stm;
    update_checks();
}

void Position::make_null() {
    if (ep != NO_SQ) { key ^= z_ep[ep % 8]; ep = NO_SQ; }
    ++halfmove; ++game_ply;
    stm = !stm; key ^= z_stm;
    update_checks();
}

bool Position::legal(Move m) const {
    const int us = stm, f = from_sq(m), t = to_sq(m), k = king(us);
    if (flag_of(m) == EN_PASSANT) {
        const U64 o = (occ() ^ bit(f) ^ bit(t ^ 8)) | bit(t);
        return !(attackers(k, o) & by_color[!us] & ~bit(t ^ 8));
    }
    if (f == k) {
        if (flag_of(m) == CASTLE_K || flag_of(m) == CASTLE_Q) return true; // checked when generated
        return !(attackers(t, occ() ^ bit(f)) & by_color[!us]);
    }
    return !(pinned & bit(f)) || (line_bb[k][f] & bit(t));
}

void Position::generate(MoveList& l, bool noisy) const {
    const int us = stm, them = !us, k = king(us);
    const U64 o = occ(), enemy = by_color[them], empty = ~o;
    for (U64 b = king_att[k] & enemy; b;) l.add(k, pop(b), CAPTURE);
    if (!noisy) for (U64 b = king_att[k] & empty; b;) l.add(k, pop(b), QUIET);
    if (count(checkers) > 1) return;

    const U64 target = checkers ? between_bb[k][lsb(checkers)] | checkers : ~0ULL;
    const U64 caps = enemy & target, quiets = noisy ? 0 : empty & target;

    const U64 pawns = pieces(us, PAWN);
    const int up = us == WHITE ? 8 : -8;
    const U64 last = us == WHITE ? 0xFFULL << 56 : 0xFFULL, third = us == WHITE ? 0xFFULL << 16 : 0xFFULL << 40;
    auto fwd = [&](U64 b) { return us == WHITE ? b << 8 : b >> 8; };
    const U64 one = fwd(pawns) & empty, two = fwd(one & third) & empty & target;
    for (U64 b = one & target & last; b;) {
        const int t = pop(b);
        l.add(t - up, t, PROMO + 3);
        if (!noisy) for (int i = 0; i < 3; ++i) l.add(t - up, t, PROMO + i);
    }
    if (!noisy) {
        for (U64 b = one & target & ~last; b;) { const int t = pop(b); l.add(t - up, t, QUIET); }
        for (U64 b = two; b;) { const int t = pop(b); l.add(t - 2 * up, t, DOUBLE_PUSH); }
    }
    for (U64 p = pawns; p;) {
        const int f = pop(p);
        for (U64 b = pawn_att[us][f] & caps; b;) {
            const int t = pop(b);
            if (bit(t) & last) for (int i = 3; i >= 0; --i) l.add(f, t, PROMO_CAPTURE + i);
            else l.add(f, t, CAPTURE);
        }
    }
    if (ep != NO_SQ && (!checkers || (target & (bit(ep) | bit(ep ^ 8)))))
        for (U64 b = pawn_att[them][ep] & pawns; b;) l.add(pop(b), ep, EN_PASSANT);

    for (int pt = KNIGHT; pt <= QUEEN; ++pt)
        for (U64 p = pieces(us, pt); p;) {
            const int f = pop(p);
            const U64 a = pt == KNIGHT ? knight_att[f]
                          : (pt != ROOK ? bishop_attacks(f, o) : 0) | (pt != BISHOP ? rook_attacks(f, o) : 0);
            for (U64 b = a & caps; b;) l.add(f, pop(b), CAPTURE);
            for (U64 b = a & quiets; b;) l.add(f, pop(b), QUIET);
        }

    if (!noisy && !checkers) {
        auto safe = [&](int s) { return !(attackers(s, o) & enemy); };
        if ((castling & (us ? BK : WK)) && !(o & (bit(k + 1) | bit(k + 2))) && safe(k + 1) && safe(k + 2)) l.add(k, k + 2, CASTLE_K);
        if ((castling & (us ? BQ : WQ)) && !(o & (bit(k - 1) | bit(k - 2) | bit(k - 3))) && safe(k - 1) && safe(k - 2)) l.add(k, k - 2, CASTLE_Q);
    }
}

bool Position::see(Move m, int threshold) const {
    static const int val[7] = {100, 320, 330, 500, 950, 0, 0};
    const int f = from_sq(m), t = to_sq(m);
    int gain = val[captured_type(m)], next = is_promo(m) ? promo_type(m) : board[f] % 6;
    if (is_promo(m)) gain += val[next] - val[PAWN];
    int bal = gain - threshold;
    if (bal < 0) return false;
    bal -= val[next];
    if (bal >= 0) return true;
    U64 o = (occ() ^ bit(f)) | bit(t);
    if (flag_of(m) == EN_PASSANT) o ^= bit(t ^ 8);
    const U64 diag = by_type[BISHOP] | by_type[QUEEN], orth = by_type[ROOK] | by_type[QUEEN];
    U64 att = attackers(t, o) & o;
    int side = !stm;
    while (true) {
        const U64 mine = att & by_color[side];
        if (!mine) break;
        int pt = PAWN;
        while (!(mine & by_type[pt])) ++pt;
        side = !side;
        bal = -bal - 1 - val[pt];
        if (bal >= 0) {
            if (pt == KING && (att & by_color[side])) side = !side; // king cannot capture into check
            break;
        }
        o ^= bit(lsb(mine & by_type[pt]));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) att |= bishop_attacks(t, o) & diag;
        if (pt == ROOK || pt == QUEEN) att |= rook_attacks(t, o) & orth;
        att &= o;
    }
    return side != stm;
}

bool Position::insufficient_material() const {
    return !(by_type[PAWN] | by_type[ROOK] | by_type[QUEEN]) && count(occ()) <= 3;
}

bool Position::set_fen(const std::string& fen) {
    std::memset(this, 0, sizeof *this);
    std::memset(board, NO_PIECE, 64);
    ep = NO_SQ;
    std::istringstream in(fen);
    std::string b, s, c, e;
    int hm = 0, fm = 1;
    in >> b >> s >> c >> e >> hm >> fm;
    int r = 7, f = 0;
    for (char ch : b) {
        if (ch == '/') { --r; f = 0; }
        else if (ch >= '1' && ch <= '8') f += ch - '0';
        else {
            const auto i = std::string("PNBRQKpnbrqk").find(ch);
            if (i == std::string::npos || f > 7 || r < 0) return false;
            put(int(i), r * 8 + f++);
        }
    }
    if (count(pieces(WHITE, KING)) != 1 || count(pieces(BLACK, KING)) != 1) return false;
    stm = s == "b";
    if (stm) key ^= z_stm;
    for (char ch : c) {
        const auto i = std::string("KQkq").find(ch);
        if (i != std::string::npos) castling |= 1 << i;
    }
    if (!(pieces(WHITE, KING) & bit(4))) castling &= ~(WK | WQ);
    if (!(pieces(BLACK, KING) & bit(60))) castling &= ~(BK | BQ);
    if (!(pieces(WHITE, ROOK) & bit(7))) castling &= ~WK;
    if (!(pieces(WHITE, ROOK) & bit(0))) castling &= ~WQ;
    if (!(pieces(BLACK, ROOK) & bit(63))) castling &= ~BK;
    if (!(pieces(BLACK, ROOK) & bit(56))) castling &= ~BQ;
    key ^= z_castle[castling];
    if (e.size() == 2 && e[0] >= 'a' && e[0] <= 'h' && (e[1] == '3' || e[1] == '6')) {
        const int sq = (e[1] - '1') * 8 + e[0] - 'a';
        if ((pawn_att[!stm][sq] & pieces(stm, PAWN)) && board[sq ^ 8] == (!stm) * 6 + PAWN) { ep = sq; key ^= z_ep[sq % 8]; }
    }
    halfmove = hm;
    game_ply = 2 * (fm - 1) + stm;
    update_checks();
    return true;
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int e = 0;
        for (int f = 0; f < 8; ++f) {
            const int pc = board[r * 8 + f];
            if (pc == NO_PIECE) { ++e; continue; }
            if (e) s += char('0' + e);
            e = 0; s += "PNBRQKpnbrqk"[pc];
        }
        if (e) s += char('0' + e);
        if (r) s += '/';
    }
    s += stm ? " b " : " w ";
    for (int i = 0; i < 4; ++i) if (castling >> i & 1) s += "KQkq"[i];
    if (!castling) s += '-';
    s += ' ';
    if (ep == NO_SQ) s += '-'; else { s += char('a' + ep % 8); s += char('1' + ep / 8); }
    return s + ' ' + std::to_string(halfmove) + ' ' + std::to_string(game_ply / 2 + 1);
}

std::string move_str(Move m) {
    if (m == NO_MOVE || m == NULL_MOVE) return "0000";
    std::string s{char('a' + from_sq(m) % 8), char('1' + from_sq(m) / 8), char('a' + to_sq(m) % 8), char('1' + to_sq(m) / 8)};
    if (is_promo(m)) s += " nbrq"[promo_type(m)];
    return s;
}

Move parse_move(const Position& p, const std::string& s) {
    MoveList l;
    p.generate(l, false);
    for (int i = 0; i < l.n; ++i) if (p.legal(l.m[i]) && move_str(l.m[i]) == s) return l.m[i];
    return NO_MOVE;
}

U64 perft(const Position& p, int depth) {
    MoveList l;
    p.generate(l, false);
    U64 n = 0;
    for (int i = 0; i < l.n; ++i) {
        if (!p.legal(l.m[i])) continue;
        if (depth <= 1) { ++n; continue; }
        Position q = p; Dirty d;
        q.make(l.m[i], d);
        n += perft(q, depth - 1);
    }
    return n;
}
