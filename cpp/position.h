// Board representation, attack tables, move generation and make-move.
#pragma once
#include <bit>
#include <cstdint>
#include <string>

using U64 = std::uint64_t;
using Move = std::uint16_t; // from | to << 6 | flag << 12

enum { WHITE, BLACK };
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_TYPE };
constexpr int NO_PIECE = 12; // pieces are colour * 6 + type
enum { QUIET, DOUBLE_PUSH, CASTLE_K, CASTLE_Q, CAPTURE, EN_PASSANT, PROMO = 8, PROMO_CAPTURE = 12 };
enum { WK = 1, WQ = 2, BK = 4, BQ = 8 };

constexpr Move NO_MOVE = 0, NULL_MOVE = 65;
constexpr int NO_SQ = 64, MAX_PLY = 128, MAX_MOVES = 256;

inline Move make_move(int from, int to, int flag) { return Move(from | to << 6 | flag << 12); }
inline int from_sq(Move m) { return m & 63; }
inline int to_sq(Move m) { return m >> 6 & 63; }
inline int flag_of(Move m) { return m >> 12; }
inline bool is_capture(Move m) { return m >> 14 & 1; }
inline bool is_promo(Move m) { return m >> 15; }
inline int promo_type(Move m) { return KNIGHT + (m >> 12 & 3); }
inline bool is_noisy(Move m) { return is_capture(m) || (is_promo(m) && promo_type(m) == QUEEN); }

inline U64 bit(int s) { return 1ULL << s; }
inline int lsb(U64 b) { return std::countr_zero(b); }
inline int pop(U64& b) { int s = lsb(b); b &= b - 1; return s; }
inline int count(U64 b) { return std::popcount(b); }

struct MoveList {
    Move m[MAX_MOVES];
    int score[MAX_MOVES];
    int n = 0;
    void add(int f, int t, int fl) { m[n++] = make_move(f, t, fl); }
};

// Board changes made by one move, consumed by the network's incremental update.
struct Dirty {
    std::uint8_t add_pc[2], add_sq[2], sub_pc[2], sub_sq[2];
    int na = 0, ns = 0;
};

struct Position {
    U64 by_type[6], by_color[2];
    std::uint8_t board[64];
    U64 key, pawn_key, non_pawn_key[2], checkers, pinned;
    int stm, castling, ep, halfmove, game_ply;
    mutable U64 thr[2];      // squares attacked by each side, worked out on first use
    mutable bool thr_known;

    U64 occ() const { return by_color[0] | by_color[1]; }
    U64 pieces(int c, int t) const { return by_color[c] & by_type[t]; }
    int king(int c) const { return lsb(pieces(c, KING)); }
    bool has_pieces(int c) const {
        return by_color[c] & ~(by_type[PAWN] | by_type[KING]);
    }
    int captured_type(Move m) const {
        return flag_of(m) == EN_PASSANT ? PAWN : is_capture(m) ? board[to_sq(m)] % 6 : NO_TYPE;
    }

    bool set_fen(const std::string& fen);
    std::string fen() const;
    void make(Move m, Dirty& d);
    void make_null();
    bool legal(Move m) const;                  // for pseudo-legal moves from generate()
    void generate(MoveList& l, bool noisy_only) const;
    U64 attackers(int s, U64 occ) const;
    U64 threats(int c) const {                 // every square attacked by colour c
        if (!thr_known) { thr[0] = find_threats(0); thr[1] = find_threats(1); thr_known = true; }
        return thr[c];
    }
    bool see(Move m, int threshold) const;     // does the exchange win at least threshold?
    bool gives_check_after() const { return checkers; }
    bool insufficient_material() const;

private:
    U64 find_threats(int c) const;
    void put(int pc, int s);
    void remove(int s);
    void update_checks();
};

void init_attacks();
U64 bishop_attacks(int s, U64 occ);
U64 rook_attacks(int s, U64 occ);
extern U64 knight_att[64], king_att[64], pawn_att[2][64];

std::string move_str(Move m);
Move parse_move(const Position& p, const std::string& s);
U64 perft(const Position& p, int depth);
extern const char* START_FEN;
