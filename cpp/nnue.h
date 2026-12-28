// Neural-network evaluation: (3072 -> HIDDEN) x 2 -> 8 output buckets, squared clipped ReLU.
// Inputs are piece, square and whether the piece is attacked and defended.
// Each side sees the board from its own point of view, mirrored so its king is on files a-d.
#pragma once
#include "position.h"
#include <string>

#ifndef HIDDEN_SIZE
#define HIDDEN_SIZE 384
#endif
#ifndef THREATS
#define THREATS 1
#endif

namespace nnue {
constexpr int HIDDEN = HIDDEN_SIZE, STATES = THREATS ? 4 : 1, INPUTS = 768 * STATES, BUCKETS = 8, QA = 255, QB = 64, SCALE = 400;

struct alignas(64) Row { std::int16_t v[HIDDEN]; };
struct Net {
    Row in_w[INPUTS], in_b, out_w[BUCKETS][2];
    std::int16_t out_b[BUCKETS];
};

struct Changes;

// Holds one accumulator per ply. An evaluation updates the nearest earlier one by the difference
// between the two boards, so positions that are never evaluated cost almost nothing.
class Stack {
public:
    const Net* net = nullptr;
    void reset(const Position& p);
    void push(const Position& after) { ++top_; set_mirror(after); }
    void push_null() { ++top_; e_[top_].mirror[0] = e_[top_ - 1].mirror[0]; e_[top_].mirror[1] = e_[top_ - 1].mirror[1]; e_[top_].ready[0] = e_[top_].ready[1] = false; }
    void pop() { --top_; }
    int evaluate(const Position& p); // from the side to move, in centipawns

private:
    using Sets = U64[STATES][12]; // which squares hold each input
    struct Entry { Row acc[2]; Sets sets; bool ready[2], mirror[2]; };
    struct Cache { Row acc; Sets sets; };
    void set_mirror(const Position& p) {
        for (int s : {WHITE, BLACK}) { e_[top_].mirror[s] = p.king(s) % 8 > 3; e_[top_].ready[s] = false; }
    }
    void update(int side, bool mirror, const Row& from, const Changes& c, Row& to) const;
    Entry e_[MAX_PLY + 8];
    Cache cache_[2][2];
    int top_ = 0;
};

const Net* embedded(); // null when built without a network
const Net* load_file(const std::string& path); // null on failure; the caller keeps it for good
} // namespace nnue
