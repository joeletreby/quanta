# Quanta

A chess engine written twice, in C++ and in Rust, with a neural network that learned only from its own games.

Both versions search exactly the same positions. An automatic test checks that their node counts match, so they are one engine in two languages.

## Strength

**About 3,180 Elo, give or take 30,** on Stockfish 17's own strength setting (`UCI_Elo`), one thread each. Version 2.1's matches:

| Opponent | Games | Quanta won | Drew | Lost | Difference |
| --- | --- | --- | --- | --- | --- |
| Quanta 2.0 | 640 | 211 | 312 | 117 | +51 ± 19 |
| Stockfish 17 limited to 3190, its highest limit | 520 | 208 | 95 | 217 | -6 ± 28 |

Version 2.0's matches, not yet repeated:

| Opponent | Games | Quanta won | Drew | Lost | Difference |
| --- | --- | --- | --- | --- | --- |
| Quanta 1.0 | 240 | 152 | 67 | 21 | +213 ± 40 |
| Stockfish 17 with a tenth of Quanta's positions a move | 204 | 101 | 35 | 68 | +57 ± 41 |
| Stockfish 17, full strength | 100 | 1 | 12 | 87 | far behind |

Except for the row with a tenth of the positions, these were fast games of one to three seconds plus a small increment. This is an estimate, not an official rating.

## How it learned

The first version knew only piece values and a mild pull to the centre. It played itself, a small network learned from those games, and the stronger engine played the next round. No human games and no other engine's evaluations were used. Seven rounds gave about 50 million positions in roughly six hours on two CPU cores.

Version 2 came from asking why version 1 stopped improving. It was memorising its games: training longer made it weaker. Three changes fixed that.

1. **Learning from the next few moves.** Every position in a game shares one result, so the result is easy to memorise. Now each target mixes in how the engine's own view changes over the following moves, a form of temporal-difference learning.
2. **Seeing attacks, with shared knowledge.** Inputs say whether each piece is attacked and defended, a small cousin of Stockfish 18's threat inputs. Copied directly, this overfitted. So each input's weights are a sum of broader parts, such as the piece's rank, file and attack state, and rare cases borrow from common ones.
3. **Tuning itself.** The engine plays thousands of tiny matches against slightly changed copies of itself and moves 49 search settings toward whatever wins (SPSA).

Version 2.1 added another round of games and a wider network: 384 units a side, not 256.

[RESEARCH.md](RESEARCH.md) lists the experiments, including the ones that failed.

## What is inside

- **Board:** bitboards with magic lookups, checked against six standard move-count tests.
- **Search:** principal variation search with a shared hash table, null-move pruning, late move reductions, singular extensions, ProbCut, static exchange evaluation, several move histories and evaluation correction. It can use several threads.
- **Evaluation:** a (3,072 → 384) × 2 → 8-bucket network, stored as integers and updated by the difference between two boards.
- **Trainer:** a small CPU trainer in C++, with no machine learning library.

## Run it

Needs a C++20 compiler and Rust 1.89 or later.

```
make                # builds quanta-cpp and quanta-rust
make test
./quanta-cpp        # speaks UCI: load it in a chess app such as Cute Chess or En Croissant
```

`make` tunes the build for your own processor. To share a build with other recent Intel or AMD machines, use `make ARCH=x86-64-v3`.

Train a new network:

```
make train
./quanta-cpp datagen 2 3600 games.bin 1000 1     # threads, seconds, file, positions per move, seed
./train net/quanta.nnue 7 0.001 0.6 0.05 100 games.bin   # output, passes, learning rate, look-ahead, result weight, decay
./quanta-cpp tune 2 3600 3500 16000 tuned.txt     # threads, seconds, positions a move, planned pairs, progress file
```

## Limits

- The network is small and saw about 48 million positions. Leading engines train on billions, and that is most of the gap.
- Settings were tuned on very short games, which may not suit long ones. Leading engines test each change over tens of thousands of games.
- It has no endgame tablebases and does not play Chess960.
- The Rust version currently searches fewer positions per second than the C++ one, so C++ is stronger at fast time controls.
- Zugzwang, where any move makes things worse, can take it a long time to see.

## Credits

The ideas come from the chess programming community, above all the [Chess Programming Wiki](https://www.chessprogramming.org) and open-source engines such as Stockfish. The code is original.

Built with Claude as a coding assistant.
