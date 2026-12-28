# Research log

The experiments behind versions 2.0 and 2.1. Unless marked otherwise, matches used 5,000 positions a move, so they measure judgement and not speed. The ± is a 95% range.

## The question

Why did version 1 stop improving? Its error on games it had not seen stopped falling after 4 passes over the data, while its error on training games kept falling. It was memorising.

## Learning

| Idea | Compared with | Result | Kept |
| --- | --- | --- | --- |
| Attack-aware inputs, copied directly | plain inputs | worse on unseen games | No |
| Sharing weights between related inputs | version 1 | +22 ± 21 | Yes |
| The same, plus attack-aware inputs | version 1 | +42 ± 21 | Yes |
| Attack-aware, with look-ahead targets at 0.9 | version 1 | +94 ± 23 | Yes |
| Look-ahead at 0.97 | version 1 | +37 ± 21, though best at predicting results | No |
| Adding round 3's games, look-ahead 0.8 | the +94 network | +81 ± 24 | Yes |
| Training for 14 passes, not 6 | 6 passes | -31 ± 22 | No |
| Adding 11 million cheaper positions, at 450 a move | the network above | +20 ± 17 | Yes |
| Using all rounds but the first | same | +59 ± 18 | Yes |
| Look-ahead 0.6 with 5% of the game result | same | +67 ± 18 | Yes |
| 10 million more positions from the tuned engine | the tuned engine | +39 ± 21 | Yes |
| 9.8 million more positions from version 2.0 | version 2.0 | +40 ± 18 | Yes |
| The same, with a higher final learning rate and averaged weights | version 2.0 | +29 ± 19, no better than without | No |
| 384 units a side, not 256 | the +40 network | +32 ± 19 | Yes |
| Both kept changes, on the clock over 640 games | version 2.0 | +51 ± 19 | Yes, version 2.1 |

Lesson: the network that best predicted game results was not the one that played best. Only matches settled it.

What pointed to a wider network: with 48 million positions, the 256-unit network's error was 0.00284 on training games and 0.00298 on unseen ones. The gap had almost closed, so it was no longer memorising and had room to grow.

## Search

| Idea | Result | Kept |
| --- | --- | --- |
| Self-tuning 49 settings over about 24,000 games | +35 ± 28 on the clock | Yes |

## Speed

Attack-aware inputs first cut the search speed by about 40%. Updating from the difference between two boards, once for both sides, won part of it back. The network is worth much more than the speed it costs: +145 ± 33 on the clock at that stage.

## Next ideas, most promising first

1. More games. Every extra round has helped, so the engine is still short of data.
2. 512 units a side. The step to 384 paid off at 48 million positions, sooner than expected.
3. Inputs for which piece attacks which, instead of only "attacked".
4. Tuning again at longer thinking times.
5. A second small network that suggests which moves to search first, trained on the moves self-play chose.
6. Speeding up the Rust version, which searches about 30% fewer positions a second than the C++ one.
