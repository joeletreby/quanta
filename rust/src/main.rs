//! UCI front end for Quanta, the Rust version.
mod nnue;
mod position;
mod search;
mod settings;

use position::{move_str, perft, Position, START_FEN};
use search::{Engine, Limits};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, TryRecvError};

const POSITIONS: [(&str, u32, u64); 6] = [
    (START_FEN, 5, 4865609),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551),
];

/// Total nodes for a fixed-depth search of the test positions. Must equal the C++ version's.
fn bench(depth: i32) -> (u64, f64) {
    let mut e = Engine::new(16, 1);
    e.shared.silent = true;
    let start = std::time::Instant::now();
    let mut nodes = 0;
    for (fen, _, _) in POSITIONS {
        let p = Position::from_fen(fen).expect("valid test position");
        e.new_game();
        e.prepare(&p, Limits { depth, ..Default::default() });
        e.go(&p, &[p.key]);
        nodes += e.shared.total_nodes();
    }
    (nodes, start.elapsed().as_secs_f64())
}

/// Runs one search while watching for `stop`. Returns any other command that arrived meanwhile.
fn run_search(e: &mut Engine, p: &Position, keys: &[u64], rx: &Receiver<String>) -> Option<String> {
    let stop = e.shared.stop.clone();
    let done = AtomicBool::new(false);
    let done = &done;
    std::thread::scope(|s| {
        let search = std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(s, move || {
            let m = e.go(p, keys);
            println!("bestmove {}", move_str(m));
            done.store(true, Relaxed);
        });
        search.expect("spawn");
        let halt = || stop.store(true, Relaxed);
        while !done.load(Relaxed) {
            match rx.try_recv() {
                Ok(c) if c.trim() == "isready" => println!("readyok"),
                Ok(c) if c.trim() == "stop" => halt(),
                Ok(c) => { halt(); return Some(c); }
                Err(TryRecvError::Disconnected) => { halt(); return Some("quit".into()); }
                Err(TryRecvError::Empty) => std::thread::sleep(std::time::Duration::from_micros(200)),
            }
        }
        None
    })
}

fn uci() {
    let (tx, rx) = channel();
    std::thread::spawn(move || for line in std::io::stdin().lock().lines().map_while(Result::ok) { if tx.send(line).is_err() { break } });
    let mut e = Engine::new(16, 1);
    let mut p = Position::from_fen(START_FEN).expect("valid");
    let mut keys = vec![p.key];
    let mut pending = None;
    while let Some(line) = pending.take().or_else(|| rx.recv().ok()) {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("uci") => println!(
                "id name Quanta 2.1 (Rust)\nid author Youssef Eletreby\noption name Hash type spin default 16 min 1 max 65536\n\
                 option name Threads type spin default 1 min 1 max 256\noption name Move Overhead type spin default 20 min 0 max 5000\nuciok"
            ),
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => e.new_game(),
            Some("setoption") => {
                let words: Vec<&str> = it.collect();
                if let Some(v) = words.iter().position(|&w| w == "value") {
                    if let Some(n) = words.get(v + 1).and_then(|x| x.parse::<usize>().ok()) {
                        match words[1.min(v)..v].join(" ").as_str() {
                            "Hash" => e.set_hash(n),
                            "Threads" => e.set_threads(n),
                            "Move Overhead" => e.shared.overhead = n as i64,
                            _ => {}
                        }
                    }
                }
            }
            Some("position") => {
                let words: Vec<&str> = it.collect();
                let split = words.iter().position(|&w| w == "moves").unwrap_or(words.len());
                let fen = if words.first() == Some(&"startpos") { START_FEN.to_string() } else { words[1.min(split)..split].join(" ") };
                match Position::from_fen(&fen) {
                    Some(q) => p = q,
                    None => { println!("info string bad position"); continue; }
                }
                keys = vec![p.key];
                for w in words.iter().skip(split + 1) {
                    let Some(m) = p.parse_move(w) else { break };
                    p.make(m);
                    keys.push(p.key);
                }
            }
            Some("go") => {
                let mut l = Limits::default();
                while let Some(w) = it.next() {
                    if w == "infinite" { continue }
                    let v: i64 = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
                    match w {
                        "depth" => l.depth = v as i32,
                        "nodes" => l.nodes = v as u64,
                        "movetime" => l.movetime = v,
                        "wtime" => l.time[0] = v,
                        "btime" => l.time[1] = v,
                        "winc" => l.inc[0] = v,
                        "binc" => l.inc[1] = v,
                        "movestogo" => l.movestogo = v,
                        _ => {}
                    }
                }
                e.prepare(&p, l);
                pending = run_search(&mut e, &p, &keys, &rx);
            }
            Some("quit") => break,
            _ => {}
        }
    }
}

fn main() {
    position::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            let depth = args.get(2).and_then(|d| d.parse().ok()).unwrap_or(12);
            let (n, secs) = std::thread::Builder::new().stack_size(32 << 20).spawn(move || bench(depth)).expect("spawn").join().expect("bench");
            println!("{n} nodes {:.0} nps", n as f64 / secs);
        }
        Some("perft") => POSITIONS.iter().for_each(|&(fen, d, want)| {
            let n = perft(&Position::from_fen(fen).expect("valid"), d);
            println!("{} {n}", if n == want { "ok " } else { "BAD" });
        }),
        _ => uci(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_generation_is_exact() {
        position::init();
        for (fen, depth, want) in POSITIONS {
            assert_eq!(perft(&Position::from_fen(fen).unwrap(), depth), want, "{fen}");
        }
    }

    #[test]
    fn incremental_network_matches_a_fresh_one() {
        fn walk(p: &mut Position, st: &mut nnue::Stack, fresh: &mut nnue::Stack, depth: u32) {
            fresh.reset(p);
            assert_eq!(st.evaluate(p), fresh.evaluate(p));
            if depth == 0 { return }
            for m in p.legal_moves() {
                let mut q = *p;
                q.make(m);
                st.push(&q);
                walk(&mut q, st, fresh, depth - 1);
                st.pop();
            }
        }
        position::init();
        for (fen, _, _) in POSITIONS {
            let mut p = Position::from_fen(fen).unwrap();
            let mut st = nnue::Stack::new();
            st.reset(&p);
            walk(&mut p, &mut st, &mut nnue::Stack::new(), 2);
        }
    }

    #[test]
    fn settings_match_the_cpp_version() {
        let (h, r) = (include_str!("../../cpp/settings.h"), include_str!("settings.rs"));
        let mut n = 0;
        for l in h.lines().filter_map(|l| l.trim().strip_prefix("X(")) {
            let mut f = l.split(',').map(str::trim);
            let (name, value) = (f.next().unwrap().to_uppercase(), f.next().unwrap());
            assert!(r.contains(&format!("pub const {name}: i32 = {value};")), "{name}");
            n += 1;
        }
        assert!(n > 40);
    }

    #[test]
    fn finds_forced_mates() {
        position::init();
        let body = || {
            for (fen, want) in [("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"), ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", "f6a6")] {
                let p = Position::from_fen(fen).unwrap();
                let mut e = Engine::new(8, 1);
                e.shared.silent = true;
                e.prepare(&p, Limits { depth: 14, ..Default::default() });
                assert_eq!(move_str(e.go(&p, &[p.key])), want);
                assert!(e.workers[0].score >= search::MATE_BOUND);
            }
        };
        std::thread::Builder::new().stack_size(32 << 20).spawn(body).unwrap().join().unwrap();
    }
}
