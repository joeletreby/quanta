// Every search setting the engine can tune by playing itself: name, value, low, high, tuning step.
#pragma once
#define QUANTA_SETTINGS(X) \
    X(rfp_mul, 75, 20, 150, 8) \
    X(razor_mul, 231, 100, 400, 25) \
    X(razor_add, 72, 0, 300, 25) \
    X(nmp_base, 3971, 2048, 6144, 300) \
    X(nmp_depth, 352, 150, 600, 40) \
    X(nmp_eval, 125, 80, 400, 25) \
    X(nmp_stat_mul, 20, 0, 40, 3) \
    X(nmp_stat_add, 60, 0, 300, 20) \
    X(pc_margin, 190, 80, 350, 20) \
    X(pc_improving, 55, 0, 120, 10) \
    X(lmp_base, 546, 100, 900, 60) \
    X(lmp_mul, 152, 40, 200, 10) \
    X(fut_add, 88, 0, 250, 15) \
    X(fut_mul, 81, 30, 160, 9) \
    X(hist_prune, 2807, 1000, 7000, 400) \
    X(see_quiet, 23, 5, 50, 4) \
    X(cfut_add, 174, 0, 450, 30) \
    X(cfut_mul, 207, 60, 350, 22) \
    X(see_cap, 91, 30, 180, 11) \
    X(sing_mul, 158, 50, 300, 18) \
    X(sing_double, 2, 0, 40, 4) \
    X(sing_triple, 110, 30, 200, 15) \
    X(lmr_q_base, 711, 200, 1600, 80) \
    X(lmr_q_div, 226, 150, 350, 12) \
    X(lmr_c_base, -46, -400, 800, 80) \
    X(lmr_c_div, 325, 200, 500, 20) \
    X(r_cut, 1294, 300, 3000, 170) \
    X(r_ttpv, 1028, 0, 2000, 130) \
    X(r_pv, 488, 0, 1800, 130) \
    X(r_worse, 568, 0, 1600, 110) \
    X(r_check, 1024, 0, 2000, 130) \
    X(r_ttcap, 700, 0, 1800, 130) \
    X(r_cutoffs, 547, 0, 1800, 130) \
    X(hist_q, 129, 40, 240, 12) \
    X(hist_c, 101, 30, 240, 12) \
    X(deeper, 26, 5, 120, 9) \
    X(shallower, 2, 0, 40, 4) \
    X(aspiration, 11, 5, 40, 3) \
    X(bonus_mul, 204, 60, 350, 20) \
    X(bonus_max, 1667, 600, 3500, 170) \
    X(malus_mul, 245, 60, 400, 24) \
    X(malus_max, 1507, 500, 3500, 170) \
    X(corr_pawn, 278, 60, 600, 32) \
    X(corr_np, 302, 60, 600, 32) \
    X(corr_cont, 131, 0, 400, 28) \
    X(qs_fut, 128, 40, 350, 20) \
    X(qs_see, -14, -50, 120, 14) \
    X(mat_base, 875, 500, 1100, 30) \
    X(mat_mul, 35, 0, 70, 5)

struct Settings {
#define X(name, value, low, high, step) int name = value;
    QUANTA_SETTINGS(X)
#undef X
};
