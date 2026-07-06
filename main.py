"""Pure-Python single-file port of the "blupig" Gomoku/Renju engine.

Source:  github.com/yunzhu-li/blupig-gomoku  (C++)
Author:  Yunzhu Li  (GPLv3)
Algorithm: heuristic negamax alpha-beta search with threat/shape pattern
           evaluation (the "measured length / block_count / space_count"
           per-direction line measurement mapped to a preset pattern->score
           table). Faithful re-implementation of:
             - src/ai/eval.cc     (measureDirection / evalADM / matchPattern,
                                    the full preset pattern + score + skip tables)
             - src/ai/negamax.cc  (searchMovesOrdered move ordering, the
                                    block-opponent candidate injection, preset
                                    search breadth, score-decay negamax, the
                                    root "block threatening move" fallback)
             - src/ai/utils.cc    (remoteCell / getCell / setCell)
             - src/ai/ai_controller.cc (top-level generateMove flow)

Faithful:
  * The evaluation is a 1:1 port: same 4-direction measurement (consecutive &
    non-consecutive passes, single-gap allowance, >=5 capping), the same
    evalADM length bonus + pattern-skip-by-max-length optimisation, the same
    11 preset patterns / scores {10000,700,700,700,700,500,500,300,50,20,9}
    and the 300-point "threatening" short-circuit.
  * The search is a faithful port of heuristicNegamax: ordered candidate
    generation limited to non-remote cells near existing stones, opponent
    threat blocking injected into candidates, preset search breadth table
    {17,7,5,3,3}, the `actual_score = heuristic - decayed(child)` negamax
    recursion with 0.95 score decay, alpha-beta pruning, and the root-level
    "block the threatening move" fallback.

REDUCTIONS / DROPPED (vs. original, for pure-Python speed & the arena contract):
  * Search DEPTH capped. blupig defaults to depth 6 / iterative deepening up to
    16. Here we iterative-deepen from depth 2 and only go deeper (up to depth 4)
    while a ~0.8s wall-clock budget remains; in practice this operates at
    depth 2-3 on a full 15x15 board. This is the main strength reduction.
  * Dropped ALL perf tricks: Zobrist hashing / transposition tables, bitboards,
    multithreading, the C++ iterative-deepening time model (replaced by a simple
    wall-clock deadline), and all CLI / gomocup / HTTP / GUI protocol code.
  * A fast, eval-independent win-now / block-immediate-win pre-check runs first
    (blupig relies on the search for this; we add it as a tactical safety net so
    a shallow search never misses a 5-in-a-row or an opponent's completing move).

Entry point: get_move(board, color) -> (row, col). Never raises.
"""

import time

SIZE = 15
WINNING_SCORE = 10000
THREATENING_SCORE = 300
SCORE_DECAY = 0.95
PRESET_BREADTH = [17, 7, 5, 3, 3]

# Time / depth budget for the reduced search.
TIME_BUDGET = 0.60          # hard wall-clock ceiling per move (seconds)
GO_DEEPER_BEFORE = 0.22     # only start a deeper iteration if under this
MAX_DEPTH = 4

# Directions used for line measurement / win detection.
_MEASURE_DIRS = ((0, 1), (1, 1), (1, 0), (1, -1))
_ALL_DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))

# Preset pattern -> score table (faithful port of generatePresetPatterns()).
# Each pattern is a list of up to 2 sub-patterns; a sub-pattern is
# (min_occurrence, length, block_count, space_count).  block/space of -1 == wildcard.
_PATTERNS = [
    [(1, 5, 0, 0)],                     # 10000  five in a row
    [(1, 4, 0, 0)],                     #   700  open four
    [(2, 4, 1, 0)],                     #   700  two simple fours
    [(2, 4, -1, 1)],                    #   700  two gapped fours
    [(1, 4, 1, 0), (1, 4, -1, 1)],      #   700  four + gapped four
    [(1, 4, 1, 0), (1, 3, 0, -1)],      #   500  four + open three
    [(1, 4, -1, 1), (1, 3, 0, -1)],     #   500  gapped four + open three
    [(2, 3, 0, -1)],                    #   300  two open threes
    [(3, 2, 0, -1)],                    #    50  three twos
    [(1, 3, 0, -1)],                    #    20  one open three
    [(1, 2, 0, -1)],                    #     9  one two
]
_SCORES = [10000, 700, 700, 700, 700, 500, 500, 300, 50, 20, 9]
# preset_patterns_skip indexed by max measured length (0..5).
_SKIP = [11, 11, 10, 7, 1, 0]
_NUM_PATTERNS = len(_PATTERNS)


class _Move:
    __slots__ = ("r", "c", "heuristic_val", "actual_score")

    def __init__(self, r, c, val):
        self.r = r
        self.c = c
        self.heuristic_val = val
        self.actual_score = 0


class _Timeout(Exception):
    pass


def _get_cell(gs, r, c):
    if r < 0 or r >= SIZE or c < 0 or c >= SIZE:
        return -1
    return gs[SIZE * r + c]


# ---------------------------------------------------------------------------
# Evaluation (port of src/ai/eval.cc)
# ---------------------------------------------------------------------------

def _measure_direction(gs, r, c, dr, dc, player, consecutive):
    """Port of RenjuAIEval::measureDirection. Returns (length, block_count, space_count)."""
    length = 1
    block_count = 2
    space_count = 0
    space_allowance = 0 if consecutive else 1

    cr, cc = r, c
    reversed_flag = False
    while True:
        while True:
            cr += dr
            cc += dc
            if cr < 0 or cr >= SIZE or cc < 0 or cc >= SIZE:
                break
            cell = gs[SIZE * cr + cc]
            if cell == 0:
                if space_allowance > 0 and _get_cell(gs, cr + dr, cc + dc) == player:
                    space_allowance -= 1
                    space_count += 1
                    continue
                else:
                    block_count -= 1
                    break
            if cell != player:
                break
            length += 1
        if reversed_flag:
            break
        cr, cc = r, c
        dr, dc = -dr, -dc
        reversed_flag = True

    # >=5 in a row is equivalent to 5.
    if length >= 5:
        if space_count == 0:
            length = 5
            block_count = 0
        else:
            length = 4
            block_count = 1
    return (length, block_count, space_count)


def _measure_all_directions(gs, r, c, player, consecutive):
    return [_measure_direction(gs, r, c, dr, dc, player, consecutive)
            for dr, dc in _MEASURE_DIRS]


def _match_pattern(adm, pattern):
    """Port of RenjuAIEval::matchPattern. adm is a list of 4 (len,block,space)."""
    match_count = None
    for (min_occ, p_len, p_block, p_space) in pattern:
        if p_len == 0:
            break
        spm = 0
        for (dm_len, dm_block, dm_space) in adm:
            if (dm_len == p_len and
                    (p_block == -1 or dm_block == p_block) and
                    (p_space == -1 or dm_space == p_space)):
                spm += 1
        spm //= min_occ
        if match_count is None or spm < match_count:
            match_count = spm
    return match_count if match_count is not None else 0


def _eval_adm(adm):
    """Port of RenjuAIEval::evalADM."""
    score = 0
    max_measured_len = 0
    for (dm_len, _b, _s) in adm:
        if dm_len > max_measured_len:
            max_measured_len = dm_len
        score += dm_len - 1

    start = _SKIP[max_measured_len] if max_measured_len < len(_SKIP) else 0
    for i in range(start, _NUM_PATTERNS):
        score += _match_pattern(adm, _PATTERNS[i]) * _SCORES[i]
        if score >= THREATENING_SCORE:
            break
    return score


def _eval_move(gs, r, c, player):
    """Port of RenjuAIEval::evalMove. Score of `player` playing at (r,c)."""
    max_score = 0
    for consecutive in (False, True):
        adm = _measure_all_directions(gs, r, c, player, consecutive)
        score = _eval_adm(adm)
        if score > max_score:
            max_score = score
    return max_score


# ---------------------------------------------------------------------------
# Move ordering / candidates (port of src/ai/utils.cc + negamax.cc)
# ---------------------------------------------------------------------------

def _remote_cell(gs, r, c):
    """True if no stone within Chebyshev distance 2 (port of remoteCell)."""
    for i in range(r - 2, r + 3):
        if i < 0 or i >= SIZE:
            continue
        base = SIZE * i
        for j in range(c - 2, c + 3):
            if j < 0 or j >= SIZE:
                continue
            if gs[base + j] > 0:
                return False
    return True


def _search_moves_ordered(gs, player):
    """Port of RenjuAINegamax::searchMovesOrdered. Sorted desc by heuristic."""
    min_r = min_c = SIZE
    max_r = max_c = -1
    for r in range(SIZE):
        base = SIZE * r
        for c in range(SIZE):
            if gs[base + c] != 0:
                if r < min_r:
                    min_r = r
                if c < min_c:
                    min_c = c
                if r > max_r:
                    max_r = r
                if c > max_c:
                    max_c = c

    if max_r < 0:  # no stones on board
        return []

    if min_r - 2 < 0:
        min_r = 2
    if min_c - 2 < 0:
        min_c = 2
    if max_r + 2 >= SIZE:
        max_r = SIZE - 3
    if max_c + 2 >= SIZE:
        max_c = SIZE - 3

    moves = []
    for r in range(min_r - 2, max_r + 3):
        base = SIZE * r
        for c in range(min_c - 2, max_c + 3):
            if gs[base + c] != 0:
                continue
            if _remote_cell(gs, r, c):
                continue
            moves.append(_Move(r, c, _eval_move(gs, r, c, player)))

    moves.sort(key=lambda m: m.heuristic_val, reverse=True)
    return moves


# ---------------------------------------------------------------------------
# Negamax search (port of RenjuAINegamax::heuristicNegamax)
# ---------------------------------------------------------------------------

def _negamax(gs, player, initial_depth, depth, alpha, beta, deadline):
    if time.time() > deadline:
        raise _Timeout()

    opponent = 1 if player == 2 else 2

    moves_player = _search_moves_ordered(gs, player)
    moves_opponent = _search_moves_ordered(gs, opponent)

    if len(moves_player) == 0:
        return 0, -1, -1

    # Single move or an immediate winning move -> take it.
    if len(moves_player) == 1 or moves_player[0].heuristic_val >= WINNING_SCORE:
        m = moves_player[0]
        return m.heuristic_val, m.r, m.c

    candidate_moves = []
    block_opponent = False
    if moves_opponent and moves_opponent[0].heuristic_val >= THREATENING_SCORE:
        block_opponent = True
        for i in range(min(len(moves_opponent), 2)):
            mo = moves_opponent[i]
            candidate_moves.append(_Move(mo.r, mo.c, _eval_move(gs, mo.r, mo.c, player)))

    breadth_idx = (initial_depth >> 1) - ((depth + 1) >> 1)
    if breadth_idx > 4:
        breadth = PRESET_BREADTH[4]
    elif breadth_idx < 0:
        breadth = PRESET_BREADTH[0]
    else:
        breadth = PRESET_BREADTH[breadth_idx]

    for i in range(min(len(moves_player), breadth)):
        candidate_moves.append(moves_player[i])

    max_score = -(10 ** 9)
    best_r = best_c = -1

    for move in candidate_moves:
        gs[SIZE * move.r + move.c] = player

        score = 0
        if depth > 1:
            score, _, _ = _negamax(gs, opponent, initial_depth, depth - 1,
                                   -beta, -alpha + move.heuristic_val, deadline)

        if score >= 2:
            score = int(score * SCORE_DECAY)

        move.actual_score = move.heuristic_val - score

        gs[SIZE * move.r + move.c] = 0

        if move.actual_score > max_score:
            max_score = move.actual_score
            best_r, best_c = move.r, move.c

        max_score_decayed = max_score
        if max_score >= 2:
            max_score_decayed = int(max_score_decayed * SCORE_DECAY)
        if max_score > alpha:
            alpha = max_score
        if max_score_decayed >= beta:
            break

    # Root-level "block the threatening move" fallback.
    if depth == initial_depth and block_opponent and max_score < 0:
        blocking = candidate_moves[0]
        b_score = blocking.actual_score
        if b_score == 0:
            b_score = 1
        if (max_score - b_score) / float(abs(b_score)) < 0.2:
            best_r, best_c = blocking.r, blocking.c
            max_score = blocking.actual_score

    return max_score, best_r, best_c


# ---------------------------------------------------------------------------
# Tactical safety net (win-now / block) and fallbacks
# ---------------------------------------------------------------------------

def _makes_five(gs, r, c, stone):
    """Would placing `stone` at (r,c) make >=5 in a row?"""
    for dr, dc in _ALL_DIRS:
        n = 1
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while 0 <= rr < SIZE and 0 <= cc < SIZE and gs[SIZE * rr + cc] == stone:
                n += 1
                rr += dr * sgn
                cc += dc * sgn
        if n >= 5:
            return True
    return False


def _empty_cells(gs):
    return [(r, c) for r in range(SIZE) for c in range(SIZE) if gs[SIZE * r + c] == 0]


def _tactical_move(gs, me, opp):
    """Immediate win, else immediate block. Returns (r,c) or None."""
    empties = _empty_cells(gs)
    for r, c in empties:
        if _makes_five(gs, r, c, me):
            return (r, c)
    for r, c in empties:
        if _makes_five(gs, r, c, opp):
            return (r, c)
    return None


def _search(gs, player, deadline):
    """Iterative deepening within the wall-clock budget. Returns (r,c) or None."""
    start = time.time()
    best = None
    depth = 2
    while depth <= MAX_DEPTH:
        try:
            _s, r, c = _negamax(gs, player, depth, depth,
                                -(10 ** 9), 10 ** 9, deadline)
        except _Timeout:
            break
        if r >= 0 and c >= 0:
            best = (r, c)
        if time.time() - start > GO_DEEPER_BEFORE:
            break
        depth += 1
    return best


def get_move(board, color):
    """Arena entry point. Returns (row, col) of an empty cell. Never raises."""
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1

        # Flatten board to a mutable 1-D game state.
        gs = [0] * (SIZE * SIZE)
        stone_count = 0
        for r in range(SIZE):
            row = board[r]
            base = SIZE * r
            for c in range(SIZE):
                v = row[c]
                gs[base + c] = v
                if v != 0:
                    stone_count += 1

        # Empty board -> center.
        if stone_count == 0:
            return (SIZE // 2, SIZE // 2)

        # 1/2: tactical safety net (win now, then block opponent's win).
        tac = _tactical_move(gs, me, opp)
        if tac is not None:
            return tac

        # 3: heuristic negamax search.
        deadline = time.time() + TIME_BUDGET
        move = _search(gs, me, deadline)
        if move is not None and gs[SIZE * move[0] + move[1]] == 0:
            return move

        # Fallback A: best single-move heuristic near stones.
        ordered = _search_moves_ordered(gs, me)
        if ordered:
            return (ordered[0].r, ordered[0].c)

        # Fallback B: any empty cell.
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] == 0:
                    return (r, c)
        return (SIZE // 2, SIZE // 2)
    except Exception:
        # Last-resort safe legal move; never raise.
        try:
            for r in range(SIZE):
                for c in range(SIZE):
                    if board[r][c] == 0:
                        return (r, c)
        except Exception:
            pass
        return (SIZE // 2, SIZE // 2)
