"""Gomoku bot ported from Blackstone (github.com/haslam22/blackstone).

Author: Sam Haslam ("Blackstone"), a strong Java Gomoku/Renju engine.
Algorithm ported: the Negamax player with alpha-beta pruning, threat-space
move ordering, and the Carbon-derived shape/threat evaluation function.

Faithful pieces (from src/main/java/haslam/blackstone/players/negamax/):
  * Evaluator.java  -> _score_direction / _evaluate_field / _evaluate_state.
    The SCORES table {19,15,11,7,3} indexed by the number of empty squares in
    each length-5 window is reproduced exactly, as is the "sum my stones minus
    opponent stones" board scoring and the +/-(10000+depth) terminal scores.
  * ThreatUtils.java + ThreatPattern.java -> _match_pattern / _get_threat_moves
    / _get_threat_responses. The exact FOURS, THREES and REFUTATION patterns
    and their offensive/defensive squares are reproduced, along with the
    response priority (my fours > opp fours > my threes+opp refutations >
    opp threes+my refutations).
  * NegamaxPlayer.java -> _negamax / _search. Negamax + alpha-beta, move
    generation restricted to empty cells with a stone within distance 2
    (State.hasAdjacent), evaluation-scored move ordering, and iterative
    deepening.

Simplifications / reductions vs the Java source (all for a pure-Python,
stateless, well-under-1s single-file bot):
  * DROPPED Zobrist hashing and any transposition table (State.zobrist*).
  * DROPPED the incremental Field/directions 4D cache: evaluation is
    recomputed from the plain board each node (State.generateDirections gone;
    directions are walked on the fly with out-of-bounds treated as 3).
  * DROPPED all GUI / piskvork protocol / threading / move-stack state; every
    call recomputes from the given board (no cross-turn state).
  * Depth cap reduced from the source's iterativeDeepening(2, 8) to a
    wall-clock-bounded iterative deepening up to depth _MAX_DEPTH, and per-node
    branching is capped at _WIDTH candidates for speed (the source is
    unbounded). A fast win-now / block fallback and a full try/except guard
    guarantee we never raise (a crash forfeits the game).
"""

import time

SIZE = 15
_DIRS = [(1, 1), (1, -1), (1, 0), (0, 1)]  # TL-BR diag, TR-BL diag, vert, horiz
_SCORES = [19, 15, 11, 7, 3]  # indexed by number of empty squares in a window
_INF = 10 ** 9
_WIN = 10000

# Search limits (pure-Python budget; source used depth 2..8, unbounded width).
_MAX_DEPTH = 6
_WIDTH = 16
_TIME_LIMIT = 0.45  # seconds of wall-clock per get_move call


# --- Threat patterns (from ThreatUtils static initialiser) -----------------
# Each entry: (pattern for player 1, offensive/defensive square offsets).
_THREES = [
    ([0, 1, 1, 1, 0, 0], [0, 4, 5]),
    ([0, 0, 1, 1, 1, 0], [0, 1, 5]),
    ([0, 1, 0, 1, 1, 0], [0, 2, 5]),
    ([0, 1, 1, 0, 1, 0], [0, 3, 5]),
]
_FOURS = [
    ([1, 1, 1, 1, 0], [4]),
    ([1, 1, 1, 0, 1], [3]),
    ([1, 1, 0, 1, 1], [2]),
    ([1, 0, 1, 1, 1], [1]),
    ([0, 1, 1, 1, 1], [0]),
]
_REFUTATIONS = [
    ([1, 1, 1, 0, 0], [3, 4]),
    ([1, 1, 0, 0, 1], [2, 3]),
    ([1, 0, 0, 1, 1], [1, 2]),
    ([0, 0, 1, 1, 1], [0, 1]),
]


def _stones(color):
    me = 1 if color == "black" else 2
    return me, (2 if me == 1 else 1)


def _on(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def _pattern_for(pattern, player):
    if player == 1:
        return pattern
    return [player if v == 1 else 0 for v in pattern]


# --- Evaluation (Evaluator.java) -------------------------------------------
def _score_direction(line, index):
    """Score a length-9 direction array for `index` by sliding a 5-window."""
    score = 0
    for i in range(5):  # windows start 0..4 (i+4 < 9)
        empty = 0
        stones = 0
        broke = False
        for j in range(5):
            v = line[i + j]
            if v == 0:
                empty += 1
            elif v == index:
                stones += 1
            else:  # opponent stone or out-of-bounds (3): window is dead
                broke = True
                break
        if broke or empty == 0 or empty == 5:
            continue
        if stones + empty == 5:
            score += _SCORES[empty]
    return score


def _evaluate_field(board, r, c, index):
    """Strength of the stone at (r, c) for `index`, over all 4 directions."""
    score = 0
    for dr, dc in _DIRS:
        line = []
        for k in range(-4, 5):
            rr, cc = r + dr * k, c + dc * k
            line.append(board[rr][cc] if _on(rr, cc) else 3)
        score += _score_direction(line, index)
    return score


def _evaluate_state(board, current):
    """Board score from `current`'s perspective (my stones minus opponent)."""
    opp = 3 - current
    score = 0
    for r in range(SIZE):
        row = board[r]
        for c in range(SIZE):
            v = row[c]
            if v == current:
                score += _evaluate_field(board, r, c, current)
            elif v == opp:
                score -= _evaluate_field(board, r, c, opp)
    return score


# --- Terminal detection -----------------------------------------------------
def _five_at(board, r, c, player):
    """Did `player` form 5+ in a row through (r, c)?"""
    for dr, dc in _DIRS:
        cnt = 1
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while _on(rr, cc) and board[rr][cc] == player:
                cnt += 1
                rr += dr * sgn
                cc += dc * sgn
        if cnt >= 5:
            return True
    return False


# --- Threat detection (ThreatUtils.java) -----------------------------------
def _match_pattern(line, pattern):
    plen = len(pattern)
    limit = len(line) - plen
    for i in range(limit + 1):
        ok = True
        for j in range(plen):
            if line[i + j] != pattern[j]:
                ok = False
                break
        if ok:
            return i
    return -1


def _get_threat_moves(patterns, board, r, c, player):
    """Find threat patterns around stone (r, c); return their empty squares."""
    moves = []
    for dr, dc in _DIRS:
        line = []
        coords = []
        for t in range(9):
            k = t - 4
            rr, cc = r + dr * k, c + dc * k
            coords.append((rr, cc))
            line.append(board[rr][cc] if _on(rr, cc) else 3)
        for pattern, squares in patterns:
            pat = _pattern_for(pattern, player)
            idx = _match_pattern(line, pat)
            if idx != -1:
                for sq in squares:
                    moves.append(coords[idx + sq])
    return moves


def _get_threat_responses(board, current):
    """Reduced move set responding to fours/threes (NegamaxPlayer)."""
    opp = 3 - current
    fours, threes, refut = set(), set(), set()
    ofours, othrees, orefut = set(), set(), set()
    for r in range(SIZE):
        row = board[r]
        for c in range(SIZE):
            v = row[c]
            if v == opp:
                ofours.update(_get_threat_moves(_FOURS, board, r, c, opp))
                othrees.update(_get_threat_moves(_THREES, board, r, c, opp))
                orefut.update(_get_threat_moves(_REFUTATIONS, board, r, c, opp))
            elif v == current:
                fours.update(_get_threat_moves(_FOURS, board, r, c, current))
                threes.update(_get_threat_moves(_THREES, board, r, c, current))
                refut.update(_get_threat_moves(_REFUTATIONS, board, r, c, current))
    if fours:
        return list(fours)
    if ofours:
        return list(ofours)
    if threes:
        threes.update(orefut)
        return list(threes)
    if othrees:
        othrees.update(refut)
        return list(othrees)
    return []


# --- Move generation (NegamaxPlayer.getSortedMoves) ------------------------
def _has_adjacent(board, r, c, distance):
    """Any stone within `distance` along the 4 line directions."""
    for dr, dc in _DIRS:
        for j in range(1, distance + 1):
            for sgn in (1, -1):
                rr, cc = r + dr * j * sgn, c + dc * j * sgn
                if _on(rr, cc) and board[rr][cc] != 0:
                    return True
    return False


def _any_stone(board):
    for row in board:
        for v in row:
            if v != 0:
                return True
    return False


def _get_sorted_moves(board, current):
    threats = _get_threat_responses(board, current)
    if threats:
        # dedupe while keeping only legal empty cells
        seen = []
        for m in threats:
            if _on(m[0], m[1]) and board[m[0]][m[1]] == 0 and m not in seen:
                seen.append(m)
        if seen:
            return seen
    scored = []
    for r in range(SIZE):
        row = board[r]
        for c in range(SIZE):
            if row[c] == 0 and _has_adjacent(board, r, c, 2):
                scored.append((_evaluate_field(board, r, c, current), (r, c)))
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored[:_WIDTH]]


# --- Negamax + alpha-beta (NegamaxPlayer.negamax) --------------------------
def _negamax(board, current, depth, alpha, beta, last, start):
    if time.time() - start > _TIME_LIMIT:
        raise TimeoutError
    opp = 3 - current
    # Node reached by opp's move `last`; if it made a five, current has lost.
    if last is not None and _five_at(board, last[0], last[1], opp):
        return -(_WIN + depth)
    if depth == 0:
        return _evaluate_state(board, current)
    moves = _get_sorted_moves(board, current)
    if not moves:
        return _evaluate_state(board, current)
    best = -_INF
    for m in moves[:_WIDTH]:
        board[m[0]][m[1]] = current
        val = -_negamax(board, opp, depth - 1, -beta, -alpha, m, start)
        board[m[0]][m[1]] = 0
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if best >= beta:
            break
    return best


def _search(board, current):
    order = _get_sorted_moves(board, current)
    if not order:
        return None
    if len(order) == 1:
        return order[0]
    start = time.time()
    best_move = order[0]
    for depth in range(2, _MAX_DEPTH + 1):
        try:
            scored = []
            alpha, beta, best = -_INF, _INF, -_INF
            for m in order:
                board[m[0]][m[1]] = current
                val = -_negamax(board, 3 - current, depth - 1,
                                -beta, -alpha, m, start)
                board[m[0]][m[1]] = 0
                scored.append((val, m))
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
                # (no root beta cutoff: we want all root moves scored)
            scored.sort(key=lambda x: -x[0])
            order = [m for _, m in scored]
            best_move = order[0]
            # Winning line found: no need to search deeper.
            if scored[0][0] >= _WIN:
                break
        except TimeoutError:
            break
        if time.time() - start > _TIME_LIMIT:
            break
    return best_move


# --- Safe fallbacks ---------------------------------------------------------
def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def _fallback(board, me, opp):
    # win now
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0 and _has_adjacent(board, r, c, 4):
                board[r][c] = me
                w = _five_at(board, r, c, me)
                board[r][c] = 0
                if w:
                    return (r, c)
    # block opponent win
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0 and _has_adjacent(board, r, c, 4):
                board[r][c] = opp
                w = _five_at(board, r, c, opp)
                board[r][c] = 0
                if w:
                    return (r, c)
    if board[SIZE // 2][SIZE // 2] == 0:
        return (SIZE // 2, SIZE // 2)
    return _first_empty(board)


def get_move(board, color):
    """Return (row, col) of an empty cell. Never raises."""
    try:
        me, opp = _stones(color)

        # Empty board: play the centre (NegamaxPlayer.getSortedMoves).
        if not _any_stone(board):
            return (SIZE // 2, SIZE // 2)

        # Fast, guaranteed win-now check before searching.
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] == 0 and _has_adjacent(board, r, c, 4):
                    board[r][c] = me
                    w = _five_at(board, r, c, me)
                    board[r][c] = 0
                    if w:
                        return (r, c)

        move = _search(board, me)
        if move is not None and _on(move[0], move[1]) \
                and board[move[0]][move[1]] == 0:
            return move
        return _fallback(board, me, opp)
    except Exception:
        try:
            me, opp = _stones(color)
            return _fallback(board, me, opp)
        except Exception:
            return _first_empty(board)
