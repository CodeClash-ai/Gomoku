"""Gomoku bot ported from github.com/canberkakcali/gomoku-ai-minimax (author: Canberk Akcali).

Source algorithm: minimax with alpha-beta pruning over a "consecutive-set" shape
evaluation (counts runs of 2/3/4/5 stones and how many ends are blocked, weighting
open runs and whose-turn-it-is). The AI in the original is always "white" and maximizes
the ratio whiteScore / blackScore; here we map the color we play to the source's
"white" stone and the opponent to "black", which is faithful because the source's
scoring has no intrinsic color bias (only a whose-turn factor).

Faithful:
  * getConsecutiveSetScore weights (WIN_SCORE, winGuarantee, open-three/four/two values).
  * The single-pass line state machine (consecutive count + blocked-ends bookkeeping)
    over horizontal, vertical and both diagonal families (== evaluateHorizontal/Vertical/Diagonal).
  * evaluateBoardForWhite = whiteScore / blackScore and the minimax alpha-beta structure.
  * Candidate generation = empty cells adjacent (8-neighbourhood) to a stone (Board.generateMoves).

Simplifications (flagged):
  * Original searches a fixed depth of 3. Here we run iterative deepening 1..3 with a
    wall-clock deadline (~0.8s) so pure-Python stays well under a second; the deepest
    completed depth's move is returned. Depth cap = 3 (== source default minimaxDepth).
  * Candidate moves per node are capped/ordered by a cheap local heuristic to bound the
    branching factor for speed (source used all adjacency moves, unordered).
  * Dropped GUI / board class / benchmarking counters. No transposition table (source had none).
"""

import time

SIZE = 15
WIN_SCORE = 100_000_000
WIN_GUARANTEE = 1_000_000
MAX_DEPTH = 3
TIME_LIMIT = 0.8          # wall-clock budget per get_move (seconds)
MAX_CANDIDATES = 16       # branching cap per node (ordered by local heuristic)

# Internal stone scheme mirrors the source: 1 = "white" (the AI/us), 2 = "black" (opponent).
ME, OPP = 1, 2

_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def _on(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


# --------------------------------------------------------------------------- #
# Evaluation (faithful port of Minimax.java's scoring)                        #
# --------------------------------------------------------------------------- #
def _consecutive_set_score(count, blocks, current_turn):
    """Port of getConsecutiveSetScore(count, blocks, currentTurn)."""
    if blocks == 2 and count < 5:
        return 0
    if count == 5:
        return WIN_SCORE
    if count == 4:
        if current_turn:
            return WIN_GUARANTEE
        if blocks == 0:
            return WIN_GUARANTEE // 4
        return 200
    if count == 3:
        if blocks == 0:
            return 50_000 if current_turn else 200
        return 10 if current_turn else 5
    if count == 2:
        if blocks == 0:
            return 7 if current_turn else 5
        return 3
    if count == 1:
        return 1
    return WIN_SCORE * 2  # count > 5


def _score_line(line, target, current_turn):
    """Single-pass state machine over one line == evaluateDirections + after-pass.

    line: list of cell values, target: the stone value being scored (1 or 2).
    """
    count = 0
    blocks = 2   # first cell is blocked by the border by default
    score = 0
    for v in line:
        if v == target:
            count += 1
        elif v == 0:
            if count > 0:
                blocks -= 1
                score += _consecutive_set_score(count, blocks, current_turn)
                count = 0
            blocks = 1
        else:  # opponent stone
            if count > 0:
                score += _consecutive_set_score(count, blocks, current_turn)
                count = 0
            blocks = 2
    if count > 0:
        score += _consecutive_set_score(count, blocks, current_turn)
    return score


def _iter_lines(board):
    """Yield every line (row, column, both diagonal families) as a list of values."""
    n = SIZE
    # rows
    for r in range(n):
        yield board[r]
    # columns
    for c in range(n):
        yield [board[r][c] for r in range(n)]
    # anti-diagonals (i + j = s)
    for s in range(2 * n - 1):
        line = []
        i0 = max(0, s - n + 1)
        i1 = min(n - 1, s)
        for i in range(i0, i1 + 1):
            line.append(board[i][s - i])
        yield line
    # main diagonals (i - j = k)
    for k in range(-(n - 1), n):
        line = []
        i0 = max(0, k)
        i1 = min(n - 1 + k, n - 1)
        for i in range(i0, i1 + 1):
            line.append(board[i][i - k])
        yield line


def _get_score(board, for_black, blacks_turn):
    """Port of getScore: sum shape scores over all lines for one player."""
    target = OPP if for_black else ME       # black == 2, white == 1
    current_turn = (for_black == blacks_turn)
    total = 0
    for line in _iter_lines(board):
        total += _score_line(line, target, current_turn)
    return total


def _evaluate_board_for_white(board, blacks_turn):
    black_score = _get_score(board, True, blacks_turn)
    white_score = _get_score(board, False, blacks_turn)
    if black_score == 0:
        black_score = 1.0
    return white_score / black_score


# --------------------------------------------------------------------------- #
# Move generation                                                             #
# --------------------------------------------------------------------------- #
def _makes_five(board, r, c, stone):
    for dr, dc in _DIRS:
        n = 1
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while _on(rr, cc) and board[rr][cc] == stone:
                n += 1
                rr += dr * sgn
                cc += dc * sgn
        if n >= 5:
            return True
    return False


def _local_score(board, r, c):
    """Cheap ordering heuristic: run length this cell would extend for both sides."""
    s = 0
    for stone in (ME, OPP):
        for dr, dc in _DIRS:
            run = 0
            for sgn in (1, -1):
                rr, cc = r + dr * sgn, c + dc * sgn
                while _on(rr, cc) and board[rr][cc] == stone:
                    run += 1
                    rr += dr * sgn
                    cc += dc * sgn
            s += (run + 1) ** 2
    return s


def _generate_moves(board):
    """Empty cells with at least one stone in the 8-neighbourhood (Board.generateMoves)."""
    moves = []
    for i in range(SIZE):
        row = board[i]
        for j in range(SIZE):
            if row[j] != 0:
                continue
            found = False
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = i + dr, j + dc
                    if _on(rr, cc) and board[rr][cc] > 0:
                        found = True
                        break
                if found:
                    break
            if found:
                moves.append((i, j))
    return moves


def _ordered_candidates(board):
    moves = _generate_moves(board)
    if len(moves) <= MAX_CANDIDATES:
        return moves
    moves.sort(key=lambda rc: _local_score(board, rc[0], rc[1]), reverse=True)
    return moves[:MAX_CANDIDATES]


# --------------------------------------------------------------------------- #
# Minimax with alpha-beta (faithful structure) + time guard                   #
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


def _minimax(board, depth, maximizing, alpha, beta, deadline):
    if time.time() > deadline:
        raise _Timeout
    if depth == 0:
        return _evaluate_board_for_white(board, not maximizing), None

    moves = _ordered_candidates(board)
    if not moves:
        return _evaluate_board_for_white(board, not maximizing), None

    if maximizing:
        best_score, best_move = -1.0, None
        for r, c in moves:
            board[r][c] = ME
            score, _ = _minimax(board, depth - 1, False, alpha, beta, deadline)
            board[r][c] = 0
            if score > alpha:
                alpha = score
            if score >= beta:
                return score, (r, c)
            if best_move is None or score > best_score:
                best_score, best_move = score, (r, c)
        return best_score, best_move
    else:
        best_score, best_move = float(WIN_SCORE), moves[0]
        for r, c in moves:
            board[r][c] = OPP
            score, _ = _minimax(board, depth - 1, True, alpha, beta, deadline)
            board[r][c] = 0
            if score < beta:
                beta = score
            if score <= alpha:
                return score, (r, c)
            if score < best_score:
                best_score, best_move = score, (r, c)
        return best_score, best_move


# --------------------------------------------------------------------------- #
# Entry point                                                                 #
# --------------------------------------------------------------------------- #
def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def get_move(board, color):
    try:
        me_stone = 1 if color == "black" else 2
        opp_stone = 2 if me_stone == 1 else 1

        # Internal board: our stones -> ME(1), opponent -> OPP(2).
        b = [[0] * SIZE for _ in range(SIZE)]
        any_stone = False
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == me_stone:
                    b[r][c] = ME
                    any_stone = True
                elif v == opp_stone:
                    b[r][c] = OPP
                    any_stone = True

        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        cands = _generate_moves(b)
        if not cands:
            return _first_empty(board)

        # 1. Win now.
        for r, c in cands:
            if _makes_five(b, r, c, ME):
                return (r, c)
        # 2. Block opponent's immediate win.
        for r, c in cands:
            if _makes_five(b, r, c, OPP):
                return (r, c)

        # 3. Iterative-deepening alpha-beta (deepest completed depth wins).
        deadline = time.time() + TIME_LIMIT
        best_move = cands[0]
        for depth in range(1, MAX_DEPTH + 1):
            try:
                _, mv = _minimax(b, depth, True, -1.0, float(WIN_SCORE), deadline)
                if mv is not None:
                    best_move = mv
            except _Timeout:
                break
            if time.time() > deadline:
                break

        r, c = best_move
        if _on(r, c) and board[r][c] == 0:
            return (r, c)
        return _first_empty(board)
    except Exception:
        try:
            return _first_empty(board)
        except Exception:
            return (SIZE // 2, SIZE // 2)
