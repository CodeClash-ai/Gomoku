"""Gomoku bot ported from qwertyforce/gomoku_ai (negamax_depth_limited.js).

Source: github.com/qwertyforce/gomoku_ai  (JavaScript).
Algorithm: depth-limited negamax with alpha-beta pruning. Candidate moves are
generated over the bounding box of played stones (skipping "remote" cells with no
stone within a 2-cell radius) and ordered by a sliding-5-window move heuristic
(evaluate_move / get_seq / evalff). Leaf nodes are scored with eval_board, which
sums run-length shapes (live/dead one..four, five) for both sides.

Faithful pieces: eval_board run/block scoring table (LiveOne..Five), the
evaluate_move / evaluate_direction / get_seq / evalff move-ordering heuristic,
and the negamax + alpha-beta search with negated windows.

Simplifications / flags:
  * DEPTH CAP: source demo searches depth 8 (with MTD(f)/negascout variants in the
    repo). Pure Python at depth 8 is far too slow, so depth is capped at 4 with a
    ~0.8s per-move time budget via iterative deepening.
  * Dropped the Zobrist hashing + transposition/state caches (recomputed each call).
  * The "restrictions" bounding box is replaced by a whole-board maximal-run scan
    in eval_board (equivalent scoring; empty regions contribute nothing) and a
    neighbour test for candidate generation.
  * Internal board uses source convention black=-1, white=1.
"""

import time

SIZE = 15
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]

LiveOne, DeadOne = 10, 1
LiveTwo, DeadTwo = 100, 10
LiveThree, DeadThree = 1000, 100
LiveFour, DeadFour = 10000, 1000
Five = 100000

MAX_DEPTH = 4        # source: 8 -- capped for speed
TIME_LIMIT = 0.8     # seconds per move
WIN = object()       # sentinel matching source WIN_DETECTED short-circuit


def _on(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def _evaluate_block(blocks, pieces):
    if blocks == 0:
        return {1: LiveOne, 2: LiveTwo, 3: LiveThree, 4: LiveFour}.get(pieces, Five)
    if blocks == 1:
        return {1: DeadOne, 2: DeadTwo, 3: DeadThree, 4: DeadFour}.get(pieces, Five)
    return Five if pieces >= 5 else 0


def _eval_board(board, piece_type):
    """Sum run-length shape scores for one side over the whole board."""
    score = 0
    for dx, dy in DIRS:
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] != piece_type:
                    continue
                pr, pc = r - dx, c - dy
                # only score the start of a maximal run
                if _on(pr, pc) and board[pr][pc] == piece_type:
                    continue
                block = 0
                if not _on(pr, pc) or board[pr][pc] != 0:
                    block += 1
                pieces = 1
                nr, nc = r + dx, c + dy
                while _on(nr, nc) and board[nr][nc] == piece_type:
                    pieces += 1
                    nr, nc = nr + dx, nc + dy
                if not _on(nr, nc) or board[nr][nc] != 0:
                    block += 1
                score += _evaluate_block(block, pieces)
    return score


def _evaluate_state(board, player):
    black_score = _eval_board(board, -1)
    white_score = _eval_board(board, 1)
    if player == -1:
        return black_score - white_score
    return white_score - black_score


def _get_directions(board, x, y):
    dirs = [[], [], [], []]
    for i in range(-4, 5):
        if _on(x + i, y):
            dirs[0].append(board[x + i][y])
            if _on(x + i, y + i):
                dirs[2].append(board[x + i][y + i])
        if _on(x, y + i):
            dirs[1].append(board[x][y + i])
            if _on(x - i, y + i):
                dirs[3].append(board[x - i][y + i])
    return dirs


def _check_dir(arr):
    for i in range(len(arr) - 4):
        if arr[i] != 0 and arr[i] == arr[i + 1] == arr[i + 2] == arr[i + 3] == arr[i + 4]:
            return True
    return False


def _check_win(board, x, y):
    for d in _get_directions(board, x, y):
        if _check_dir(d):
            return True
    return False


def _get_seq(y, e):
    if y + e == 0:
        return 0
    if y != 0 and e == 0:
        return y
    if y == 0 and e != 0:
        return -e
    return 17


def _evalff(seq):
    return {0: 7, 1: 35, 2: 800, 3: 15000, 4: 800000,
            -1: 15, -2: 400, -3: 1800, -4: 100000, 17: 0}.get(seq, 0)


def _evaluate_direction(arr, player):
    score = 0
    for i in range(len(arr) - 4):
        you = enemy = 0
        for j in range(5):
            v = arr[i + j]
            if v == player:
                you += 1
            elif v == -player:
                enemy += 1
        score += _evalff(_get_seq(you, enemy))
        if score >= 800000:
            return WIN
    return score


def _evaluate_move(board, x, y, player):
    score = 0
    for d in _get_directions(board, x, y):
        t = _evaluate_direction(d, player)
        if t is WIN:
            return WIN
        score += t
    return score


def _remote_cell(board, r, c):
    for i in range(r - 2, r + 3):
        if not (0 <= i < SIZE):
            continue
        for j in range(c - 2, c + 3):
            if not (0 <= j < SIZE):
                continue
            if board[i][j] != 0:
                return False
    return True


def _board_generator(board, player):
    spots = []
    for i in range(SIZE):
        for j in range(SIZE):
            if board[i][j] == 0 and not _remote_cell(board, i, j):
                s = _evaluate_move(board, i, j, player)
                if s is WIN:
                    return [(i, j)]
                spots.append((s, i, j))
    spots.sort(key=lambda x: x[0], reverse=True)
    return [(i, j) for _, i, j in spots]


def _negamax(board, player, depth, max_depth, alpha, beta, last, deadline):
    """Returns (score, best_move) at the root, (score, None) below."""
    li, lj = last
    if li is not None and _check_win(board, li, lj):
        return -2000000 + (max_depth - depth), None
    if depth == 0:
        return _evaluate_state(board, player), None
    if time.time() > deadline:
        return _evaluate_state(board, player), None

    spots = _board_generator(board, player)
    if not spots:
        return 0, None

    best_value = float("-inf")
    best_move = None
    for i, j in spots:
        board[i][j] = player
        val, _ = _negamax(board, -player, depth - 1, max_depth,
                          -beta, -alpha, (i, j), deadline)
        val = -val
        board[i][j] = 0
        if val > best_value:
            best_value = val
            best_move = (i, j)
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best_value, best_move


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (SIZE // 2, SIZE // 2)


def get_move(board, color):
    try:
        me = -1 if color == "black" else 1  # source: black=-1, white=1
        opp = -me
        b = [[0] * SIZE for _ in range(SIZE)]
        any_stone = False
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == 1:
                    b[r][c] = -1
                    any_stone = True
                elif v == 2:
                    b[r][c] = 1
                    any_stone = True
        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        deadline = time.time() + TIME_LIMIT
        best_move = None
        depth = 2
        while depth <= MAX_DEPTH:
            score, move = _negamax(b, me, depth, depth,
                                   float("-inf"), float("inf"),
                                   (None, None), deadline)
            if move is not None:
                best_move = move
            if score > 1999900 or time.time() > deadline:
                break
            depth += 2

        if best_move is None or b[best_move[0]][best_move[1]] != 0:
            return _first_empty(b)
        return best_move
    except Exception:
        try:
            return _first_empty(board)
        except Exception:
            return (SIZE // 2, SIZE // 2)
