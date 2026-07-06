"""Gomoku bot ported from github.com/linhusp/gomoku-alphabeta (author: linhusp, MIT).

Sources: src/ai.py (get_best_move / get_top_moves / minimax) + src/eval_fn.py
(evaluation_state / evaluate_line / calc) + src/board.py (legal_moves / diagonals).

Algorithm: minimax with alpha-beta pruning. The root generates the top-10
candidate moves ranked by a 1-ply static evaluation, then searches each to the
given depth. The static evaluation scans every row, column and diagonal, scoring
consecutive runs by length, how many ends are blocked, whose turn it is, and
whether a run has an internal gap (see `_calc`).

Board mapping matches the source's piece module: BLACK=+1, WHITE=-1, EMPTY=0.

Faithful to source's evaluation + search. Notes / flags:
  * Reimplemented WITHOUT numpy (diagonals and line slicing done in pure Python).
  * Depth kept at the app default of 2; root branching kept at top-10. The
    evaluation is black-favoring (positive = good for BLACK), so the port maximizes
    when playing black and minimizes when playing white (mirrors GameRunner's
    is_max_state) -- necessary for a white-playing AI to defend correctly.
  * first/second-move openings reproduced (center-ish, then a diagonal step toward
    center).
"""

import random

SIZE = 15
BLACK = 1
WHITE = -1
EMPTY = 0
DEPTH = 2


# ---------------------------------------------------------------- evaluation ---
def _calc(consec, block_count, is_current, has_empty_space=False):
    if block_count == 2 and consec < 5:
        return 0
    if consec >= 5:
        return 8000 if has_empty_space else 100000
    consec_score = (2, 5, 1000, 10000)
    block_count_score = (0.5, 0.6, 0.01, 0.25)
    not_current_score = (1, 1, 0.2, 0.15)
    empty_space_score = (1, 1.2, 0.9, 0.4)
    idx = consec - 1
    value = consec_score[idx]
    if block_count == 1:
        value *= block_count_score[idx]
    if not is_current:
        value *= not_current_score[idx]
    if has_empty_space:
        value *= empty_space_score[idx]
    return int(value)


def _evaluate_line(line, color, current):
    evaluation = 0
    size = len(line)
    consec = 0
    block_count = 2
    empty = False
    for i in range(size):
        value = line[i]
        if value == color:
            consec += 1
        elif value == EMPTY and consec > 0:
            if not empty and i < size - 1 and line[i + 1] == color:
                empty = True
            else:
                evaluation += _calc(consec, block_count - 1, current, empty)
                consec = 0
                block_count = 1
                empty = False
        elif value == EMPTY:
            block_count = 1
        elif consec > 0:
            evaluation += _calc(consec, block_count, current)
            consec = 0
            block_count = 2
        else:
            block_count = 2
    if consec > 0:
        evaluation += _calc(consec, block_count, current)
    return evaluation


def _diag(values, k):
    res = []
    for r in range(SIZE):
        c = r + k
        if 0 <= c < SIZE:
            res.append(values[r][c])
    return res


def _antidiag(values, k):
    # np.diag(np.fliplr(values), k): element = values[r][SIZE-1-(r+k)]
    res = []
    for r in range(SIZE):
        cc = r + k
        if 0 <= cc < SIZE:
            res.append(values[r][SIZE - 1 - cc])
    return res


def _evaluate_color(values, color, current_color):
    current = color == current_color
    evaluation = 0
    for i in range(SIZE):
        evaluation += _evaluate_line([values[i][j] for j in range(SIZE)], color, current)
        evaluation += _evaluate_line([values[j][i] for j in range(SIZE)], color, current)
    for k in range(-SIZE + 5, SIZE - 4):
        evaluation += _evaluate_line(_diag(values, k), color, current)
        evaluation += _evaluate_line(_antidiag(values, k), color, current)
    return evaluation * color


def _evaluation_state(values, current_color):
    return (_evaluate_color(values, BLACK, current_color)
            + _evaluate_color(values, WHITE, current_color))


# ------------------------------------------------------------------- board -----
def _legal_moves(values):
    moves = []
    seen = set()
    for r in range(SIZE):
        for c in range(SIZE):
            if values[r][c] == EMPTY:
                continue
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                for side in (1, -1):
                    nr, nc = r + dr * side, c + dc * side
                    if 0 <= nr < SIZE and 0 <= nc < SIZE and values[nr][nc] == EMPTY:
                        if (nr, nc) not in seen:
                            seen.add((nr, nc))
                            moves.append((nr, nc))
    return moves


def _count_pieces(values):
    return sum(1 for r in range(SIZE) for c in range(SIZE) if values[r][c] != EMPTY)


def _five_in_a_row(values):
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for r in range(SIZE):
            for c in range(SIZE):
                v = values[r][c]
                if v == EMPTY:
                    continue
                n = 1
                rr, cc = r + dr, c + dc
                while 0 <= rr < SIZE and 0 <= cc < SIZE and values[rr][cc] == v:
                    n += 1
                    rr += dr
                    cc += dc
                if n >= 5:
                    return True
    return False


def _is_terminal(values):
    if _five_in_a_row(values):
        return True
    return all(values[r][c] != EMPTY for r in range(SIZE) for c in range(SIZE))


def _place(values, move, color):
    nv = [row[:] for row in values]
    nv[move[0]][move[1]] = color
    return nv


# ------------------------------------------------------------------ search -----
def _minimax(values, color_to_move, alpha, beta, depth, is_max_state):
    # color_to_move is the color that will be placed by the moves generated here;
    # the "last move" color is -color_to_move (used as current_color at leaves).
    if depth == 0 or _is_terminal(values):
        # source: evaluation_state(state, -state.color); here -state.color == color_to_move
        return _evaluation_state(values, color_to_move)
    if is_max_state:
        value = -9999
        for move in _legal_moves(values):
            nv = _place(values, move, color_to_move)
            value = max(value, _minimax(nv, -color_to_move, alpha, beta, depth - 1, False))
            alpha = max(value, alpha)
            if alpha >= beta:
                break
        return value
    else:
        value = 9999
        for move in _legal_moves(values):
            nv = _place(values, move, color_to_move)
            value = min(value, _minimax(nv, -color_to_move, alpha, beta, depth - 1, True))
            beta = min(value, beta)
            if alpha >= beta:
                break
        return value


def _get_top_moves(values, me, n, is_max_state):
    # source ranks by evaluation_state(state.next(move), state.color); here
    # state.color == -me (last mover), so current_color passed is -me.
    top = []
    for move in _legal_moves(values):
        nv = _place(values, move, me)
        top.append((move, _evaluation_state(nv, -me)))
    return sorted(top, key=lambda x: x[1], reverse=is_max_state)[:n]


def _first_move():
    x = SIZE // 2
    return (random.choice((x - 1, x, x + 1)), random.choice((x - 1, x, x + 1)))


def _second_move(values):
    for r in range(SIZE):
        for c in range(SIZE):
            if values[r][c] != EMPTY:
                di = 1 if r <= SIZE // 2 else -1
                dj = 1 if c <= SIZE // 2 else -1
                nr, nc = r + di, c + dj
                if 0 <= nr < SIZE and 0 <= nc < SIZE and values[nr][nc] == EMPTY:
                    return (nr, nc)
    return (SIZE // 2, SIZE // 2)


def get_move(board, color):
    try:
        me = BLACK if color == "black" else WHITE
        values = [[BLACK if v == 1 else (WHITE if v == 2 else EMPTY) for v in row]
                  for row in board]

        pieces = _count_pieces(values)
        if pieces == 0:
            mv = _first_move()
        elif pieces == 1:
            mv = _second_move(values)
        else:
            # evaluation_state is black-favoring (positive = good for BLACK), so a
            # BLACK-playing AI maximizes and a WHITE-playing AI minimizes.
            is_max_state = (me == BLACK)
            top = _get_top_moves(values, me, 10, is_max_state)
            best_value = -9999 if is_max_state else 9999
            best_move = None
            for move, _ in top:
                nv = _place(values, move, me)
                val = _minimax(nv, -me, -10e5, 10e5, DEPTH - 1, not is_max_state)
                if (is_max_state and val > best_value) or \
                   (not is_max_state and val < best_value):
                    best_value = val
                    best_move = move
            mv = best_move if best_move is not None else (top[0][0] if top else None)

        if mv is not None:
            r, c = int(mv[0]), int(mv[1])
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
                return (r, c)
    except Exception:
        pass
    if board[7][7] == 0:
        return (7, 7)
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
