"""Gomoku bot ported from github.com/colingogogo/gobang_AI (author: colingogogo).

Algorithm: negamax with alpha-beta pruning (DEPTH=3) over a shape-based
evaluation. The evaluation scans each stone in 4 directions, matches 5/6-cell
windows against a hand-tuned `shape_score` table (live-three, rushed-four,
five, ...), sums my score minus 0.1*opponent score, and negamaxes.

Faithful port of the core `ai()` / `negamax()` / `evaluation()` / `cal_score()`
logic; the original used global lists (`list1`/`list2`/`list3`), re-expressed
here over the arena `board`. Simplifications (noted):
  * dropped the pygame GUI / main loop entirely;
  * candidate moves restricted to empties adjacent to a stone (`has_neighbor`,
    same as the original `has_neightnor` filter);
  * per-node branching capped (BRANCH_CAP) with a cheap move-ordering heuristic
    to keep search well under a second (original relied on alpha-beta + a
    last-move neighbor ordering that needs move history we don't have);
  * added an immediate win / block pre-check for speed and safety.
Evaluation weights, shapes, depth and the 0.1 defensive ratio are unchanged.
"""

SIZE = 15
DEPTH = 3
RATIO = 1
BRANCH_CAP = 12

_DIRS4 = [(1, 0), (0, 1), (1, 1), (1, -1)]

# (score, shape) — shape cells: 1 = my stone, 0 = empty, 2 = enemy stone.
shape_score = [
    (50, (0, 1, 1, 0, 0)),
    (50, (0, 0, 1, 1, 0)),
    (200, (1, 1, 0, 1, 0)),
    (500, (0, 0, 1, 1, 1)),
    (500, (1, 1, 1, 0, 0)),
    (5000, (0, 1, 1, 1, 0)),
    (5000, (0, 1, 0, 1, 1, 0)),
    (5000, (0, 1, 1, 0, 1, 0)),
    (5000, (1, 1, 1, 0, 1)),
    (5000, (1, 1, 0, 1, 1)),
    (5000, (1, 0, 1, 1, 1)),
    (5000, (1, 1, 1, 1, 0)),
    (5000, (0, 1, 1, 1, 1)),
    (50000, (0, 1, 1, 1, 1, 0)),
    (99999999, (1, 1, 1, 1, 1)),
]


def _on(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def _stones(color):
    me = 1 if color == "black" else 2
    return me, (2 if me == 1 else 1)


def _game_win(pts):
    """Does the set of points `pts` contain 5 in a row?"""
    for (m, n) in pts:
        for dr, dc in _DIRS4:
            if all((m + k * dr, n + k * dc) in pts for k in range(5)):
                return True
    return False


def _has_neighbor(occupied, r, c):
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == 0 and j == 0:
                continue
            if (r + i, c + j) in occupied:
                return True
    return False


def _cal_score(m, n, xd, yd, enemy, mine, score_all_arr):
    """Best shape score contributed at (m,n) along direction (xd,yd)."""
    add_score = 0
    max_score_shape = (0, None)

    for item in score_all_arr:
        for pt in item[1]:
            if m == pt[0] and n == pt[1] and xd == item[2][0] and yd == item[2][1]:
                return 0

    for offset in range(-5, 1):
        pos = []
        for i in range(6):
            p = (m + (i + offset) * xd, n + (i + offset) * yd)
            if p in enemy:
                pos.append(2)
            elif p in mine:
                pos.append(1)
            else:
                pos.append(0)
        tmp5 = (pos[0], pos[1], pos[2], pos[3], pos[4])
        tmp6 = (pos[0], pos[1], pos[2], pos[3], pos[4], pos[5])
        for (score, shape) in shape_score:
            if tmp5 == shape or tmp6 == shape:
                if score > max_score_shape[0]:
                    cells = tuple(
                        (m + (k + offset) * xd, n + (k + offset) * yd) for k in range(5)
                    )
                    max_score_shape = (score, cells, (xd, yd))

    if max_score_shape[1] is not None:
        for item in score_all_arr:
            for pt1 in item[1]:
                for pt2 in max_score_shape[1]:
                    if pt1 == pt2 and max_score_shape[0] > 10 and item[0] > 10:
                        add_score += item[0] + max_score_shape[0]
        score_all_arr.append(max_score_shape)

    return add_score + max_score_shape[0]


def _evaluation(is_ai, mine, enemy):
    if is_ai:
        my_list, enemy_list = mine, enemy
    else:
        my_list, enemy_list = enemy, mine

    my_score = 0
    arr = []
    for (m, n) in my_list:
        my_score += _cal_score(m, n, 0, 1, enemy_list, my_list, arr)
        my_score += _cal_score(m, n, 1, 0, enemy_list, my_list, arr)
        my_score += _cal_score(m, n, 1, 1, enemy_list, my_list, arr)
        my_score += _cal_score(m, n, -1, 1, enemy_list, my_list, arr)

    enemy_score = 0
    arr_e = []
    for (m, n) in enemy_list:
        enemy_score += _cal_score(m, n, 0, 1, my_list, enemy_list, arr_e)
        enemy_score += _cal_score(m, n, 1, 0, my_list, enemy_list, arr_e)
        enemy_score += _cal_score(m, n, 1, 1, my_list, enemy_list, arr_e)
        enemy_score += _cal_score(m, n, -1, 1, my_list, enemy_list, arr_e)

    return my_score - enemy_score * RATIO * 0.1


def _candidates(occupied):
    cells = []
    for r in range(SIZE):
        for c in range(SIZE):
            if (r, c) not in occupied and _has_neighbor(occupied, r, c):
                cells.append((r, c))
    return cells


def _ordered_candidates(mine, enemy, occupied):
    """Neighbor empties, ordered by a cheap immediate-shape heuristic, capped."""
    cands = _candidates(occupied)
    scored = []
    for (r, c) in cands:
        arr, arr2 = [], []
        s = 0
        for (xd, yd) in _DIRS4:
            s += _cal_score(r, c, xd, yd, enemy, mine | {(r, c)}, arr)
            s += _cal_score(r, c, xd, yd, mine, enemy | {(r, c)}, arr2)
        scored.append((s, (r, c)))
    scored.sort(reverse=True)
    return [rc for _, rc in scored[:BRANCH_CAP]]


def _negamax(is_ai, depth, alpha, beta, mine, enemy, occupied, state):
    if _game_win(mine) or _game_win(enemy) or depth == 0:
        return _evaluation(is_ai, mine, enemy)

    for (r, c) in _ordered_candidates(mine, enemy, occupied):
        if is_ai:
            mine.add((r, c))
        else:
            enemy.add((r, c))
        occupied.add((r, c))

        value = -_negamax(not is_ai, depth - 1, -beta, -alpha, mine, enemy, occupied, state)

        if is_ai:
            mine.discard((r, c))
        else:
            enemy.discard((r, c))
        occupied.discard((r, c))

        if value > alpha:
            if depth == DEPTH:
                state["next"] = (r, c)
            if value >= beta:
                return beta
            alpha = value
    return alpha


def get_move(board, color):
    try:
        me, opp = _stones(color)
        mine, enemy, occupied = set(), set(), set()
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == me:
                    mine.add((r, c))
                    occupied.add((r, c))
                elif v == opp:
                    enemy.add((r, c))
                    occupied.add((r, c))

        if not occupied:
            return (SIZE // 2, SIZE // 2)

        cands = _candidates(occupied)
        # immediate win
        for (r, c) in cands:
            if _game_win(mine | {(r, c)}):
                return (r, c)
        # immediate block
        for (r, c) in cands:
            if _game_win(enemy | {(r, c)}):
                return (r, c)

        state = {"next": None}
        _negamax(True, DEPTH, -99999999, 99999999, mine, enemy, occupied, state)
        if state["next"] is not None:
            r, c = state["next"]
            if _on(r, c) and board[r][c] == 0:
                return (r, c)
        if cands:
            return cands[0]
    except Exception:
        pass
    # safe fallback
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
