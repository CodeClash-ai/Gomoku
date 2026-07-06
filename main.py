"""Gomoku bot ported from lihongxun945/gobang (src/ai/*.js).

Source: github.com/lihongxun945/gobang  (well-documented JavaScript gobang AI).
Algorithm: alpha-beta (negamax) search over a shape/threat evaluation. The
evaluation classifies every relevant empty point into gomoku shapes
(five / block-five / four / block-four / three / block-three / two, plus the
composite double-four, four-three, double-three, double-two) via the source's
`getShapeFast` line scanner, scores them with the `getRealShapeScore` table, and
sums (my score - opponent score). Candidate moves are generated and ordered by
the same shape classification (`getMoves`): winning fives first, then fours,
then composite threats, then live threes, then quieter moves.

Faithful pieces: the shape scanner (getShapeFast / countShape), the shape score
table and composite-shape upgrades (getRealShapeScore + FOUR_FOUR/FOUR_THREE/
THREE_THREE/TWO_TWO), the getMoves priority ordering, and negamax alpha-beta
with a winning-line cutoff.

Simplifications / flags:
  * DEPTH CAP: default search depth 4 with iterative deepening (2 -> 4) and a
    ~0.9s per-move budget. Source runs deeper with VCT/VCF threat-space search.
  * Dropped the VCT/VCF killer-threat search, the Zobrist hash, and all the
    incremental shape/score/transposition caches -- everything is recomputed from
    the board each call (correct, just slower). pointsLimit lowered 20 -> 12.
  * Internal board keeps the source layout: a size+2 padded board with wall=2,
    stones stored as role 1 (black) / -1 (white), empty 0.
"""

import time

SIZE = 15
TIME_LIMIT = 0.9
MAX_DEPTH = 4
POINTS_LIMIT = 12

_DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]

# shape ids
NONE, TWO, THREE, FOUR, FIVE = 0, 2, 3, 4, 5
BLOCK_THREE, BLOCK_FOUR, BLOCK_FIVE = 30, 40, 50
FOUR_FOUR, FOUR_THREE, THREE_THREE, TWO_TWO = 44, 43, 33, 22

# score constants (from eval.js)
S_FIVE = 10000000
S_FOUR = 100000
S_THREE_THREE = S_FOUR // 2       # 50000
S_BLOCK_FOUR = 1500
S_THREE = 1000
S_BLOCK_THREE = 150
S_TWO_TWO = 200
S_TWO = 100
S_BLOCK_TWO = 15
S_ONE = 10


def _real_shape_score(shape):
    if shape == FIVE:
        return S_FOUR
    if shape == BLOCK_FIVE:
        return S_BLOCK_FOUR
    if shape in (FOUR, FOUR_FOUR, FOUR_THREE):
        return S_THREE
    if shape == BLOCK_FOUR:
        return S_BLOCK_THREE
    if shape == THREE:
        return S_TWO
    if shape == THREE_THREE:
        return S_THREE_THREE // 10   # 5000
    if shape == BLOCK_THREE:
        return S_BLOCK_TWO
    if shape == TWO:
        return S_ONE
    if shape == TWO_TWO:
        return S_TWO_TWO // 10        # 20
    return 0


def _count_shape(pb, x, y, ox, oy, role):
    """Scan one direction; mirror of countShape() in shape.js. pb is padded."""
    opponent = -role
    inner_empty = 0
    temp_empty = 0
    self_count = 0
    total_length = 0
    side_empty = 0
    no_empty_self = 0
    one_empty_self = 0
    for i in range(1, 6):
        cur = pb[x + i * ox + 1][y + i * oy + 1]
        if cur == 2 or cur == opponent:
            break
        if cur == role:
            self_count += 1
            side_empty = 0
            if temp_empty:
                inner_empty += temp_empty
                temp_empty = 0
            if inner_empty == 0:
                no_empty_self += 1
                one_empty_self += 1
            elif inner_empty == 1:
                one_empty_self += 1
        total_length += 1
        if cur == 0:
            temp_empty += 1
            side_empty += 1
        if side_empty >= 2:
            break
    if not inner_empty:
        one_empty_self = 0
    return (self_count, total_length, no_empty_self, one_empty_self, side_empty)


def _get_shape_fast(pb, x, y, ox, oy, role):
    """Mirror of getShapeFast() in shape.js. Returns shape id."""
    if (pb[x + ox + 1][y + oy + 1] == 0
            and pb[x - ox + 1][y - oy + 1] == 0
            and pb[x + 2 * ox + 1][y + 2 * oy + 1] == 0
            and pb[x - 2 * ox + 1][y - 2 * oy + 1] == 0):
        return NONE

    shape = NONE
    (l_self, l_total, l_no_empty, l_one_empty, l_side) = _count_shape(pb, x, y, -ox, -oy, role)
    (r_self, r_total, r_no_empty, r_one_empty, r_side) = _count_shape(pb, x, y, ox, oy, role)

    total_length = l_total + r_total + 1
    no_empty_self = l_no_empty + r_no_empty + 1
    one_empty_self = max(l_one_empty + r_no_empty, l_no_empty + r_one_empty) + 1
    right_empty = r_side
    left_empty = l_side

    if total_length < 5:
        return shape
    if no_empty_self >= 5:
        if right_empty > 0 and left_empty > 0:
            return FIVE
        return BLOCK_FIVE
    if no_empty_self == 4:
        if ((right_empty >= 1 or r_one_empty > r_no_empty)
                and (left_empty >= 1 or l_one_empty > l_no_empty)):
            return FOUR
        if not (right_empty == 0 and left_empty == 0):
            return BLOCK_FOUR
    if one_empty_self == 4:
        return BLOCK_FOUR
    if no_empty_self == 3:
        if (right_empty >= 2 and left_empty >= 1) or (right_empty >= 1 and left_empty >= 2):
            return THREE
        return BLOCK_THREE
    if one_empty_self == 3:
        if right_empty >= 1 and left_empty >= 1:
            return THREE
        return BLOCK_THREE
    if (no_empty_self == 2 or one_empty_self == 2) and total_length > 5:
        shape = TWO
    return shape


def _point_shapes(pb, x, y, role):
    """Shapes in the 4 directions if `role` were placed at empty (x,y)."""
    pb[x + 1][y + 1] = role
    shapes = []
    for ox, oy in _DIRS:
        s = _get_shape_fast(pb, x, y, ox, oy, role)
        if s:
            shapes.append(s)
    pb[x + 1][y + 1] = 0
    return shapes


def _point_score(pb, x, y, role):
    """Score of placing `role` at empty (x,y); mirror of updateSinglePoint."""
    pb[x + 1][y + 1] = role
    score = 0
    block_four = three = two = 0
    for ox, oy in _DIRS:
        shape = _get_shape_fast(pb, x, y, ox, oy, role)
        if not shape:
            continue
        if shape == BLOCK_FOUR:
            block_four += 1
        elif shape == THREE:
            three += 1
        elif shape == TWO:
            two += 1
        if block_four >= 2:
            shape = FOUR_FOUR
        elif block_four and three:
            shape = FOUR_THREE
        elif three >= 2:
            shape = THREE_THREE
        elif two >= 2:
            shape = TWO_TWO
        score += _real_shape_score(shape)
    pb[x + 1][y + 1] = 0
    return score


def _candidates(pb):
    """Empty interior cells within Chebyshev distance 2 of a stone."""
    cells = set()
    has_stone = False
    for x in range(SIZE):
        for y in range(SIZE):
            v = pb[x + 1][y + 1]
            if v == 1 or v == -1:
                has_stone = True
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < SIZE and 0 <= ny < SIZE and pb[nx + 1][ny + 1] == 0:
                            cells.add((nx, ny))
    if not has_stone:
        return [(SIZE // 2, SIZE // 2)], False
    return list(cells), True


def _evaluate(pb, role):
    winner = _get_winner(pb)
    if winner != 0:
        return S_FIVE * winner * role
    cells, _ = _candidates(pb)
    black = white = 0
    for x, y in cells:
        black += _point_score(pb, x, y, 1)
        white += _point_score(pb, x, y, -1)
    return (black - white) if role == 1 else (white - black)


def _get_winner(pb):
    for x in range(SIZE):
        for y in range(SIZE):
            v = pb[x + 1][y + 1]
            if v != 1 and v != -1:
                continue
            for ox, oy in _DIRS:
                cnt = 1
                nx, ny = x + ox, y + oy
                while (0 <= nx < SIZE and 0 <= ny < SIZE
                        and pb[nx + 1][ny + 1] == v):
                    cnt += 1
                    if cnt >= 5:
                        return v
                    nx, ny = nx + ox, ny + oy
    return 0


def _get_moves(pb, role):
    """Prioritised candidate moves; mirror of Evaluate._getMoves (plain minmax)."""
    cells, has_stone = _candidates(pb)
    if not has_stone:
        return cells

    buckets = {k: set() for k in (FIVE, BLOCK_FIVE, FOUR, BLOCK_FOUR, FOUR_FOUR,
                                  FOUR_THREE, THREE_THREE, THREE, BLOCK_THREE,
                                  TWO_TWO, TWO)}
    for r in (role, -role):
        for (x, y) in cells:
            shapes = _point_shapes(pb, x, y, r)
            if not shapes:
                continue
            four = block_four = three = 0
            for shape in shapes:
                buckets[shape].add((x, y))
                if shape == FOUR:
                    four += 1
                elif shape == BLOCK_FOUR:
                    block_four += 1
                elif shape == THREE:
                    three += 1
                if four >= 2:
                    buckets[FOUR_FOUR].add((x, y))
                elif block_four and three:
                    buckets[FOUR_THREE].add((x, y))
                elif three >= 2:
                    buckets[THREE_THREE].add((x, y))

    fives = buckets[FIVE] | buckets[BLOCK_FIVE]
    if fives:
        return list(fives)
    fours = buckets[FOUR]
    block_fours = buckets[BLOCK_FOUR]
    if fours:
        return list(fours | block_fours)
    if buckets[FOUR_FOUR]:
        return list(buckets[FOUR_FOUR] | block_fours)
    threes = buckets[THREE]
    if buckets[FOUR_THREE]:
        return list(buckets[FOUR_THREE] | block_fours | threes)
    if buckets[THREE_THREE]:
        return list(buckets[THREE_THREE] | block_fours | threes)

    rest = list(block_fours | threes | buckets[BLOCK_THREE]
                | buckets[TWO_TWO] | buckets[TWO])
    center = SIZE // 2
    if pb[center + 1][center + 1] == 0:
        rest.append((center, center))
    return rest[:POINTS_LIMIT]


def _negamax(pb, role, depth, alpha, beta, deadline):
    """Returns (value, best_move)."""
    if _get_winner(pb) != 0 or depth <= 0:
        return _evaluate(pb, role), None
    if time.time() > deadline:
        return _evaluate(pb, role), None

    moves = _get_moves(pb, role)
    if not moves:
        return _evaluate(pb, role), None

    # order candidates by static score for better pruning
    moves.sort(key=lambda m: _point_score(pb, m[0], m[1], role), reverse=True)

    value = -(S_FIVE * 10)
    best_move = moves[0]
    for (x, y) in moves:
        pb[x + 1][y + 1] = role
        child, _ = _negamax(pb, -role, depth - 1, -beta, -alpha, deadline)
        child = -child
        pb[x + 1][y + 1] = 0
        if child > value:
            value = child
            best_move = (x, y)
        if value > alpha:
            alpha = value
        if alpha >= S_FIVE:      # winning line found
            break
        if alpha >= beta:
            break
    return value, best_move


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (SIZE // 2, SIZE // 2)


def get_move(board, color):
    try:
        me = 1 if color == "black" else -1  # source: black=1, white=-1
        # build padded board with wall=2
        pb = [[2] * (SIZE + 2) for _ in range(SIZE + 2)]
        any_stone = False
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == 1:
                    pb[r + 1][c + 1] = 1
                    any_stone = True
                elif v == 2:
                    pb[r + 1][c + 1] = -1
                    any_stone = True
                else:
                    pb[r + 1][c + 1] = 0
        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        deadline = time.time() + TIME_LIMIT
        best_move = None
        depth = 2
        while depth <= MAX_DEPTH:
            value, move = _negamax(pb, me, depth, -(S_FIVE * 20), S_FIVE * 20, deadline)
            if move is not None:
                best_move = move
            if value >= S_FIVE or time.time() > deadline:
                break
            depth += 2

        if best_move is None or board[best_move[0]][best_move[1]] != 0:
            return _first_empty(board)
        return best_move
    except Exception:
        try:
            return _first_empty(board)
        except Exception:
            return (SIZE // 2, SIZE // 2)
