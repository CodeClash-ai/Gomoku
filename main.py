"""Gomoku bot ported from github.com/zhangshun97/AI_Gomocup (author: Shun Zhang et al.).

The repo has several algorithms (MCTS, GA, a full minimax with VCX + alpha-beta
+ Zobrist in `final/`, and threat-space search). The full `final/` minimax is
their strongest but is spread across ~7 interdependent modules (negamax,
evaluate, score, gen, vcx, zobrist, ai); porting it faithfully in one file is
impractical. This port instead reimplements the self-contained THREAT/SHAPE
SCORING variant from `score-based/score-based1.0.py` (author's `PointBoard`):

Algorithm: build two value maps over the board using the exhaustive
`get_points` pattern table (every 5-cell window with boundary markers maps to
per-cell point values). One map scores my attacking potential, the other the
opponent's; play my highest-value empty cell, but if the opponent's best
defensive value strictly exceeds mine, block there instead.

Faithful port of the `get_points` table and `dynamic_scan` (all 4 directions)
and the `get_move` decision rule. Simplifications (noted):
  * dropped the pisqpipe protocol loop; board fixed to 15x15;
  * selection restricted to EMPTY cells (the original could in principle return
    an occupied cell — fixed for the arena's legal-move requirement);
  * added an explicit immediate win / block pre-check for robustness.
The pattern table and value-max update logic are unchanged.
NOTE: this is the score-based threat scorer, NOT the stronger `final/` minimax.
"""

SIZE = 15
N_IN_LINE = 5
_DIRS4 = [(1, 0), (0, 1), (1, 1), (1, -1)]

# Pattern table (1 = my stone, 2 = opponent/boundary, 0 = empty). Value tuple =
# points awarded to each of the 5 window cells. Verbatim from score-based.py.
get_points = {
    '00000': (1, 1, 1, 1, 1), '00001': (1, 2, 2, 2, 0), '00010': (2, 2, 2, 0, 2),
    '00011': (3, 4, 4, 0, 0), '00100': (2, 2, 0, 2, 2), '00101': (3, 4, 0, 4, 0),
    '00110': (4, 4, 0, 0, 4), '00111': (6, 7, 0, 0, 0), '01000': (2, 0, 2, 2, 2),
    '01001': (3, 0, 4, 4, 0), '01010': (4, 0, 4, 0, 4), '01011': (5, 0, 7, 0, 0),
    '01100': (4, 0, 0, 4, 4), '01101': (6, 0, 0, 7, 0), '01110': (7, 0, 0, 0, 7),
    '01111': (8, 0, 0, 0, 0), '10000': (0, 2, 2, 2, 1), '10001': (0, 3, 3, 3, 0),
    '10010': (0, 4, 4, 0, 3), '10011': (0, 5, 6, 0, 0), '10100': (0, 4, 0, 4, 3),
    '10101': (0, 6, 0, 6, 0), '10110': (0, 7, 0, 0, 6), '10111': (0, 8, 0, 0, 0),
    '11000': (0, 0, 4, 4, 3), '11001': (0, 0, 6, 5, 0), '11010': (0, 0, 7, 0, 5),
    '11011': (0, 0, 8, 0, 0), '11100': (0, 0, 0, 7, 6), '11101': (0, 0, 0, 8, 0),
    '11110': (0, 0, 0, 0, 8), '11111': (0, 0, 0, 0, 0),
    '000002': (1, 1, 1, 1, 0), '000012': (1, 1, 1, 1, 0), '000102': (2, 2, 2, 0, 1),
    '000112': (3, 3, 3, 0, 0), '001002': (2, 2, 0, 2, 1), '001012': (3, 3, 0, 3, 0),
    '001102': (4, 4, 0, 0, 3), '001112': (5, 5, 0, 0, 0), '010002': (2, 0, 2, 2, 1),
    '010012': (3, 0, 3, 3, 0), '010102': (4, 0, 4, 0, 3), '010112': (5, 0, 5, 0, 0),
    '011002': (4, 0, 0, 4, 3), '011012': (6, 0, 0, 5, 0), '011102': (7, 0, 0, 0, 5),
    '011112': (8, 0, 0, 0, 0), '100002': (0, 2, 2, 2, 1), '100012': (0, 3, 3, 3, 0),
    '100102': (0, 4, 4, 0, 3), '100112': (0, 5, 5, 0, 0), '101002': (0, 4, 0, 4, 3),
    '101012': (0, 6, 0, 5, 0), '101102': (0, 7, 0, 0, 5), '101112': (0, 8, 0, 0, 0),
    '110002': (0, 0, 4, 4, 3), '110012': (0, 0, 6, 5, 0), '110102': (0, 0, 7, 0, 5),
    '110112': (0, 0, 8, 0, 0), '111002': (0, 0, 0, 7, 6), '111012': (0, 0, 0, 8, 0),
    '111102': (0, 0, 0, 0, 8), '111112': (0, 0, 0, 0, 0),
    '200000': (1, 1, 1, 1, 1), '200001': (0, 3, 3, 3, 0), '200010': (0, 3, 3, 0, 3),
    '200011': (0, 5, 6, 0, 0), '200100': (0, 3, 0, 3, 3), '200101': (0, 5, 0, 6, 0),
    '200110': (0, 5, 0, 0, 6), '200111': (0, 8, 0, 0, 0), '201000': (1, 0, 2, 2, 2),
    '201001': (3, 0, 4, 4, 0), '201010': (3, 0, 4, 0, 4), '201011': (5, 0, 7, 0, 0),
    '201100': (3, 0, 0, 4, 4), '201101': (5, 0, 0, 7, 0), '201110': (5, 0, 0, 0, 7),
    '201111': (8, 0, 0, 0, 0), '210000': (1, 1, 1, 1, 1), '210001': (0, 3, 3, 3, 0),
    '210010': (0, 3, 3, 0, 3), '210011': (0, 5, 6, 0, 0), '210100': (0, 3, 0, 3, 3),
    '210101': (0, 5, 0, 6, 0), '210110': (0, 5, 0, 0, 6), '210111': (0, 8, 0, 0, 0),
    '211000': (0, 0, 3, 3, 3), '211001': (0, 0, 5, 5, 0), '211010': (0, 0, 5, 0, 5),
    '211011': (0, 0, 8, 0, 0), '211100': (0, 0, 0, 5, 5), '211101': (0, 0, 0, 8, 0),
    '211110': (0, 0, 0, 0, 8), '211111': (0, 0, 0, 0, 0),
    '2000002': (0, 0, 0, 0, 0), '2000012': (1, 1, 1, 1, 0), '2000102': (1, 1, 1, 0, 1),
    '2000112': (3, 3, 3, 0, 0), '2001002': (1, 1, 0, 1, 1), '2001012': (3, 3, 0, 3, 0),
    '2001102': (3, 3, 0, 0, 3), '2001112': (5, 5, 0, 0, 0), '2010002': (1, 0, 1, 1, 1),
    '2010012': (3, 0, 3, 3, 0), '2010102': (3, 0, 3, 0, 3), '2010112': (5, 0, 5, 0, 0),
    '2011002': (3, 0, 0, 3, 3), '2011012': (5, 0, 0, 5, 0), '2011102': (5, 0, 0, 0, 5),
    '2011112': (8, 0, 0, 0, 0), '2100002': (0, 1, 1, 1, 1), '2100012': (0, 3, 3, 3, 0),
    '2100102': (0, 3, 3, 0, 3), '2100112': (0, 5, 5, 0, 0), '2101002': (0, 3, 0, 3, 3),
    '2101012': (0, 5, 0, 5, 0), '2101102': (0, 5, 0, 0, 5), '2101112': (0, 8, 0, 0, 0),
    '2110002': (0, 0, 3, 3, 3), '2110012': (0, 0, 5, 5, 0), '2110102': (0, 0, 5, 0, 5),
    '2110112': (0, 0, 8, 0, 0), '2111002': (0, 0, 0, 5, 5), '2111012': (0, 0, 0, 8, 0),
    '2111102': (0, 0, 0, 0, 8), '2111112': (0, 0, 0, 0, 0),
}


def _build_values(grid):
    """Port of PointBoard.dynamic_scan over all stones; grid uses 1=role,2=opp,0=empty.
    Returns a value map where each empty cell holds its best pattern points."""
    h = w = SIZE
    n = N_IN_LINE
    values = [[0] * w for _ in range(h)]

    def upd(moves, vals):
        for k in range(len(moves)):
            r, c = moves[k]
            if vals[k] > values[r][c]:
                values[r][c] = vals[k]

    for x_this in range(h):
        for y_this in range(w):
            if grid[x_this][y_this] == 0:
                continue
            up = min(x_this, n - 1)
            down = min(h - 1 - x_this, n - 1)
            left = min(y_this, n - 1)
            right = min(w - 1 - y_this, n - 1)

            # \ diagonal
            up_left = min(up, left)
            down_right = min(down, right)
            for i in range(up_left + down_right - n + 2):
                key = ""
                moves = []
                hr, hc = x_this - up_left + i - 1, y_this - up_left + i - 1
                if hr < 0 or hc < 0:
                    key += "2"
                elif grid[hr][hc] == 2:
                    key += "2"
                for j in range(n):
                    rr, cc = x_this - up_left + i + j, y_this - up_left + i + j
                    key += str(grid[rr][cc])
                    moves.append((rr, cc))
                tr, tc = x_this - up_left + i + 5, y_this - up_left + i + 5
                if tr >= h or tc >= w:
                    key += "2"
                elif grid[tr][tc] == 2:
                    key += "2"
                upd(moves, get_points.get(key, (0, 0, 0, 0, 0)))

            # / diagonal
            up_right = min(up, right)
            down_left = min(down, left)
            for i in range(up_right + down_left - n + 2):
                key = ""
                moves = []
                hr, hc = x_this - up_right + i - 1, y_this + up_right - i + 1
                if hr < 0 or hc >= w:
                    key += "2"
                elif grid[hr][hc] == 2:
                    key += "2"
                for j in range(n):
                    rr, cc = x_this - up_right + i + j, y_this + up_right - i - j
                    key += str(grid[rr][cc])
                    moves.append((rr, cc))
                tr, tc = x_this - up_right + i + 5, y_this + up_right - i - 5
                if tr >= h or tc < 0:
                    key += "2"
                elif grid[tr][tc] == 2:
                    key += "2"
                upd(moves, get_points.get(key, (0, 0, 0, 0, 0)))

            # -- horizontal
            for i in range(left + right - n + 2):
                key = ""
                moves = []
                hc = y_this - left + i - 1
                if hc < 0:
                    key += "2"
                elif grid[x_this][hc] == 2:
                    key += "2"
                for j in range(n):
                    cc = y_this - left + i + j
                    key += str(grid[x_this][cc])
                    moves.append((x_this, cc))
                tc = y_this - left + i + 5
                if tc >= w:
                    key += "2"
                elif grid[x_this][tc] == 2:
                    key += "2"
                upd(moves, get_points.get(key, (0, 0, 0, 0, 0)))

            # | vertical
            for i in range(up + down - n + 2):
                key = ""
                moves = []
                hr = x_this - up + i - 1
                if hr < 0:
                    key += "2"
                elif grid[hr][y_this] == 2:
                    key += "2"
                for j in range(n):
                    rr = x_this - up + i + j
                    key += str(grid[rr][y_this])
                    moves.append((rr, y_this))
                tr = x_this - up + i + 5
                if tr >= h:
                    key += "2"
                elif grid[tr][y_this] == 2:
                    key += "2"
                upd(moves, get_points.get(key, (0, 0, 0, 0, 0)))

    return values


def _wins_now(board, r, c, stone):
    for dr, dc in _DIRS4:
        cnt = 1
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while 0 <= rr < SIZE and 0 <= cc < SIZE and board[rr][cc] == stone:
                cnt += 1
                rr += dr * sgn
                cc += dc * sgn
        if cnt >= N_IN_LINE:
            return True
    return False


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1

        any_stone = False
        my_grid = [[0] * SIZE for _ in range(SIZE)]
        op_grid = [[0] * SIZE for _ in range(SIZE)]
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == 0:
                    continue
                any_stone = True
                if v == me:
                    my_grid[r][c] = 1
                    op_grid[r][c] = 2
                else:
                    my_grid[r][c] = 2
                    op_grid[r][c] = 1

        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        # immediate win / block
        cands = [(r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == 0]
        for (r, c) in cands:
            if _wins_now(board, r, c, me):
                return (r, c)
        for (r, c) in cands:
            if _wins_now(board, r, c, opp):
                return (r, c)

        attack = _build_values(my_grid)
        defend = _build_values(op_grid)

        my_best = (-1, None)
        op_best = (-1, None)
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] != 0:
                    continue
                if attack[r][c] > my_best[0]:
                    my_best = (attack[r][c], (r, c))
                if defend[r][c] > op_best[0]:
                    op_best = (defend[r][c], (r, c))

        if op_best[1] is not None and op_best[0] > my_best[0]:
            return op_best[1]
        if my_best[1] is not None:
            return my_best[1]
    except Exception:
        pass
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
