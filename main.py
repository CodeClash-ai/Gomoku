"""Gomoku bot ported from GongHailong08/Gobang_AI (lab1/AI_alpha_beta.py).

Source: https://github.com/GongHailong08/Gobang_AI  (author: GongHailong08)
Algorithm: negamax with alpha-beta pruning (search depth 2) over a
line-shape evaluation. Every stone is classified per direction into
five/live-four/chong-four/live-three/sleep-three/live-two/sleep-two via a
fixed 9-cell window scan (`analysisLine`), the counts are combined into a
positional score (`getScore`), and candidate moves are the empty cells with a
neighbour, ordered by a center-distance positional weight.

Faithful to the source: the CHESS_TYPE classification, `getLine`/`analysisLine`
window logic, `getScore` weight table, `genmove` neighbour+center ordering, and
the depth-2 negamax with alpha-beta. Board adapted from 19x19 to the arena's
15x15 (positional weights recentered on the board center).

Simplifications: dropped the pygame GUI and the per-point `record` memo table
(kept the shape scan; the memo is only a speedup). Search depth kept at 2 as
in the source (AI_SEARCH_DEPTH = 2).
"""

SIZE = 15
_CENTER = SIZE // 2

NONE = 0
STWO, TWO, STHREE, THREE, SFOUR, FOUR, FIVE = 1, 2, 3, 4, 5, 6, 7
_TYPE_NUM = 8

SCORE_MAX = 0x7fffffff
SCORE_MIN = -SCORE_MAX
SCORE_FIVE = 10000

_OFFSET = [(1, 0), (0, 1), (1, 1), (1, -1)]


class _AI:
    def __init__(self, board):
        self.len = SIZE
        self.board = board
        self.record = [[[0, 0, 0, 0] for _ in range(SIZE)] for _ in range(SIZE)]
        self.count = [[0] * _TYPE_NUM for _ in range(2)]
        self.pos_score = [[(_CENTER - max(abs(x - _CENTER), abs(y - _CENTER)))
                           for x in range(SIZE)] for y in range(SIZE)]
        self.maxdepth = 0
        self.bestmove = None

    def reset(self):
        for y in range(self.len):
            for x in range(self.len):
                for i in range(4):
                    self.record[y][x][i] = 0
        for i in range(2):
            for j in range(_TYPE_NUM):
                self.count[i][j] = 0

    def has_neighbor(self, x, y, radius=1):
        for i in range(y - radius, y + radius + 1):
            for j in range(x - radius, x + radius + 1):
                if 0 <= i < self.len and 0 <= j < self.len and self.board[i][j] != 0:
                    return True
        return False

    def genmove(self):
        moves = []
        for y in range(self.len):
            for x in range(self.len):
                if self.board[y][x] == 0 and self.has_neighbor(x, y):
                    moves.append((self.pos_score[y][x], x, y))
        moves.sort(reverse=True)
        return moves

    def get_line(self, x, y, d, opponent):
        line = [0] * 9
        tx = x - 5 * d[0]
        ty = y - 5 * d[1]
        for i in range(9):
            tx += d[0]
            ty += d[1]
            if tx < 0 or tx >= self.len or ty < 0 or ty >= self.len:
                line[i] = opponent
            else:
                line[i] = self.board[ty][tx]
        return line

    def analysis_line(self, x, y, dir_index, d, mine, opponent, count):
        def set_record(left, right):
            tx = x + (-5 + left) * d[0]
            ty = y + (-5 + left) * d[1]
            for i in range(left, right + 1):
                tx += d[0]
                ty += d[1]
                self.record[ty][tx][dir_index] = 1

        empty = 0
        left_idx = right_idx = 4
        line = self.get_line(x, y, d, opponent)

        while right_idx < 8 and line[right_idx + 1] == mine:
            right_idx += 1
        while left_idx > 0 and line[left_idx - 1] == mine:
            left_idx -= 1

        left_range, right_range = left_idx, right_idx
        while right_range < 8 and line[right_range + 1] != opponent:
            right_range += 1
        while left_range > 0 and line[left_range - 1] != opponent:
            left_range -= 1

        chess_range = right_range - left_range + 1
        if chess_range < 5:
            set_record(left_range, right_range)
            return

        set_record(left_idx, right_idx)
        m_range = right_idx - left_idx + 1

        if m_range >= 5:
            count[FIVE] += 1

        if m_range == 4:
            le = line[left_idx - 1] == empty
            re = line[right_idx + 1] == empty
            if le and re:
                count[FOUR] += 1
            elif le or re:
                count[SFOUR] += 1

        if m_range == 3:
            le = re = False
            lf = rf = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:
                    set_record(left_idx - 2, left_idx - 1)
                    count[SFOUR] += 1
                    lf = True
                le = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:
                    set_record(right_idx + 1, right_idx + 2)
                    count[SFOUR] += 1
                    rf = True
                re = True
            if lf or rf:
                pass
            elif le and re:
                if chess_range > 5:
                    count[THREE] += 1
                else:
                    count[STHREE] += 1
            elif le or re:
                count[STHREE] += 1

        if m_range == 2:
            le = re = False
            lt = rt = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:
                    set_record(left_idx - 2, left_idx - 1)
                    if line[left_idx - 3] == empty:
                        if line[right_idx + 1] == empty:
                            count[THREE] += 1
                        else:
                            count[STHREE] += 1
                        lt = True
                    elif line[left_idx - 3] == opponent:
                        if line[right_idx + 1] == empty:
                            count[STHREE] += 1
                            lt = True
                le = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:
                    if line[right_idx + 3] == mine:
                        set_record(right_idx + 1, right_idx + 2)
                        count[SFOUR] += 1
                        rt = True
                    elif line[right_idx + 3] == empty:
                        if le:
                            count[THREE] += 1
                        else:
                            count[STHREE] += 1
                        rt = True
                    elif le:
                        count[STHREE] += 1
                        rt = True
                re = True
            if lt or rt:
                pass
            elif le and re:
                count[TWO] += 1
            elif le or re:
                count[STWO] += 1

        if m_range == 1:
            le = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:
                    if line[left_idx - 3] == empty:
                        if line[right_idx + 1] == opponent:
                            count[STWO] += 1
                le = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:
                    if line[right_idx + 3] == empty:
                        if le:
                            count[TWO] += 1
                        else:
                            count[STWO] += 1
                elif line[right_idx + 2] == empty:
                    if line[right_idx + 3] == mine and line[right_idx + 4] == empty:
                        count[TWO] += 1

    def evaluate_point(self, x, y, mine, opponent):
        count = self.count[mine - 1]
        for i in range(4):
            if self.record[y][x][i] == 0:
                self.analysis_line(x, y, i, _OFFSET[i], mine, opponent, count)

    def get_score(self, mc, oc):
        mscore = oscore = 0
        if mc[FIVE] > 0:
            return SCORE_FIVE, 0
        if oc[FIVE] > 0:
            return 0, SCORE_FIVE
        if mc[SFOUR] >= 2:
            mc[FOUR] += 1
        if oc[SFOUR] >= 2:
            oc[FOUR] += 1
        if mc[FOUR] > 0:
            return 9050, 0
        if mc[SFOUR] > 0:
            return 9040, 0
        if oc[FOUR] > 0:
            return 0, 9030
        if oc[SFOUR] > 0 and oc[THREE] > 0:
            return 0, 9020
        if mc[THREE] > 0 and oc[SFOUR] == 0:
            return 9010, 0
        if oc[THREE] > 1 and mc[THREE] == 0 and mc[STHREE] == 0:
            return 0, 9000
        if oc[SFOUR] > 0:
            oscore += 400
        if mc[THREE] > 1:
            mscore += 500
        elif mc[THREE] > 0:
            mscore += 100
        if oc[THREE] > 1:
            oscore += 2000
        elif oc[THREE] > 0:
            oscore += 400
        if mc[STHREE] > 0:
            mscore += mc[STHREE] * 10
        if oc[STHREE] > 0:
            oscore += oc[STHREE] * 10
        if mc[TWO] > 0:
            mscore += mc[TWO] * 6
        if oc[TWO] > 0:
            oscore += oc[TWO] * 6
        if mc[STWO] > 0:
            mscore += mc[STWO] * 2
        if oc[STWO] > 0:
            oscore += oc[STWO] * 2
        return mscore, oscore

    def evaluate(self, turn):
        self.reset()
        mine = turn
        opponent = 3 - turn
        for y in range(self.len):
            for x in range(self.len):
                if self.board[y][x] == mine:
                    self.evaluate_point(x, y, mine, opponent)
                elif self.board[y][x] == opponent:
                    self.evaluate_point(x, y, opponent, mine)
        mc = self.count[mine - 1]
        oc = self.count[opponent - 1]
        mscore, oscore = self.get_score(mc, oc)
        return mscore - oscore

    def search(self, turn, depth, alpha=SCORE_MIN, beta=SCORE_MAX):
        score = self.evaluate(turn)
        if depth <= 0 or abs(score) >= SCORE_FIVE:
            return score
        moves = self.genmove()
        if not moves:
            return score
        bestmove = None
        for _, x, y in moves:
            self.board[y][x] = turn
            score = -self.search(3 - turn, depth - 1, -beta, -alpha)
            self.board[y][x] = 0
            if score > alpha:
                alpha = score
                bestmove = (x, y)
                if alpha >= beta:
                    break
        if depth == self.maxdepth and bestmove:
            self.bestmove = bestmove
        return alpha

    def find_best(self, turn, depth=2):
        self.maxdepth = depth
        self.bestmove = None
        self.search(turn, depth)
        return self.bestmove


def _fallback(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (_CENTER, _CENTER)


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        b = [row[:] for row in board]
        empty = all(b[r][c] == 0 for r in range(SIZE) for c in range(SIZE))
        if empty:
            return (_CENTER, _CENTER)
        ai = _AI(b)
        mv = ai.find_best(me, 2)
        if mv is not None:
            x, y = mv  # source uses (x=col, y=row)
            if 0 <= y < SIZE and 0 <= x < SIZE and board[y][x] == 0:
                return (y, x)
        return _fallback(board)
    except Exception:
        try:
            return _fallback(board)
        except Exception:
            return (_CENTER, _CENTER)
