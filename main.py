"""Gomoku bot ported from RAYFC/GomokuMCTS (mcts.py + board_evaluator.py).

Source: https://github.com/RAYFC/GomokuMCTS  (RAYFC; MCTS core adapted from
Junxiao Song's AlphaZero_Gomoku/mcts_pure.py)
Algorithm: PUCT Monte-Carlo tree search (c_puct=5) whose policy/value function is NOT
a neural net and NOT random rollouts -- it is `minimax_policy_value`: at each leaf every
candidate move is scored by a 1-ply lookahead through the hand-crafted shape evaluator
(`BoardEvaluator`, which classifies lines into five/four/chongsi/huosan/... just like
the original). The top-5 moves by that score seed the child priors (softmax), and the
leaf value is tanh(mean score). The final move is the most-visited root child.

Adaptations / simplifications:
  * Source board is 9x9; the evaluator (POS weights, loop bounds, line buffers, center)
    is generalised to the arena's 15x15. Shape logic and score thresholds are verbatim.
  * numpy dropped -> pure-python softmax (shifted by max for numeric stability instead
    of the source's mean, to avoid inf/nan when a winning score of 9999 appears) and
    math.tanh / math.sqrt.
  * Candidate moves (source: every empty cell) are restricted to empties adjacent to a
    stone, so a single 1-ply policy scan over 15x15 stays tractable.
  * The source runs playouts for a fixed 10 s wall-clock; capped here to ~0.7 s and
    <=250 playouts (whichever comes first) for the ladder. Evaluator-dominated, as the
    original design intends.
"""

import copy
import math
import time

SIZE = 15
EMPTY, BLACK, WHITE = 0, 1, 2
_SENTINEL = 9  # out-of-line marker used by analysis_line
LINE_LEN = 2 * SIZE
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]

C_PUCT = 5
TIME_BUDGET = 0.7
MAX_PLAYOUTS = 250


def _opponent(color):
    return WHITE + BLACK - color


def _softmax(scores):
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(min(v - m, 0.0)) for v in scores]
    s = sum(exps)
    if s <= 0:
        n = len(scores)
        return [1.0 / n] * n
    return [e / s for e in exps]


class BoardEvaluator(object):
    """Line-shape evaluator (faithful port, generalised to SIZE x SIZE)."""

    def __init__(self):
        c = SIZE // 2
        self.POS = []
        for i in range(SIZE):
            self.POS.append(tuple(c - max(abs(i - c), abs(j - c)) for j in range(SIZE)))
        self.cTwo, self.cThree, self.cFour = 1, 2, 3
        self.two, self.three, self.four = 4, 5, 6
        self.five = 7
        self.analyzed = 8
        self.unanalyzed = 0
        self.result = [0 for _ in range(LINE_LEN)]
        self.line = [0 for _ in range(LINE_LEN)]
        self.record = [[[0, 0, 0, 0] for _ in range(SIZE)] for _ in range(SIZE)]
        self.count = [[0 for _ in range(10)] for _ in range(3)]
        self.reset()

    def reset(self):
        for i in range(SIZE):
            line = self.record[i]
            for j in range(SIZE):
                line[j][0] = line[j][1] = line[j][2] = line[j][3] = self.unanalyzed
        for i in range(10):
            self.count[0][i] = self.count[1][i] = self.count[2][i] = 0
        return 0

    def evaluate(self, board, turn):
        score = self.__evaluate(board, turn)
        count = self.count
        if score < -9000:
            stone = 2 if turn == 1 else 1
            for i in range(10):
                if count[stone][i] > 0:
                    score -= i
        elif score > 9000:
            for i in range(10):
                if count[turn][i] > 0:
                    score += i
        return score

    def __evaluate(self, board, turn):
        record = self.record
        count = self.count
        unanalyzed = self.unanalyzed
        self.reset()
        for i in range(SIZE):
            boardrow = board[i]
            recordrow = record[i]
            for j in range(SIZE):
                if boardrow[j] != 0:
                    if recordrow[j][0] == unanalyzed:
                        self.__analysis_horizon(board, i, j)
                    if recordrow[j][1] == unanalyzed:
                        self.__analysis_vertical(board, i, j)
                    if recordrow[j][2] == unanalyzed:
                        self.__analysis_left(board, i, j)
                    if recordrow[j][3] == unanalyzed:
                        self.__analysis_right(board, i, j)

        five, four, three = self.five, self.four, self.three
        two, cFour, cThree, cTwo = self.two, self.cFour, self.cThree, self.cTwo
        check = {}
        for c in (five, four, cFour, three, cThree, two, cTwo):
            check[c] = 1
        for i in range(SIZE):
            for j in range(SIZE):
                stone = board[i][j]
                if stone != 0:
                    for k in range(4):
                        ch = record[i][j][k]
                        if ch in check:
                            count[stone][ch] += 1

        black, white = 1, 2
        if turn == white:
            if count[black][five]:
                return -9999
            elif count[white][five]:
                return 9999
        else:
            if count[white][five]:
                return -9999
            elif count[black][five]:
                return 9999

        if count[white][cFour] >= 2:
            count[white][four] += 1
        if count[black][cFour] >= 2:
            count[black][four] += 1

        wvalue = 0
        bvalue = 0
        if turn == white:
            if count[white][four] > 0:
                return 9990
            if count[white][cFour] > 0:
                return 9980
            if count[black][four] > 0:
                return -9970
            if count[black][cFour] and count[black][three]:
                return -9960
            if count[white][three] and count[black][cFour] == 0:
                return 9950
            if (count[black][three] > 1 and count[white][cFour] == 0
                    and count[white][three] == 0 and count[white][cThree] == 0):
                return -9940
            if count[white][three] > 1:
                wvalue += 2000
            elif count[white][three]:
                wvalue += 200
            if count[black][three] > 1:
                bvalue += 500
            elif count[black][three]:
                bvalue += 100
            if count[white][cThree]:
                wvalue += count[white][cThree] * 10
            if count[black][cThree]:
                bvalue += count[black][cThree] * 10
            if count[white][two]:
                wvalue += count[white][two] * 4
            if count[black][two]:
                bvalue += count[black][two] * 4
            if count[white][cTwo]:
                wvalue += count[white][cTwo]
            if count[black][cTwo]:
                bvalue += count[black][cTwo]
        else:
            if count[black][four] > 0:
                return 9990
            if count[black][cFour] > 0:
                return 9980
            if count[white][four] > 0:
                return -9970
            if count[white][cFour] and count[white][three]:
                return -9960
            if count[black][three] and count[white][cFour] == 0:
                return 9950
            if (count[white][three] > 1 and count[black][cFour] == 0
                    and count[black][three] == 0 and count[black][cThree] == 0):
                return -9940
            if count[black][three] > 1:
                bvalue += 2000
            elif count[black][three]:
                bvalue += 200
            if count[white][three] > 1:
                wvalue += 500
            elif count[white][three]:
                wvalue += 100
            if count[black][cThree]:
                bvalue += count[black][cThree] * 10
            if count[white][cThree]:
                wvalue += count[white][cThree] * 10
            if count[black][two]:
                bvalue += count[black][two] * 4
            if count[white][two]:
                wvalue += count[white][two] * 4
            if count[black][cTwo]:
                bvalue += count[black][cTwo]
            if count[white][cTwo]:
                wvalue += count[white][cTwo]

        wc = bc = 0
        for i in range(SIZE):
            for j in range(SIZE):
                stone = board[i][j]
                if stone != 0:
                    if stone == white:
                        wc += self.POS[i][j]
                    else:
                        bc += self.POS[i][j]
        wvalue += wc
        bvalue += bc
        if turn == white:
            return wvalue - bvalue
        return bvalue - wvalue

    def __analysis_horizon(self, board, i, j):
        line, result, record = self.line, self.result, self.record
        for x in range(SIZE):
            line[x] = board[i][x]
        self.analysis_line(line, result, SIZE, j)
        for x in range(SIZE):
            if result[x] != self.unanalyzed:
                record[i][x][0] = result[x]
        return record[i][j][0]

    def __analysis_vertical(self, board, i, j):
        line, result, record = self.line, self.result, self.record
        for x in range(SIZE):
            line[x] = board[x][j]
        self.analysis_line(line, result, SIZE, i)
        for x in range(SIZE):
            if result[x] != self.unanalyzed:
                record[x][j][1] = result[x]
        return record[i][j][1]

    def __analysis_left(self, board, i, j):
        line, result, record = self.line, self.result, self.record
        if i < j:
            x, y = j - i, 0
        else:
            x, y = 0, i - j
        k = 0
        while k < SIZE:
            if x + k > SIZE - 1 or y + k > SIZE - 1:
                break
            line[k] = board[y + k][x + k]
            k += 1
        self.analysis_line(line, result, k, j - x)
        for s in range(k):
            if result[s] != self.unanalyzed:
                record[y + s][x + s][2] = result[s]
        return record[i][j][2]

    def __analysis_right(self, board, i, j):
        line, result, record = self.line, self.result, self.record
        if SIZE - 1 - i < j:
            x, y = j - (SIZE - 1) + i, SIZE - 1
        else:
            x, y = 0, i + j
        k = 0
        while k < SIZE:
            if x + k > SIZE - 1 or y - k < 0:
                break
            line[k] = board[y - k][x + k]
            k += 1
        self.analysis_line(line, result, k, j - x)
        for s in range(k):
            if result[s] != self.unanalyzed:
                record[y - s][x + s][3] = result[s]
        return record[i][j][3]

    def analysis_line(self, line, record, num, pos):
        unanalyzed = self.unanalyzed
        analyzed = self.analyzed
        three, cThree, four, cFour = self.three, self.cThree, self.four, self.cFour

        while len(line) < LINE_LEN:
            line.append(_SENTINEL)
        while len(record) < LINE_LEN:
            record.append(unanalyzed)
        for i in range(num, LINE_LEN):
            line[i] = _SENTINEL
        for i in range(num):
            record[i] = unanalyzed

        if num < 5:
            for i in range(num):
                record[i] = analyzed
            return 0
        stone = line[pos]
        inverse = (0, 2, 1)[stone]
        num -= 1
        xl = xr = pos
        while xl > 0:
            if line[xl - 1] != stone:
                break
            xl -= 1
        while xr < num:
            if line[xr + 1] != stone:
                break
            xr += 1
        left_range, right_range = xl, xr
        while left_range > 0:
            if line[left_range - 1] == inverse:
                break
            left_range -= 1
        while right_range < num:
            if line[right_range + 1] == inverse:
                break
            right_range += 1

        if right_range - left_range < 4:
            for k in range(left_range, right_range + 1):
                record[k] = analyzed
            return 0
        for k in range(xl, xr + 1):
            record[k] = analyzed
        srange = xr - xl

        if srange >= 4:
            record[pos] = self.five
            return self.five

        if srange == 3:
            leftfour = False
            if xl > 0:
                if line[xl - 1] == 0:
                    leftfour = True
            if xr < num:
                if line[xr + 1] == 0:
                    if leftfour:
                        record[pos] = self.four
                    else:
                        record[pos] = self.cFour
                else:
                    if leftfour:
                        record[pos] = self.cFour
            else:
                if leftfour:
                    record[pos] = self.cFour
            return record[pos]

        if srange == 2:
            left3 = False
            if xl > 0:
                if line[xl - 1] == 0:
                    if xl > 1 and line[xl - 2] == stone:
                        record[xl] = cFour
                        record[xl - 2] = analyzed
                    else:
                        left3 = True
                elif xr == num or line[xr + 1] != 0:
                    return 0
            if xr < num:
                if line[xr + 1] == 0:
                    if xr < num - 1 and line[xr + 2] == stone:
                        record[xr] = cFour
                        record[xr + 2] = analyzed
                    elif left3:
                        record[xr] = three
                    else:
                        record[xr] = cThree
                elif record[xl] == cFour:
                    return record[xl]
                elif left3:
                    record[pos] = cThree
            else:
                if record[xl] == cFour:
                    return record[xl]
                if left3:
                    record[pos] = cThree
            return record[pos]

        if srange == 1:
            left2 = False
            if xl > 2:
                if line[xl - 1] == 0:
                    if line[xl - 2] == stone:
                        if line[xl - 3] == stone:
                            record[xl - 3] = analyzed
                            record[xl - 2] = analyzed
                            record[xl] = cFour
                        elif line[xl - 3] == 0:
                            record[xl - 2] = analyzed
                            record[xl] = cThree
                    else:
                        left2 = True
            if xr < num:
                if line[xr + 1] == 0:
                    if xr < num - 2 and line[xr + 2] == stone:
                        if line[xr + 3] == stone:
                            record[xr + 3] = analyzed
                            record[xr + 2] = analyzed
                            record[xr] = cFour
                        elif line[xr + 3] == 0:
                            record[xr + 2] = analyzed
                            record[xr] = left2 and three or cThree
                    else:
                        if record[xl] == cFour:
                            return record[xl]
                        if record[xl] == cThree:
                            record[xl] = three
                            return record[xl]
                        if left2:
                            record[pos] = self.two
                        else:
                            record[pos] = self.cTwo
                else:
                    if record[xl] == cFour:
                        return record[xl]
                    if left2:
                        record[pos] = self.cTwo
            return record[pos]
        return 0


class Board(object):
    """Minimal board for the MCTS search (candidates = neighbours of stones)."""

    def __init__(self, board2d, current_player):
        self.__board = [row[:] for row in board2d]
        self.current_player = current_player
        self.last_move = -1
        self.availables = self._neighbor_moves()

    def _neighbor_moves(self):
        b = self.__board
        moves = []
        for r in range(SIZE):
            for c in range(SIZE):
                if b[r][c] != 0:
                    continue
                found = False
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < SIZE and 0 <= cc < SIZE and b[rr][cc] != 0:
                            found = True
                            break
                    if found:
                        break
                if found:
                    moves.append(r * SIZE + c)
        if not moves:
            moves.append((SIZE // 2) * SIZE + (SIZE // 2))
        return moves

    def clone(self):
        new = Board.__new__(Board)
        new.__board = [row[:] for row in self.__board]
        new.current_player = self.current_player
        new.last_move = self.last_move
        new.availables = list(self.availables)
        return new

    def get_2d_board(self):
        return self.__board

    def move_to_location(self, move):
        return [move // SIZE, move % SIZE]

    def get_current_player(self):
        return self.current_player

    def do_move(self, move):
        r, c = move // SIZE, move % SIZE
        self.__board[r][c] = self.current_player
        if move in self.availables:
            self.availables.remove(move)
        self.current_player = _opponent(self.current_player)
        self.last_move = move

    def game_end(self):
        if self.last_move >= 0 and self._won_at(self.last_move):
            return True, _opponent(self.current_player)
        if not self.availables:
            return True, -1
        return False, -1

    def _won_at(self, move):
        b = self.__board
        r, c = move // SIZE, move % SIZE
        stone = b[r][c]
        if stone == 0:
            return False
        for dr, dc in _DIRS:
            n = 1
            for sgn in (1, -1):
                rr, cc = r + dr * sgn, c + dc * sgn
                while 0 <= rr < SIZE and 0 <= cc < SIZE and b[rr][cc] == stone:
                    n += 1
                    rr += dr * sgn
                    cc += dc * sgn
            if n >= 5:
                return True
        return False


def _minimax_policy_value(board, evaluator):
    moves = board.availables
    b = board.get_2d_board()
    cur = board.current_player
    opp = _opponent(cur)
    movesWithScore = []
    for move in moves:
        r, c = move // SIZE, move % SIZE
        b[r][c] = cur
        score = -evaluator.evaluate(b, opp)
        movesWithScore.append((move, score))
        b[r][c] = EMPTY
    if not movesWithScore:
        return [], 0.0
    movesWithScore.sort(key=lambda e: e[1], reverse=True)
    movesSorted = [m for m, _s in movesWithScore]
    scoresSorted = [s for _m, s in movesWithScore]
    probsSorted = _softmax(scoresSorted)
    movesWithProb = list(zip(movesSorted, probsSorted))
    movesWithProb = movesWithProb[:min(5, len(movesWithProb))]
    mean = sum(scoresSorted) / len(scoresSorted)
    return movesWithProb, math.tanh(mean)


class TreeNode(object):
    def __init__(self, parent, prior_p):
        self._parent = parent
        self._children = {}
        self._n_visits = 0
        self._Q = 0
        self._u = 0
        self._P = prior_p

    def expand(self, action_priors):
        for action, prob in action_priors:
            if action not in self._children:
                self._children[action] = TreeNode(self, prob)

    def select(self, c_puct):
        return max(self._children.items(),
                   key=lambda act_node: act_node[1].get_value(c_puct))

    def update(self, leaf_value):
        self._n_visits += 1
        self._Q += 1.0 * (leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value):
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct):
        self._u = (c_puct * self._P * math.sqrt(self._parent._n_visits)
                   / (1 + self._n_visits))
        return self._Q + self._u

    def is_leaf(self):
        return self._children == {}


class MCTS(object):
    def __init__(self, c_puct=C_PUCT):
        self._root = TreeNode(None, 1.0)
        self._c_puct = c_puct
        self.board_evaluator = BoardEvaluator()

    def _playout(self, state):
        node = self._root
        while True:
            if node.is_leaf():
                break
            action, node = node.select(self._c_puct)
            state.do_move(action)
        action_probs, leaf_value = _minimax_policy_value(state, self.board_evaluator)
        end, winner = state.game_end()
        if not end:
            node.expand(action_probs)
        else:
            if winner == -1:
                leaf_value = 0.0
            else:
                leaf_value = 1.0 if winner == state.get_current_player() else -1.0
        node.update_recursive(-leaf_value)

    def get_move(self, state):
        start = time.time()
        n = 0
        while n < MAX_PLAYOUTS and (time.time() - start) < TIME_BUDGET:
            self._playout(state.clone())
            n += 1
        if not self._root._children:
            return None
        return max(self._root._children.items(),
                   key=lambda act_node: act_node[1]._n_visits)[0]


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def get_move(board, color):
    try:
        me = BLACK if color == "black" else WHITE
        if all(board[r][c] == 0 for r in range(SIZE) for c in range(SIZE)):
            return (7, 7)
        state = Board(board, me)
        mcts = MCTS()
        move = mcts.get_move(state)
        if move is not None:
            r, c = move // SIZE, move % SIZE
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
                return (r, c)
        return _first_empty(board)
    except Exception:
        return _first_empty(board)
