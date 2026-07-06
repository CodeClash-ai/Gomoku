"""Gomoku bot ported from marblexu/PythonGobang (ChessAI.py, class `ChessAI`).

Source: https://github.com/marblexu/PythonGobang  (marblexu)
Algorithm: iterative-deepening negamax with alpha-beta pruning (AI_SEARCH_DEPTH=4,
plies 2 then 4). Moves are generated only next to existing stones and ordered by a
per-point threat score; threat-based shortcuts return five/four candidate sets early,
and deeper plies consider only three-or-better moves. The static evaluation classifies
every line into shape types (FIVE / LIVE_FOUR / CHONG_FOUR / LIVE_THREE / SLEEP_THREE /
LIVE_TWO / SLEEP_TWO) via analysisLine1 and scores them with getScore / getPointScore.

Board layout matches the arena's board[row][col] (source indexes board[y][x] with
y=row, x=col), so 0/1/2 values are used directly; the chosen (x, y) is returned as
(row, col).

Simplifications:
  * Zobrist transposition cache dropped (pure memoization -- does not change the move
    chosen, only speed). AI_LIMITED_MOVE_NUM candidate cap kept at 20.
  * pygame GUI / GameMap dependency and the unused alternative analysisLine/checkType
    code path removed. All evaluation weights, shape logic and search depth are faithful.
"""

SIZE = 15
AI_SEARCH_DEPTH = 4
AI_LIMITED_MOVE_NUM = 20

CHESS_TYPE_NUM = 8
# indices into the per-line shape-count arrays
SLEEP_TWO, LIVE_TWO, SLEEP_THREE, LIVE_THREE = 1, 2, 3, 4
CHONG_FOUR, LIVE_FOUR, LIVE_FIVE = 5, 6, 7

FIVE = LIVE_FIVE
FOUR, THREE, TWO = LIVE_FOUR, LIVE_THREE, LIVE_TWO
SFOUR, STHREE, STWO = CHONG_FOUR, SLEEP_THREE, SLEEP_TWO

SCORE_MAX = 0x7fffffff
SCORE_MIN = -1 * SCORE_MAX
SCORE_FIVE, SCORE_FOUR, SCORE_SFOUR = 100000, 10000, 1000
SCORE_THREE, SCORE_STHREE, SCORE_TWO, SCORE_STWO = 100, 10, 8, 2


class ChessAI:
    def __init__(self, chess_len):
        self.len = chess_len
        self.record = [[[0, 0, 0, 0] for _x in range(chess_len)] for _y in range(chess_len)]
        self.count = [[0 for _x in range(CHESS_TYPE_NUM)] for _i in range(2)]
        self.pos_score = [[(7 - max(abs(x - 7), abs(y - 7))) for x in range(chess_len)]
                          for y in range(chess_len)]
        self.number = 0

    def reset(self):
        for y in range(self.len):
            for x in range(self.len):
                for i in range(4):
                    self.record[y][x][i] = 0
        for i in range(len(self.count)):
            for j in range(len(self.count[0])):
                self.count[i][j] = 0

    def set(self, board, x, y, turn):
        self.number += 1
        board[y][x] = turn

    def remove(self, board, x, y, turn):
        self.number -= 1
        board[y][x] = 0

    def evaluatePointScore(self, board, x, y, mine, opponent):
        for i in range(len(self.count)):
            for j in range(len(self.count[0])):
                self.count[i][j] = 0
        board[y][x] = mine
        self.evaluatePoint(board, x, y, mine, opponent, self.count[mine - 1])
        mine_count = self.count[mine - 1]
        board[y][x] = opponent
        self.evaluatePoint(board, x, y, opponent, mine, self.count[opponent - 1])
        opponent_count = self.count[opponent - 1]
        board[y][x] = 0
        mscore = self.getPointScore(mine_count)
        oscore = self.getPointScore(opponent_count)
        return (mscore, oscore)

    def hasNeighbor(self, board, x, y, radius):
        start_x, end_x = (x - radius), (x + radius)
        start_y, end_y = (y - radius), (y + radius)
        for i in range(start_y, end_y + 1):
            for j in range(start_x, end_x + 1):
                if 0 <= i < self.len and 0 <= j < self.len:
                    if board[i][j] != 0:
                        return True
        return False

    def genmove1(self, board, turn, only_threes=False):
        fives = []
        mfours, ofours = [], []
        msfours, osfours = [], []
        if turn == 1:
            mine, opponent = 1, 2
        else:
            mine, opponent = 2, 1
        moves = []
        for y in range(self.len):
            for x in range(self.len):
                if board[y][x] == 0 and self.hasNeighbor(board, x, y, 1):
                    mscore, oscore = self.evaluatePointScore(board, x, y, mine, opponent)
                    point = (max(mscore, oscore), x, y)
                    if only_threes and point[0] < SCORE_THREE:
                        continue
                    if mscore >= SCORE_FIVE or oscore >= SCORE_FIVE:
                        fives.append(point)
                    elif mscore >= SCORE_FOUR:
                        mfours.append(point)
                    elif oscore >= SCORE_FOUR:
                        ofours.append(point)
                    elif mscore >= SCORE_SFOUR:
                        msfours.append(point)
                    elif oscore >= SCORE_SFOUR:
                        osfours.append(point)
                    moves.append(point)
        if len(fives) > 0:
            return fives
        if len(mfours) > 0:
            return mfours
        if len(ofours) > 0:
            if len(msfours) == 0:
                return ofours
            else:
                return ofours + msfours
        moves.sort(reverse=True)
        if only_threes:
            return moves
        if self.maxdepth > 2 and len(moves) > AI_LIMITED_MOVE_NUM:
            moves = moves[:AI_LIMITED_MOVE_NUM]
        return moves

    def __search(self, board, turn, depth, alpha=SCORE_MIN, beta=SCORE_MAX):
        score = self.evaluate(board, turn)
        if depth <= 0 or abs(score) >= SCORE_FIVE:
            return score
        only_threes = False
        if self.number >= 10 and (self.maxdepth - depth) > 1:
            only_threes = True
        elif (self.maxdepth - depth) > 3:
            only_threes = True
        moves = self.genmove1(board, turn, only_threes)
        bestmove = None
        for _dump, x, y in moves:
            self.set(board, x, y, turn)
            op_turn = 2 if turn == 1 else 1
            score = -self.__search(board, op_turn, depth - 1, -beta, -alpha)
            self.remove(board, x, y, turn)
            if score > alpha:
                alpha = score
                bestmove = (x, y)
                if alpha >= beta:
                    break
        if depth == self.maxdepth and bestmove:
            self.bestmove = bestmove
        return alpha

    def search(self, board, turn, depth=4):
        if self.number == 0:
            return 0, 7, 7
        if self.number <= 6:
            depth = 4
        self.bestmove = None
        score = 0
        for i in range(2, depth + 1, 2):
            self.maxdepth = i
            self.bestmove = None
            score = self.__search(board, turn, i)
            if abs(score) >= SCORE_FIVE:
                break
        x, y = self.bestmove
        return score, x, y

    def findBestChess(self, board, turn):
        score, x, y = self.search(board, turn, AI_SEARCH_DEPTH)
        return (x, y)

    def evaluate(self, board, turn):
        return self.__evaluate(board, turn)

    def getPointScore(self, count):
        score = 0
        if count[FIVE] > 0:
            return SCORE_FIVE
        if count[FOUR] > 0:
            return SCORE_FOUR
        if count[SFOUR] > 0:
            score += count[SFOUR] * SCORE_SFOUR
        if count[THREE] > 1:
            score += 5 * SCORE_THREE
        elif count[THREE] > 0:
            score += SCORE_THREE
        if count[STHREE] > 0:
            score += count[STHREE] * SCORE_STHREE
        if count[TWO] > 0:
            score += count[TWO] * SCORE_TWO
        if count[STWO] > 0:
            score += count[STWO] * SCORE_STWO
        return score

    def getScore(self, mine_count, opponent_count):
        mscore, oscore = 0, 0
        if mine_count[FIVE] > 0:
            return (SCORE_FIVE, 0)
        if opponent_count[FIVE] > 0:
            return (0, SCORE_FIVE)
        if mine_count[SFOUR] >= 2:
            mine_count[FOUR] += 1
        if opponent_count[SFOUR] >= 2:
            opponent_count[FOUR] += 1
        if mine_count[FOUR] > 0:
            return (9050, 0)
        if mine_count[SFOUR] > 0:
            return (9040, 0)
        if opponent_count[FOUR] > 0:
            return (0, 9030)
        if opponent_count[SFOUR] > 0 and opponent_count[THREE] > 0:
            return (0, 9020)
        if mine_count[THREE] > 0 and opponent_count[SFOUR] == 0:
            return (9010, 0)
        if (opponent_count[THREE] > 1 and mine_count[THREE] == 0
                and mine_count[STHREE] == 0):
            return (0, 9000)
        if opponent_count[SFOUR] > 0:
            oscore += 400
        if mine_count[THREE] > 1:
            mscore += 500
        elif mine_count[THREE] > 0:
            mscore += 100
        if opponent_count[THREE] > 1:
            oscore += 2000
        elif opponent_count[THREE] > 0:
            oscore += 400
        if mine_count[STHREE] > 0:
            mscore += mine_count[STHREE] * 10
        if opponent_count[STHREE] > 0:
            oscore += opponent_count[STHREE] * 10
        if mine_count[TWO] > 0:
            mscore += mine_count[TWO] * 6
        if opponent_count[TWO] > 0:
            oscore += opponent_count[TWO] * 6
        if mine_count[STWO] > 0:
            mscore += mine_count[STWO] * 2
        if opponent_count[STWO] > 0:
            oscore += opponent_count[STWO] * 2
        return (mscore, oscore)

    def __evaluate(self, board, turn):
        self.reset()
        if turn == 1:
            mine, opponent = 1, 2
        else:
            mine, opponent = 2, 1
        for y in range(self.len):
            for x in range(self.len):
                if board[y][x] == mine:
                    self.evaluatePoint(board, x, y, mine, opponent)
                elif board[y][x] == opponent:
                    self.evaluatePoint(board, x, y, opponent, mine)
        mine_count = self.count[mine - 1]
        opponent_count = self.count[opponent - 1]
        mscore, oscore = self.getScore(mine_count, opponent_count)
        return mscore - oscore

    def evaluatePoint(self, board, x, y, mine, opponent, count=None):
        dir_offset = [(1, 0), (0, 1), (1, 1), (1, -1)]
        ignore_record = True
        if count is None:
            count = self.count[mine - 1]
            ignore_record = False
        for i in range(4):
            if self.record[y][x][i] == 0 or ignore_record:
                self.analysisLine1(board, x, y, i, dir_offset[i], mine, opponent, count)

    def getLine(self, board, x, y, dir_offset, mine, opponent):
        line = [0 for _i in range(9)]
        tmp_x = x + (-5 * dir_offset[0])
        tmp_y = y + (-5 * dir_offset[1])
        for i in range(9):
            tmp_x += dir_offset[0]
            tmp_y += dir_offset[1]
            if (tmp_x < 0 or tmp_x >= self.len or tmp_y < 0 or tmp_y >= self.len):
                line[i] = opponent  # out of range counts as opponent stone
            else:
                line[i] = board[tmp_y][tmp_x]
        return line

    def analysisLine1(self, board, x, y, dir_index, dir, mine, opponent, count):
        def setRecord(self, x, y, left, right, dir_index, dir_offset):
            tmp_x = x + (-5 + left) * dir_offset[0]
            tmp_y = y + (-5 + left) * dir_offset[1]
            for i in range(left, right + 1):
                tmp_x += dir_offset[0]
                tmp_y += dir_offset[1]
                self.record[tmp_y][tmp_x][dir_index] = 1

        empty = 0
        left_idx, right_idx = 4, 4
        line = self.getLine(board, x, y, dir, mine, opponent)

        while right_idx < 8:
            if line[right_idx + 1] != mine:
                break
            right_idx += 1
        while left_idx > 0:
            if line[left_idx - 1] != mine:
                break
            left_idx -= 1

        left_range, right_range = left_idx, right_idx
        while right_range < 8:
            if line[right_range + 1] == opponent:
                break
            right_range += 1
        while left_range > 0:
            if line[left_range - 1] == opponent:
                break
            left_range -= 1

        chess_range = right_range - left_range + 1
        if chess_range < 5:
            setRecord(self, x, y, left_range, right_range, dir_index, dir)
            return

        setRecord(self, x, y, left_idx, right_idx, dir_index, dir)
        m_range = right_idx - left_idx + 1

        if m_range == 5:
            count[FIVE] += 1

        if m_range == 4:
            left_empty = right_empty = False
            if line[left_idx - 1] == empty:
                left_empty = True
            if line[right_idx + 1] == empty:
                right_empty = True
            if left_empty and right_empty:
                count[FOUR] += 1
            elif left_empty or right_empty:
                count[SFOUR] += 1

        if m_range == 3:
            left_empty = right_empty = False
            left_four = right_four = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:  # MXMMM
                    setRecord(self, x, y, left_idx - 2, left_idx - 1, dir_index, dir)
                    count[SFOUR] += 1
                    left_four = True
                left_empty = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:  # MMMXM
                    setRecord(self, x, y, right_idx + 1, right_idx + 2, dir_index, dir)
                    count[SFOUR] += 1
                    right_four = True
                right_empty = True
            if left_four or right_four:
                pass
            elif left_empty and right_empty:
                if chess_range > 5:  # XMMMXX, XXMMMX
                    count[THREE] += 1
                else:  # PXMMMXP
                    count[STHREE] += 1
            elif left_empty or right_empty:  # PMMMX, XMMMP
                count[STHREE] += 1

        if m_range == 2:
            left_empty = right_empty = False
            left_three = right_three = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:
                    setRecord(self, x, y, left_idx - 2, left_idx - 1, dir_index, dir)
                    if line[left_idx - 3] == empty:
                        if line[right_idx + 1] == empty:  # XMXMMX
                            count[THREE] += 1
                        else:  # XMXMMP
                            count[STHREE] += 1
                        left_three = True
                    elif line[left_idx - 3] == opponent:  # PMXMMX
                        if line[right_idx + 1] == empty:
                            count[STHREE] += 1
                            left_three = True
                left_empty = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:
                    if line[right_idx + 3] == mine:  # MMXMM
                        setRecord(self, x, y, right_idx + 1, right_idx + 2, dir_index, dir)
                        count[SFOUR] += 1
                        right_three = True
                    elif line[right_idx + 3] == empty:
                        if left_empty:  # XMMXMX
                            count[THREE] += 1
                        else:  # PMMXMX
                            count[STHREE] += 1
                        right_three = True
                    elif left_empty:  # XMMXMP
                        count[STHREE] += 1
                        right_three = True
                right_empty = True
            if left_three or right_three:
                pass
            elif left_empty and right_empty:  # XMMX
                count[TWO] += 1
            elif left_empty or right_empty:  # PMMX, XMMP
                count[STWO] += 1

        if m_range == 1:
            left_empty = right_empty = False
            if line[left_idx - 1] == empty:
                if line[left_idx - 2] == mine:
                    if line[left_idx - 3] == empty:
                        if line[right_idx + 1] == opponent:  # XMXMP
                            count[STWO] += 1
                left_empty = True
            if line[right_idx + 1] == empty:
                if line[right_idx + 2] == mine:
                    if line[right_idx + 3] == empty:
                        if left_empty:  # XMXMX
                            count[TWO] += 1
                        else:  # PMXMX
                            count[STWO] += 1
                elif line[right_idx + 2] == empty:
                    if line[right_idx + 3] == mine and line[right_idx + 4] == empty:  # XMXXMX
                        count[TWO] += 1
        return


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        if all(board[r][c] == 0 for r in range(SIZE) for c in range(SIZE)):
            return (7, 7)
        b = [row[:] for row in board]
        ai = ChessAI(SIZE)
        ai.number = sum(1 for r in range(SIZE) for c in range(SIZE) if board[r][c] != 0)
        x, y = ai.findBestChess(b, me)  # source coords: x=col, y=row
        r, c = y, x
        if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
            return (r, c)
        return _first_empty(board)
    except Exception:
        return _first_empty(board)
