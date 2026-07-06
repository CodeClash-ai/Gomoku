"""Gomoku bot ported from hovanhoa/gomoku-ai (AiController.py, class `AIcontroller`).

Source: https://github.com/hovanhoa/gomoku-ai  (Ho Van Hoa)
Algorithm: a shallow *expectiminimax* ("chance node") search over the heuristic
board evaluation `ValueOfBoard` (for each of the 4 directions through a point, add
10**run_length for the player and the opponent). Each placed move leads to a chance
node that blends a max node and a min node with probability p=0.2 / (1-p), searched
to step=1 as in the original `playNextStep` call `minmaxTree(1, 0.2)`.

IMPORTANT FLAG -- the original repo has TWO move-generation modes:
  * mode == 1: `findNextPoints` calls a trained CNN (CNN.py + model/m15.ckpt) to
    propose the top-10 candidate cells. This needs TensorFlow + trained weights and is
    NOT ported (stdlib-only rung).
  * mode != 1: `findNextPoints` returns AllAviable (every empty cell). This is the
    pure-heuristic path and is what this port reproduces -- no weights needed.
Simplification: AllAviable over an empty 15x15 board makes the O(candidates^2)
chance-node search intractable, so candidates are restricted to empty cells adjacent
(radius 1) to an existing stone -- the same pruning the CNN provided. Everything else
(ValueOfBoard weights, chance-node blend, step=1, p=0.2, self.color/self.opsite roles)
is faithful.
"""

SIZE = 15


def _isChessed(board, row, col, color):
    if row >= SIZE or col >= SIZE or row < 0 or col < 0:
        return False
    return board[row][col] == color


def _checkWiner(board, point):
    row, col = point[0], point[1]
    color = board[row][col]
    for (dr1, dc1, dr2, dc2) in (
        (0, 1, 0, -1),    # horizontal
        (1, 0, -1, 0),    # vertical
        (-1, 1, 1, -1),   # positive diagonal
        (-1, -1, 1, 1),   # negative diagonal
    ):
        length = 1
        d1 = d2 = True
        for i in range(4):
            if d1 and _isChessed(board, row + dr1 * (i + 1), col + dc1 * (i + 1), color):
                length += 1
            else:
                d1 = False
            if d2 and _isChessed(board, row + dr2 * (i + 1), col + dc2 * (i + 1), color):
                length += 1
            else:
                d2 = False
            if not d1 and not d2:
                break
        if length >= 5:
            return True
    return False


def _ValueOfBoard(color, board, point):
    row, col = point[0], point[1]
    value = 0
    for (dr1, dc1, dr2, dc2) in (
        (0, 1, 0, -1),
        (1, 0, -1, 0),
        (-1, 1, 1, -1),
        (-1, -1, 1, 1),
    ):
        length = 1
        d1 = d2 = True
        for i in range(4):
            if d1 and _isChessed(board, row + dr1 * (i + 1), col + dc1 * (i + 1), color):
                length += 1
            else:
                d1 = False
            if d2 and _isChessed(board, row + dr2 * (i + 1), col + dc2 * (i + 1), color):
                length += 1
            else:
                d2 = False
            if not d1 and not d2:
                break
        value += 10 ** length
    return value


class _AIController:
    def __init__(self, me, opp):
        self.color = me
        self.opsite = opp
        self.node = 0

    def findNextPoints(self):
        # Faithful path is mode != 1 (AllAviable); pruned to neighbours of stones.
        result = []
        for r in range(SIZE):
            for c in range(SIZE):
                if self.board[r][c] == 0 and self._hasNeighbor(r, c):
                    result.append([r, c])
        return result

    def _hasNeighbor(self, r, c):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < SIZE and 0 <= cc < SIZE and self.board[rr][cc] != 0:
                    return True
        return False

    def Evaluate(self, board, point):
        color = board[point[0]][point[1]]
        o_color = 1 if color == 2 else 2
        playerValue = _ValueOfBoard(color, board, point)
        enmyValue = _ValueOfBoard(o_color, board, point)
        value = playerValue + enmyValue
        if board[point[0]][point[1]] == self.color:
            return value
        elif board[point[0]][point[1]] == self.opsite:
            return value * -1
        return 0

    def minmaxTree(self, step, probailty):
        self.node = 0
        nextPoints = self.findNextPoints()
        if not nextPoints:
            return None
        best = -30000000
        bestPoint = nextPoints[0]
        for point in nextPoints:
            self.board[point[0]][point[1]] = self.color
            self.leftPos -= 1
            value = self.chanceNode(step, probailty, point)
            if best < value:
                best = value
                bestPoint = [point[0], point[1]]
            self.board[point[0]][point[1]] = 0
            self.leftPos += 1
        return bestPoint

    def chanceNode(self, step, probailty, point):
        if self.board[point[0]][point[1]] == self.color:
            max_pro = probailty
            min_pro = (1 - probailty)
        else:
            max_pro = (1 - probailty)
            min_pro = probailty
        self.node += 1
        if _checkWiner(self.board, point):
            return 1000000 if self.board[point[0]][point[1]] == self.color else -1000000
        if self.leftPos == 0:
            return 0
        if step == 0:
            return self.Evaluate(self.board, point)
        return (max_pro * self.maxNode(self.board, step - 1, probailty)
                + min_pro * self.minNode(self.board, step - 1, probailty))

    def minNode(self, board, step, probailty):
        nextColor = self.opsite
        nextPoints = self.findNextPoints()
        best = 30000000
        for point in nextPoints:
            board[point[0]][point[1]] = nextColor
            self.leftPos -= 1
            value = self.chanceNode(step, probailty, point)
            if best > value:
                best = value
            board[point[0]][point[1]] = 0
            self.leftPos += 1
        return best

    def maxNode(self, board, step, probailty):
        nextPoints = self.findNextPoints()
        best = -300000
        for point in nextPoints:
            board[point[0]][point[1]] = self.color
            self.leftPos -= 1
            value = self.chanceNode(step, probailty, point)
            if best < value:
                best = value
            board[point[0]][point[1]] = 0
            self.leftPos += 1
        return best

    def playNextStep(self, board):
        self.board = board
        self.leftPos = sum(1 for r in range(SIZE) for c in range(SIZE)
                           if board[r][c] == 0)
        return self.minmaxTree(1, 0.2)


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1
        if all(board[r][c] == 0 for r in range(SIZE) for c in range(SIZE)):
            return (7, 7)
        b = [row[:] for row in board]
        ai = _AIController(me, opp)
        best = ai.playNextStep(b)
        if best is not None:
            r, c = best[0], best[1]
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
                return (r, c)
        return _first_empty(board)
    except Exception:
        return _first_empty(board)
