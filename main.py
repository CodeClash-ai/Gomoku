"""Gomoku bot ported from TsrmKumoko/gomoku_mcts (board.py + tree.py).

Source: https://github.com/TsrmKumoko/gomoku_mcts  (author: TsrmKumoko)
Algorithm: plain Monte-Carlo Tree Search (UCT). Selection uses UCB1
(exploit = value/visits, explore = sqrt(2*ln(N)/n)); unvisited children are
chosen at random first; expansion adds all "adjacent vacancies" (empty cells
within chebyshev distance 1 of a stone); rollout plays uniformly-random legal
moves among adjacent vacancies until the game ends; the reward is
back-propagated with sign flips. The final move is the root child with the
most visits.

Faithful to the source: the ChessBoard win detector / adjacent-vacancy
generation, the UCB1 selection, random rollout and visit-count move choice.

Simplifications:
  * numpy -> math (sqrt/log). No numpy/os I/O.
  * The persistent search tree across turns is dropped; get_move is stateless
    and builds a fresh tree from the current board each call.
  * `max_searches` capped at 800 iterations (source default 10000) for speed.
  * Board fixed to 15x15, win length 5.
"""

import math
import random

SIZE = 15
WIN_LEN = 5
MAX_SEARCHES = 800
_ROLLOUT_CAP = 60  # safety cap on rollout length


class _Board:
    def __init__(self):
        self.size = SIZE
        self.win_len = WIN_LEN
        self.board = [[0] * SIZE for _ in range(SIZE)]
        self.moves = []
        self.now_playing = 1
        self.winner = 0

    def clone_from(self, cells, now_playing):
        self.board = [row[:] for row in cells]
        self.moves = []
        self.now_playing = now_playing
        self.winner = 0

    def is_legal(self, move):
        i, j = move
        return 0 <= i < self.size and 0 <= j < self.size and self.board[i][j] == 0

    def play_stone(self, move):
        if self.is_legal(move):
            self.board[move[0]][move[1]] = self.now_playing
            self.moves.append(move)
            self.now_playing = -self.now_playing

    def adjacent_vacancies(self):
        vacancies = set()
        bias = range(-1, 2)
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] != 0:
                    for i in bias:
                        if not (0 <= r - i < self.size):
                            continue
                        for j in bias:
                            if not (0 <= c - j < self.size):
                                continue
                            if self.board[r - i][c - j] == 0:
                                vacancies.add((r - i, c - j))
        return vacancies

    def is_ended(self):
        if not self.moves:
            return False
        loc_i, loc_j = self.moves[-1]
        color = -self.now_playing
        sgn_i = [1, 0, 1, 1]
        sgn_j = [0, 1, 1, -1]
        for it in range(4):
            length = 0
            prm1 = loc_i if sgn_i[it] == 1 else loc_j
            prm2 = loc_j if sgn_j[it] == 1 else (loc_i if sgn_j[it] == 0 else self.size - 1 - loc_j)
            lo = min(prm1, prm2)
            hi = max(prm1, prm2)
            start_bias = -lo if lo < self.win_len - 1 else -self.win_len + 1
            end_bias = self.size - 1 - hi if hi > self.size - self.win_len else self.win_len - 1
            for k in range(start_bias, end_bias + 1):
                stone = self.board[loc_i + k * sgn_i[it]][loc_j + k * sgn_j[it]]
                if (color > 0 and stone > 0) or (color < 0 and stone < 0):
                    length += 1
                else:
                    length = 0
                if length == self.win_len:
                    self.winner = 1 if color > 0 else -1
                    return True
        if len(self.moves) == self.size ** 2:
            return True
        return False


class _Node:
    __slots__ = ("parent", "color", "move", "value", "visits", "children")

    def __init__(self, parent=None, color=-1, move=()):
        self.parent = parent
        self.color = color
        self.move = move
        self.value = 0
        self.visits = 0
        self.children = []


class _Agent:
    def __init__(self, cells, root_color):
        # root_color = color of the stone last played (so children play -root_color)
        self.root = _Node(color=root_color)
        self.current_node = self.root
        self.root_cells = cells
        self.root_now_playing = -root_color
        self.board = _Board()

    def _reset_board(self):
        self.board.clone_from(self.root_cells, self.root_now_playing)

    def visit(self, node):
        self.current_node = node
        self.current_node.visits += 1
        if node.move:
            self.board.play_stone(node.move)

    def chosen_child(self):
        zero = [c for c in self.current_node.children if c.visits == 0]
        if zero:
            return random.choice(zero)
        total = sum(c.visits for c in self.current_node.children)
        best = None
        best_ucb = -1e18
        for c in self.current_node.children:
            ucb = c.value / c.visits + math.sqrt(2 * math.log(total) / c.visits)
            if ucb > best_ucb:
                best_ucb = ucb
                best = c
        return best

    def best_child(self):
        return max(self.current_node.children, key=lambda c: c.visits)

    def expand(self):
        if self.current_node.children:
            return
        for move in self.board.adjacent_vacancies():
            self.current_node.children.append(
                _Node(self.current_node, -self.current_node.color, move))

    def roll_out(self):
        steps = 0
        while not self.board.is_ended() and steps < _ROLLOUT_CAP:
            vac = self.board.adjacent_vacancies()
            if not vac:
                break
            self.board.play_stone(random.choice(list(vac)))
            steps += 1
        if self.board.winner == self.current_node.color:
            return 1
        elif self.board.winner == -self.current_node.color:
            return -1
        return 0

    def back_propagate(self, reward):
        while self.current_node.parent is not None:
            self.current_node.value += reward
            self.current_node = self.current_node.parent
            reward = -reward

    def search(self, iterations):
        self.root.visits += 1
        for _ in range(iterations):
            self._reset_board()
            self.current_node = self.root
            while self.current_node.children and not self.board.is_ended():
                self.visit(self.chosen_child())
            if self.current_node.visits > 0 and not self.board.is_ended():
                self.expand()
                if self.current_node.children:
                    self.visit(self.chosen_child())
            self.back_propagate(self.roll_out())
        if not self.root.children:
            return None
        self.current_node = self.root
        return self.best_child().move


def _fallback(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (SIZE // 2, SIZE // 2)


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        # remap to +1 (me) / -1 (opp); root_color = last player = -me_sign
        cells = [[0] * SIZE for _ in range(SIZE)]
        empty = True
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v != 0:
                    empty = False
                    cells[r][c] = 1 if v == me else -1
        if empty:
            return (SIZE // 2, SIZE // 2)

        # in internal repr I always play +1, so last mover played -1
        agent = _Agent(cells, root_color=-1)
        mv = agent.search(MAX_SEARCHES)
        if mv is not None and 0 <= mv[0] < SIZE and 0 <= mv[1] < SIZE and board[mv[0]][mv[1]] == 0:
            return (mv[0], mv[1])
        return _fallback(board)
    except Exception:
        try:
            return _fallback(board)
        except Exception:
            return (SIZE // 2, SIZE // 2)
