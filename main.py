"""Gomoku bot ported from github.com/junxiaosong/AlphaZero_Gomoku (author: Junxiao Song).

Algorithm: PURE Monte-Carlo Tree Search (UCT) — from `mcts_pure.py` ONLY, NOT
the AlphaZero neural-net variant. Uniform priors, random rollouts to terminal,
UCB1/PUCT selection (`Q + c_puct * P * sqrt(N_parent)/(1+N)`), pick the most
visited child.

Faithful port of `TreeNode` / `MCTS` / rollout from `mcts_pure.py` plus the
`Board` (states dict, `do_move`, `has_a_winner`, `game_end`) from `game.py`.
numpy replaced with pure-Python (`math.sqrt`, `random`). Simplifications (noted):
  * board fixed to 15x15, win = 5-in-row;
  * `availables` restricted to empties within radius 2 of an existing stone
    (huge rollout speedup on a 15x15 board; a standard pure-MCTS pruning);
  * n_playout capped at 2000 AND bounded by an ~0.8s wall-clock budget so a
    move always returns quickly (original default was 10000);
  * added an immediate win / block pre-check for safety and speed.
c_puct=5 and the most-visited-child move rule are unchanged.
"""

import copy
import math
import random
import time

SIZE = 15
N_IN_ROW = 5
C_PUCT = 5
N_PLAYOUT = 2000
TIME_BUDGET = 0.8
ROLLOUT_LIMIT = 400
NEIGHBOR_RADIUS = 2

_DIRS4 = [(1, 0), (0, 1), (1, 1), (1, -1)]


class Board(object):
    def __init__(self, grid, start_player):
        self.width = SIZE
        self.height = SIZE
        self.n_in_row = N_IN_ROW
        self.players = [1, 2]
        self.states = {}
        for r in range(SIZE):
            for c in range(SIZE):
                if grid[r][c] != 0:
                    self.states[r * SIZE + c] = grid[r][c]
        self.current_player = start_player
        self.availables = self._neighbor_availables()
        self.last_move = -1

    def _neighbor_availables(self):
        if not self.states:
            return [SIZE // 2 * SIZE + SIZE // 2]
        near = set()
        for m in self.states:
            r, c = m // SIZE, m % SIZE
            for dr in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
                for dc in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < SIZE and 0 <= cc < SIZE:
                        m2 = rr * SIZE + cc
                        if m2 not in self.states:
                            near.add(m2)
        return list(near)

    def do_move(self, move):
        self.states[move] = self.current_player
        if move in self.availables:
            self.availables.remove(move)
        # extend frontier around the just-played stone
        r, c = move // SIZE, move % SIZE
        for dr in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
            for dc in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < SIZE and 0 <= cc < SIZE:
                    m2 = rr * SIZE + cc
                    if m2 not in self.states and m2 not in self.availables:
                        self.availables.append(m2)
        self.current_player = (
            self.players[0] if self.current_player == self.players[1] else self.players[1]
        )
        self.last_move = move

    def has_a_winner(self):
        states = self.states
        n = self.n_in_row
        if len(states) < n * 2 - 1:
            return False, -1
        for m, player in states.items():
            r, c = m // SIZE, m % SIZE
            for dr, dc in _DIRS4:
                cnt = 1
                rr, cc = r + dr, c + dc
                while 0 <= rr < SIZE and 0 <= cc < SIZE and states.get(rr * SIZE + cc) == player:
                    cnt += 1
                    rr += dr
                    cc += dc
                if cnt >= n:
                    return True, player
        return False, -1

    def game_end(self):
        win, winner = self.has_a_winner()
        if win:
            return True, winner
        if not self.availables:
            return True, -1
        return False, -1

    def get_current_player(self):
        return self.current_player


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
        return max(self._children.items(), key=lambda an: an[1].get_value(c_puct))

    def update(self, leaf_value):
        self._n_visits += 1
        self._Q += 1.0 * (leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value):
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct):
        self._u = c_puct * self._P * math.sqrt(self._parent._n_visits) / (1 + self._n_visits)
        return self._Q + self._u

    def is_leaf(self):
        return self._children == {}

    def is_root(self):
        return self._parent is None


def _policy_value_fn(board):
    n = len(board.availables)
    if n == 0:
        return [], 0
    p = 1.0 / n
    return [(a, p) for a in board.availables], 0


def _rollout_policy_fn(board):
    return [(a, random.random()) for a in board.availables]


class MCTS(object):
    def __init__(self, c_puct=C_PUCT, n_playout=N_PLAYOUT):
        self._root = TreeNode(None, 1.0)
        self._c_puct = c_puct
        self._n_playout = n_playout

    def _playout(self, state):
        node = self._root
        while True:
            if node.is_leaf():
                break
            action, node = node.select(self._c_puct)
            state.do_move(action)
        action_probs, _ = _policy_value_fn(state)
        end, winner = state.game_end()
        if not end:
            node.expand(action_probs)
        leaf_value = self._evaluate_rollout(state)
        node.update_recursive(-leaf_value)

    def _evaluate_rollout(self, state, limit=ROLLOUT_LIMIT):
        player = state.get_current_player()
        winner = -1
        for _ in range(limit):
            end, winner = state.game_end()
            if end:
                break
            action_probs = _rollout_policy_fn(state)
            if not action_probs:
                break
            max_action = max(action_probs, key=lambda x: x[1])[0]
            state.do_move(max_action)
        if winner == -1:
            return 0
        return 1 if winner == player else -1

    def get_move(self, state):
        deadline = time.time() + TIME_BUDGET
        for n in range(self._n_playout):
            state_copy = copy.deepcopy(state)
            self._playout(state_copy)
            if n % 32 == 0 and time.time() > deadline:
                break
        if not self._root._children:
            return state.availables[0]
        return max(self._root._children.items(), key=lambda an: an[1]._n_visits)[0]


def _wins_now(grid, r, c, stone):
    for dr, dc in _DIRS4:
        cnt = 1
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while 0 <= rr < SIZE and 0 <= cc < SIZE and grid[rr][cc] == stone:
                cnt += 1
                rr += dr * sgn
                cc += dc * sgn
        if cnt >= N_IN_ROW:
            return True
    return False


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1

        occupied = any(board[r][c] != 0 for r in range(SIZE) for c in range(SIZE))
        if not occupied:
            return (SIZE // 2, SIZE // 2)

        # candidate empties near stones
        cands = []
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] != 0:
                    continue
                near = False
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < SIZE and 0 <= cc < SIZE and board[rr][cc] != 0:
                            near = True
                if near:
                    cands.append((r, c))
        # win now
        for (r, c) in cands:
            if _wins_now(board, r, c, me):
                return (r, c)
        # block now
        for (r, c) in cands:
            if _wins_now(board, r, c, opp):
                return (r, c)

        b = Board(board, start_player=me)
        mcts = MCTS()
        move = mcts.get_move(b)
        r, c = move // SIZE, move % SIZE
        if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
            return (r, c)
        if cands:
            return cands[0]
    except Exception:
        pass
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
