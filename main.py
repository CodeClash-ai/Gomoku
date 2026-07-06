"""Gomoku bot ported from Russell-A/gomoku-ai (the `minimax` variant).

Source: https://github.com/Russell-A/gomoku-ai  (author: Russell-A)
Algorithm: alpha-beta minimax over a threat/shape evaluation, plus a
depth-limited "kill" (VCF/VCT-style forced-win) search. The engine plays a
Gomocup/piskvork brain; this port lifts the core board->move logic out of
`example.py`, `Node.py`, `Threat.py` and `util.py` and drops the protocol I/O.

Faithful to the source: the `chessdic` shape-pattern table, the `Threat`
detector (seek7 over a 7-cell window in 4 directions), `Node.evaluate`, the
threat-forced + heuristic-sorted successor generation (branch=3, attack
branch=2), the alpha-beta search and the kill search (depth 6).

Simplifications / dropped features:
  * Dropped the Zobrist hash + transposition table (StateDict/find_KillDict
    memoization) — recompute from the board each turn; correctness unchanged.
  * The persistent kill dictionary across turns is dropped; get_move is
    stateless and recomputes the kill search each call.
  * `Threat` is recomputed from scratch per node instead of the incremental
    `update()` — the source notes these are equivalent.
  * Board fixed to 15x15. Main minimax depth lowered from 5 to 4 (kept the
    forced-win kill search at depth 6) to stay fast in pure Python, since the
    per-node full-board threat recompute is costlier than the source's
    incremental threat update.

Internal convention (matching the source): my stones == 1, opponent == 2, and
the evaluation favours player 1 (positive == good for me).
"""

SIZE = 15

# ---------------------------------------------------------------------------
# Shape pattern table (Threat.chessdic), copied verbatim from the source.
# Key: 7-cell window (2 before + stone + 4 after), values remapped so 3 -> any.
# Entry: (level, attack_point_indices[, defend_point_indices])
# levels: 1=live2/gap, 2=sleep3, 3=live3, 4=sleep4, 5=live4, 6=five
# ---------------------------------------------------------------------------
chessdic = {}
chessdic[(2, 0, 1, 1, 0, 0, 0)] = (1, (4, 5))
chessdic[(0, 0, 1, 1, 0, 0, 2)] = (1, (0, 1, 4))
chessdic[(0, 0, 1, 1, 0, 0, 0)] = (1, (0, 1, 4, 5))
chessdic[(0, 0, 1, 0, 1, 0, 0)] = (1, (1, 3, 5))
chessdic[(2, 0, 1, 0, 1, 0, 0)] = (1, (3, 5))
chessdic[(0, 0, 1, 0, 1, 0, 2)] = (1, (1, 3))
chessdic[(3, 0, 1, 0, 0, 1, 0)] = (1, (3, 4), (1, 6))
chessdic[(0, 0, 1, 1, 0, 2, 3)] = (1, (0, 1))
chessdic[(2, 0, 1, 1, 1, 0, 2)] = (2, (1, 5))
chessdic[(3, 2, 1, 1, 1, 0, 0)] = (2, (5, 6))
chessdic[(0, 0, 1, 1, 1, 2, 3)] = (2, (0, 1))
chessdic[(3, 2, 1, 1, 0, 1, 0)] = (2, (4, 6))
chessdic[(3, 3, 1, 0, 1, 0, 1)] = (2, (3, 5))
chessdic[(3, 2, 1, 0, 1, 1, 0)] = (2, (3, 6))
chessdic[(3, 0, 1, 0, 1, 1, 2)] = (2, (1, 3))
chessdic[(3, 0, 1, 1, 0, 1, 2)] = (2, (1, 4))
chessdic[(3, 3, 1, 1, 0, 0, 1)] = (2, (4, 5))
chessdic[(3, 3, 1, 0, 0, 1, 1)] = (2, (3, 4))
chessdic[(2, 0, 1, 1, 1, 0, 0)] = (3, (5,), (1, 6))
chessdic[(0, 0, 1, 1, 1, 0, 0)] = (3, (1, 5))
chessdic[(0, 0, 1, 1, 1, 0, 2)] = (3, (1,), (0, 5))
chessdic[(3, 0, 1, 1, 0, 1, 0)] = (3, (4,), (1, 6))
chessdic[(3, 0, 1, 0, 1, 1, 0)] = (3, (3,), (1, 6))
chessdic[(3, 2, 1, 1, 1, 1, 0)] = (4, (6,))
chessdic[(3, 3, 1, 1, 1, 0, 1)] = (4, (5,))
chessdic[(3, 0, 1, 1, 1, 1, 2)] = (4, (1,))
chessdic[(3, 3, 1, 1, 0, 1, 1)] = (4, (4,))
chessdic[(3, 3, 1, 0, 1, 1, 1)] = (4, (3,))
chessdic[(3, 0, 1, 1, 1, 1, 0)] = (5, (1,))
chessdic[(3, 3, 1, 1, 1, 1, 1)] = (6, (0,))

# expand every "3" wildcard into {0,1,2}
_index = [0, 1, 2]
for _pass in range(2):
    for a in list(chessdic.keys()):
        de = 0
        for i in range(len(a)):
            if a[i] == 3:
                de = 1
                t = list(a)
                for k in _index:
                    t[i] = k
                    chessdic[tuple(t)] = chessdic[a]
        if de == 1:
            chessdic.pop(a)

_vector = [(1, 1), (1, 0), (0, 1), (1, -1)]


def _vecadd(cd, vec, t):
    return (cd[0] + vec[0] * t, cd[1] + vec[1] * t)


def _inboard(cd):
    return 0 <= cd[0] < SIZE and 0 <= cd[1] < SIZE


def _seek7(x, y, who, vec, board):
    res = []
    cdres = []
    for i in range(-2, 5):
        cd = _vecadd((x, y), vec, i)
        cdres.append(cd)
        if _inboard(cd):
            v = board[cd[0]][cd[1]]
            if v == who:
                value = 1
            elif v == 3 - who:
                value = 2
            else:
                value = 0
        else:
            value = 2
        res.append(value)
    return tuple(res), cdres


class Threat:
    def __init__(self, board):
        self.my_threat = set()
        self.op_threat = set()
        self.my_attack = set()
        self.op_attack = set()
        self.end = -1
        my, op = self._findall(board)
        for i in my:
            if i[0] < 3:
                self.my_attack.add(i)
            elif i[0] < 6:
                self.my_threat.add(i)
            else:
                self.end = 1
        for i in op:
            if i[0] < 3:
                self.op_attack.add(i)
            elif i[0] < 6:
                self.op_threat.add(i)
            else:
                self.end = 2
        self.my_threat = self._dedup4(self.my_threat)
        self.op_threat = self._dedup4(self.op_threat)

    @staticmethod
    def _dedup4(threats):
        out = set()
        for i in threats:
            if i[0] != 4:
                out.add(i)
            else:
                add = True
                for j in out:
                    if j[0] == 4 and j[2] == i[2]:
                        add = False
                        break
                if add:
                    out.add(i)
        return out

    def _findall(self, board):
        mychess = []
        opchess = []
        for vec in _vector:
            for i in range(SIZE):
                for j in range(SIZE):
                    cell = board[i][j]
                    if cell == 1:
                        typ, cdli = _seek7(i, j, 1, vec, board)
                        if typ in chessdic:
                            t = chessdic[typ]
                            if len(t) == 2:
                                mychess.append((t[0], (i, j), tuple(cdli[k] for k in t[1])))
                            else:
                                mychess.append((t[0], (i, j), tuple(cdli[k] for k in t[1]),
                                                tuple(cdli[k] for k in t[2])))
                    elif cell == 2:
                        typ, cdli = _seek7(i, j, 2, vec, board)
                        if typ in chessdic:
                            t = chessdic[typ]
                            if len(t) == 2:
                                opchess.append((t[0], (i, j), tuple(cdli[k] for k in t[1])))
                            else:
                                opchess.append((t[0], (i, j), tuple(cdli[k] for k in t[1]),
                                                tuple(cdli[k] for k in t[2])))
        return mychess, opchess

    def get_successor(self, who):
        index = who - 1
        threatinfo = [self.my_threat, self.op_threat]
        threatmine = threatinfo[index]
        threatoppo = threatinfo[1 - index]
        attackinfo = [self.my_attack, self.op_attack]
        attackmine = attackinfo[index]

        levelme = max([a[0] for a in threatmine], default=0)
        levelop = max([a[0] for a in threatoppo], default=0)
        if max(levelop, levelme) == 0:
            return []

        if levelme >= levelop or levelme == 4:
            succ = []
            for a in threatmine:
                if a[0] == levelme:
                    for t in a[2]:
                        succ.append(t)
            return list(set(succ))

        # levelme < levelop: defend
        succ = []
        for a in threatoppo:
            if a[0] == levelop:
                for t in a[2]:
                    succ.append(t)
                if len(a) > 3:
                    for t in a[3]:
                        succ.append(t)
        if levelop > 3:
            return list(set(succ))
        for a in attackmine:
            if a[0] == 2:
                for t in a[2]:
                    succ.append(t)
        return list(set(succ))

    def get_attack(self, who):
        index = who - 1
        attackmine = [self.my_attack, self.op_attack][index]
        if len(attackmine) == 0:
            return []
        result = []
        for a in attackmine:
            for t in a[2]:
                result.append(t)
        return list(set(result))


# ---------------------------------------------------------------------------
# Node / search
# ---------------------------------------------------------------------------
_score = [0, 1000, -1000]        # main search
_score_kill = [0, 100, -100]     # kill search
_enddict = {0: 0, 1: 2, 2: 1}
_N = 4           # main minimax depth (source uses 5; lowered for pure-Python speed)
_N_KILL = 6      # kill search depth
_BRANCH = 3
_BRANCH_ATTACK = 2


class Node:
    __slots__ = ("next_cd", "value", "who", "board", "threat")

    def __init__(self, next_cd, who, board):
        self.next_cd = next_cd
        self.value = 0
        self.who = who
        self.board = board
        if next_cd == (-1, -1):
            self.threat = Threat(board)
        else:
            board[next_cd[0]][next_cd[1]] = who
            self.threat = Threat(board)
            board[next_cd[0]][next_cd[1]] = 0

    def updateboard(self, who=None):
        if who is None:
            who = self.who
        self.board[self.next_cd[0]][self.next_cd[1]] = who

    def restoreboard(self):
        self.board[self.next_cd[0]][self.next_cd[1]] = 0

    def evaluate(self):
        attack = [self.threat.my_attack, self.threat.op_attack]
        threat = [self.threat.my_threat, self.threat.op_threat]
        myattack = attack[self.who - 1]
        opattack = attack[2 - self.who]
        mythreat = threat[self.who - 1]
        opthreat = threat[2 - self.who]
        coemy = {1: 2, 2: 2, 3: 3, 4: 3}
        coeop = {1: 2, 2: 2, 3: 3, 4: 3}

        for i in mythreat:
            if i[0] == 6:
                self.value = 1000 if self.who == 1 else -1000
                return
        for j in opthreat:
            if j[0] in (4, 5, 6):
                self.value = -1000 if self.who == 1 else 1000
                return
        for i in mythreat:
            if i[0] == 5:
                self.value = 1000 if self.who == 1 else -1000
                return

        op_huosan = False
        op_attack_pts = set()
        for i in opthreat:
            if i[0] == 3:
                op_huosan = True
                for item in i[2]:
                    op_attack_pts.add(item)

        if op_huosan:
            miansi = False
            for j in mythreat:
                if j[0] == 4:
                    miansi = True
                    mythreat_temp = mythreat - {j}
                    for k in mythreat_temp:
                        if k[0] == 4:
                            if len({k[2]} ^ {j[2]}) > 1:
                                self.value = 1000 if self.who == 1 else -1000
                                return
                    for k in mythreat_temp:
                        if k[0] == 3:
                            if len(set(j[2]) ^ op_attack_pts):
                                self.value = -1000 if self.who == 1 else 1000
                            else:
                                self.value = 1000 if self.who == 1 else -1000
                                return
                    if self.value in (1000, -1000):
                        return
                    self.value = -300 if self.who == 1 else 300
                    return
            if not miansi:
                self.value = -500 if self.who == 1 else 500
                return
        else:
            if len(mythreat) > 1:
                self.value = 1000 if self.who == 1 else -1000
                return
            va = 0
            for i in myattack:
                va += coemy[i[0]]
            for i in mythreat:
                va += coemy[i[0]]
            for i in opattack:
                va -= coeop[i[0]]
            for i in opthreat:
                va -= coeop[i[0]]
            self.value = va if self.who == 1 else -va
            return

    def get_successors(self):
        states = self.threat.get_successor(3 - self.who)
        if len(states) > 0:
            return [Node(s, 3 - self.who, self.board) for s in states]
        nodes = _sorted_successor(self)
        cd_set = set(n.next_cd for n in nodes)
        for n in _sorted_attack(self, _BRANCH_ATTACK):
            if n.next_cd not in cd_set:
                nodes.append(n)
        return nodes

    def kill_get_successors(self, whokill):
        states = self.threat.get_successor(3 - self.who)
        if len(states) > 0:
            return [Node(s, 3 - self.who, self.board) for s in states]
        if self.who == whokill:
            return []
        return _sorted_attack(self, 128)


def _raw_candidates(board):
    successor = []
    seen = False
    for i in range(SIZE):
        for j in range(SIZE):
            if board[i][j] != 0:
                seen = True
                for di in range(-2, 3):
                    for dj in range(-2, 3):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < SIZE and 0 <= nj < SIZE and board[ni][nj] == 0 \
                                and (ni, nj) not in successor:
                            if di ^ 2 + dj ^ 2 > 2:
                                successor.append((ni, nj))
                            else:
                                successor.insert(0, (ni, nj))
    if not seen:
        successor.append((SIZE // 2, SIZE // 2))
    return successor


def _sorted_successor(node):
    successor = _raw_candidates(node.board)
    nextwho = 3 - node.who
    mark = []
    for s in successor:
        child = Node(s, nextwho, node.board)
        child.evaluate()
        mark.append((child.value, child))
    mark.sort(key=lambda x: x[0], reverse=(nextwho != 2))
    out = []
    cd_set = set()
    for i in range(min(len(mark), _BRANCH)):
        if mark[i][1].next_cd not in cd_set:
            cd_set.add(mark[i][1].next_cd)
            out.append(mark[i][1])
    return out


def _sorted_attack(node, branch_attack):
    pts = node.threat.get_attack(3 - node.who)
    nextwho = 3 - node.who
    mark = []
    for s in pts:
        child = Node(s, nextwho, node.board)
        child.evaluate()
        mark.append((child.value, child))
    mark.sort(key=lambda x: x[0], reverse=(nextwho != 2))
    return [mark[i][1] for i in range(min(len(mark), branch_attack))]


# --- main alpha-beta minimax ---
def _get_value(node, alpha, beta, it, statedict):
    end = node.threat.end
    if end >= 0:
        node.value = _score[end]
        return node
    if it > _N:
        node.evaluate()
        return node
    if it % 2 == 0:
        return _max_value(node, alpha, beta, it, statedict)
    return _min_value(node, alpha, beta, it, statedict)


def _max_value(node, alpha, beta, it, statedict):
    value = float('-inf')
    maxnode = node
    for i in node.get_successors():
        i.updateboard()
        key = (i.next_cd, tuple(tuple(r) for r in i.board))
        if key not in statedict:
            gv = _get_value(i, alpha, beta, it + 1, statedict)
            statedict[key] = gv.value
            gval = gv.value
        else:
            gval = statedict[key]
            i.value = gval
        i.restoreboard()
        if gval > value:
            value = gval
            i.value = value
            maxnode = i
        if value > alpha:
            alpha = value
        if value >= beta:
            return maxnode
    return maxnode


def _min_value(node, alpha, beta, it, statedict):
    value = float('inf')
    minnode = node
    for i in node.get_successors():
        i.updateboard()
        key = (i.next_cd, tuple(tuple(r) for r in i.board))
        if key not in statedict:
            gv = _get_value(i, alpha, beta, it + 1, statedict)
            statedict[key] = gv.value
            gval = gv.value
        else:
            gval = statedict[key]
            i.value = gval
        i.restoreboard()
        if gval < value:
            value = gval
            i.value = value
            minnode = i
        if value < beta:
            beta = value
        if value <= alpha:
            return minnode
    return minnode


# --- kill (forced-win) search ---
def _check_kill(root, whokill, N=_N_KILL):
    temp = root.who
    root.who = 3 - whokill
    res = _kill_value(root, float('-inf'), float('inf'), 0, whokill, N)
    root.who = temp
    return res


def _kill_value(node, alpha, beta, it, whokill, N):
    end = node.threat.end
    if end >= 0:
        if whokill == 2:
            end = _enddict[end]
        node.value = _score_kill[end]
        return node
    if it > N:
        node.value = 0
        return node
    if it % 2 == 0:
        return _kill_max(node, alpha, beta, it, whokill, N)
    return _kill_min(node, alpha, beta, it, whokill, N)


def _kill_max(node, alpha, beta, it, whokill, N):
    value = float('-inf')
    maxnode = node
    for i in node.kill_get_successors(whokill):
        if whokill == 1:
            if len(i.threat.my_threat) > 1 and len(i.threat.op_threat) == 0 and \
                    (len(i.threat.op_attack) == 0 or max(a[0] for a in i.threat.op_attack) < 2):
                i.value = 100
                return i
            if i.threat.my_threat and max(a[0] for a in i.threat.my_threat) == 5:
                if len(i.threat.op_threat) == 0 or max(a[0] for a in i.threat.op_threat) < 4:
                    i.value = 100
                    return i
        else:
            if len(i.threat.op_threat) > 1 and len(i.threat.my_threat) == 0 and \
                    (len(i.threat.my_attack) == 0 or max(a[0] for a in i.threat.my_attack) < 2):
                i.value = 100
                return i
            if i.threat.op_threat and max(a[0] for a in i.threat.op_threat) == 5:
                if len(i.threat.my_threat) == 0 or max(a[0] for a in i.threat.my_threat) < 4:
                    i.value = 100
                    return i
        i.updateboard(whokill)
        gv = _kill_value(i, alpha, beta, it + 1, whokill, N)
        i.restoreboard()
        if gv.value == 100:
            i.value = 100
            return i
        if gv.value > value:
            value = gv.value
            i.value = value
            maxnode = i
        if value > alpha:
            alpha = value
        if value >= beta:
            return maxnode
    return maxnode


def _kill_min(node, alpha, beta, it, whokill, N):
    value = float('inf')
    minnode = node
    for i in node.kill_get_successors(whokill):
        i.updateboard(3 - whokill)
        gv = _kill_value(i, alpha, beta, it + 1, whokill, N)
        i.restoreboard()
        if gv.value == 0:
            i.value = 0
            return i
        if gv.value < value:
            value = gv.value
            i.value = value
            minnode = i
        if value < beta:
            beta = value
        if value <= alpha:
            return minnode
    return minnode


# ---------------------------------------------------------------------------
# arena entry point
# ---------------------------------------------------------------------------
def _fallback(board, me):
    best, best_rc = -1, None
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < SIZE and 0 <= cc < SIZE and board[rr][cc] == 0:
                            s = 0
                            for ddr, ddc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                                run = 0
                                for sgn in (1, -1):
                                    x, y = rr + ddr * sgn, cc + ddc * sgn
                                    while 0 <= x < SIZE and 0 <= y < SIZE and board[x][y] == me:
                                        run += 1
                                        x += ddr * sgn
                                        y += ddc * sgn
                                s += (run + 1) ** 2
                            if s > best:
                                best, best_rc = s, (rr, cc)
    if best_rc is None:
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] == 0:
                    return (r, c)
        return (SIZE // 2, SIZE // 2)
    return best_rc


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        # remap arena board (1=black,2=white) so my stones -> 1, opp -> 2
        b = [[0] * SIZE for _ in range(SIZE)]
        empty = True
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v != 0:
                    empty = False
                    b[r][c] = 1 if v == me else 2
        if empty:
            return (SIZE // 2, SIZE // 2)

        # 1. do I have a forced kill?
        root = Node((-1, -1), 2, b)
        rtnode = _check_kill(root, 1)
        if rtnode.value == 100 and rtnode.next_cd != (-1, -1):
            r, c = rtnode.next_cd
        else:
            oproot = Node((-1, -1), 1, b)
            if len(oproot.threat.get_successor(1)) == 0:
                opnode = _check_kill(oproot, 2, 2)
                if opnode.value == 100 and opnode.next_cd != (-1, -1):
                    r, c = opnode.next_cd
                else:
                    root = Node((-1, -1), 2, b)
                    rtnode = _get_value(root, float('-inf'), float('inf'), 0, {})
                    r, c = rtnode.next_cd
            else:
                r, c = rtnode.next_cd

        if not (0 <= r < SIZE and 0 <= c < SIZE) or board[r][c] != 0:
            return _fallback(board, me)
        return (r, c)
    except Exception:
        try:
            return _fallback(board, 1 if color == "black" else 2)
        except Exception:
            return (SIZE // 2, SIZE // 2)
