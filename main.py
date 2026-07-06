"""Gomoku bot ported from github.com/ZitongMao/gomoku-ai (author: Zitong Mao).

Sources: gomoku_ai.py (gomokuAI: one_step / alpha_beta_prune / generate /
evaluate / evaluate_point / has_checkmate / has_check / has_neighbor) and
evaluate.py (pattern tables + evaluate_vector). Original is Python 2; reimplemented
in Python 3 (print, xrange, deepcopy removed).

Algorithm (matches one_step):
  1. If some empty cell gives me five-in-a-row -> play it (checkmate).
  2. Else, among neighbored empty cells, if one makes an open four (a "check") and
     the opponent has no immediate five -> play it.
  3. Else run negamax (alpha-beta) to the configured depth. Candidate moves are
     empty cells with a neighbor within 2, ordered by a 1-ply "degree heuristic"
     (evaluate_point). Static eval scans all rows/cols/diagonals and scores the
     6-shape and 5-shape pattern tables (evaluate_vector).

Board mapping matches BoardState: EMPTY=0, BLACK=1, WHITE=2 (identical to the arena).

Notes / flags:
  * DROPPED per-node deepcopy; moves are applied/undone in place.
  * Candidate list capped to 20 (source shipped this cap commented out as
    `generate()[:20]`); keeps each move fast. Depth = 2 (as in game.py).
  * ADDED an explicit opponent-five block right after step 1 (the source relied on
    the search for this); prevents obvious losses. Everything else is faithful,
    including the pattern tables/scores and the (length-5)/(length-6) window scans.
"""

N = 15
EMPTY, BLACK, WHITE = 0, 1, 2
DEPTH = 2
CAND_CAP = 20

WHITE_6PATTERNS = [['empty', 'white', 'white', 'white', 'white', 'empty'],
                   ['empty', 'white', 'white', 'white', 'empty', 'empty'],
                   ['empty', 'empty', 'white', 'white', 'white', 'empty'],
                   ['empty', 'white', 'white', 'empty', 'white', 'empty'],
                   ['empty', 'white', 'empty', 'white', 'white', 'empty'],
                   ['empty', 'empty', 'white', 'white', 'empty', 'empty'],
                   ['empty', 'empty', 'white', 'empty', 'white', 'empty'],
                   ['empty', 'white', 'empty', 'white', 'empty', 'empty'],
                   ['empty', 'empty', 'white', 'empty', 'empty', 'empty'],
                   ['empty', 'empty', 'empty', 'white', 'empty', 'empty']]
WHITE_6SCORES = [50000, 5000, 5000, 500, 500, 100, 100, 100, 10, 10]
WHITE_5PATTERNS = [['white', 'white', 'white', 'white', 'white'],
                   ['white', 'white', 'white', 'white', 'empty'],
                   ['empty', 'white', 'white', 'white', 'white'],
                   ['white', 'white', 'empty', 'white', 'white'],
                   ['white', 'empty', 'white', 'white', 'white'],
                   ['white', 'white', 'white', 'empty', 'white']]
WHITE_5SCORES = [1000000, 5000, 5000, 5000, 5000, 5000]

BLACK_6PATTERNS = [[('empty' if s == 'empty' else 'black') for s in p]
                   for p in WHITE_6PATTERNS]
BLACK_6SCORES = WHITE_6SCORES
BLACK_5PATTERNS = [[('empty' if s == 'empty' else 'black') for s in p]
                   for p in WHITE_5PATTERNS]
BLACK_5SCORES = WHITE_5SCORES


def _opp(color):
    return BLACK if color == WHITE else WHITE


def _enum_to_string(vector):
    out = []
    for item in vector:
        if item == BLACK:
            out.append('black')
        elif item == WHITE:
            out.append('white')
        else:
            out.append('empty')
    return out


def _sublist(small, big):
    for i in range(len(big) - len(small) + 1):
        if big[i:i + len(small)] == small:
            return True
    return False


def _evaluate_vector(vector):
    sl = _enum_to_string(vector)
    score = {'white': 0, 'black': 0}
    length = len(sl)
    if length == 5:
        for i in range(len(WHITE_5PATTERNS)):
            if WHITE_5PATTERNS[i] == sl:
                score['white'] += WHITE_5SCORES[i]
            if BLACK_5PATTERNS[i] == sl:
                score['black'] += BLACK_5SCORES[i]
        return score
    for i in range(length - 5):
        temp = sl[i:i + 5]
        for k in range(len(WHITE_5PATTERNS)):
            if WHITE_5PATTERNS[k] == temp:
                score['white'] += WHITE_5SCORES[k]
            if BLACK_5PATTERNS[k] == temp:
                score['black'] += BLACK_5SCORES[k]
    for i in range(length - 6):
        temp = sl[i:i + 6]
        for k in range(len(WHITE_6PATTERNS)):
            if WHITE_6PATTERNS[k] == temp:
                score['white'] += WHITE_6SCORES[k]
            if BLACK_6PATTERNS[k] == temp:
                score['black'] += BLACK_6SCORES[k]
    return score


# ------------------------------------------------------------------ board ------
def _all_vectors(grid):
    vectors = []
    for i in range(N):
        vectors.append(grid[i][:])
    for j in range(N):
        vectors.append([grid[i][j] for i in range(N)])
    # main diagonals (length >= 5)
    for start in range(-(N - 5), N - 4):
        diag = [grid[r][r - start] for r in range(N) if 0 <= r - start < N]
        if len(diag) >= 5:
            vectors.append(diag)
    # anti diagonals (length >= 5)
    for start in range(4, 2 * N - 5):
        diag = [grid[r][start - r] for r in range(N) if 0 <= start - r < N]
        if len(diag) >= 5:
            vectors.append(diag)
    return vectors


def _evaluate(grid, current):
    board_score = 0
    for v in _all_vectors(grid):
        score = _evaluate_vector(v)
        if current == WHITE:
            board_score += score['black'] - score['white']
        else:
            board_score += score['white'] - score['black']
    return board_score


def _point_vectors(grid, i, j):
    vectors = [grid[i][:], [grid[r][j] for r in range(N)]]
    # main diagonal through (i, j)
    d = [grid[r][r + j - i] for r in range(N) if 0 <= r + j - i < N]
    vectors.append(d)
    # anti diagonal through (i, j): r + c == i + j
    s = i + j
    a = [grid[r][s - r] for r in range(N) if 0 <= s - r < N]
    vectors.append(a)
    return vectors


def _evaluate_point(grid, i, j, current):
    key = 'white' if current == WHITE else 'black'
    point_score = 0
    for v in _point_vectors(grid, i, j):
        point_score += _evaluate_vector(v)[key]
    return point_score


def _has_neighbor(grid, i, j):
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1), (-1, -1), (1, 1)]
    for dy, dx in directions:
        for step in (1, 2):
            ni, nj = i + dy * step, j + dx * step
            if 0 <= ni < N and 0 <= nj < N and grid[ni][nj] != EMPTY:
                return True
    return False


def _direction_count(grid, i, j, dy, dx, state):
    count = 0
    for step in range(1, 5):
        ni, nj = i + dy * step, j + dx * step
        if not (0 <= ni < N and 0 <= nj < N):
            break
        if grid[ni][nj] == state:
            count += 1
        else:
            break
    return count


def _makes_five(grid, i, j, state):
    axes = [[(-1, 0), (1, 0)], [(0, -1), (0, 1)], [(-1, 1), (1, -1)], [(-1, -1), (1, 1)]]
    for axis in axes:
        cnt = 1
        for dy, dx in axis:
            cnt += _direction_count(grid, i, j, dy, dx, state)
        if cnt >= 5:
            return True
    return False


def _makes_open_four(grid, i, j, state):
    # Approximates has_check: does placing `state` at (i,j) create an
    # open four (empty-XXXX-empty) along any axis?
    axes = [(-1, 0), (0, -1), (-1, 1), (-1, -1)]
    for dy, dx in axes:
        line = []
        for step in range(-5, 6):
            ni, nj = i + dy * step, j + dx * step
            if 0 <= ni < N and 0 <= nj < N:
                line.append(state if step == 0 else grid[ni][nj])
            else:
                line.append(-1)  # off-board sentinel
        want = [0, state, state, state, state, 0]
        if _sublist(want, line):
            return True
    return False


def _opp_has_five_threat(grid, opp):
    for i in range(N):
        for j in range(N):
            if grid[i][j] == EMPTY and _makes_five(grid, i, j, opp):
                return True
    return False


def _generate(grid, color):
    cands = []
    for i in range(N):
        for j in range(N):
            if grid[i][j] != EMPTY or not _has_neighbor(grid, i, j):
                continue
            cands.append((_evaluate_point(grid, i, j, color), (i, j)))
    cands.sort(key=lambda t: t[0])  # ascending, as in source
    return [rc for _, rc in cands[:CAND_CAP]]


def _prune(grid, color, depth, alpha, beta):
    if depth <= 0:
        return -_evaluate(grid, color), None
    best_move = None
    moves = _generate(grid, color)
    if not moves:
        return -_evaluate(grid, color), None
    for i, j in moves:
        grid[i][j] = color
        child_val, _ = _prune(grid, _opp(color), depth - 1, -beta, -alpha)
        grid[i][j] = 0
        temp = -child_val
        if temp > beta:
            return beta, best_move
        if temp > alpha:
            alpha = temp
            best_move = (i, j)
    return alpha, best_move


def get_move(board, color):
    try:
        me = BLACK if color == "black" else WHITE
        opp = _opp(me)
        grid = [row[:] for row in board]

        empty = all(grid[r][c] == EMPTY for r in range(N) for c in range(N))
        if empty:
            return (7, 7)

        # 1. play a winning move if available
        for i in range(N):
            for j in range(N):
                if grid[i][j] == EMPTY and _makes_five(grid, i, j, me):
                    return (i, j)
        # (added) block an immediate opponent five
        for i in range(N):
            for j in range(N):
                if grid[i][j] == EMPTY and _makes_five(grid, i, j, opp):
                    return (i, j)
        # 2. play a safe open-four "check"
        for i in range(N):
            for j in range(N):
                if grid[i][j] != EMPTY or not _has_neighbor(grid, i, j):
                    continue
                if _makes_open_four(grid, i, j, me):
                    grid[i][j] = me
                    threat = _opp_has_five_threat(grid, opp)
                    grid[i][j] = EMPTY
                    if not threat:
                        return (i, j)
        # 3. negamax search
        _, move = _prune(grid, me, DEPTH, -10000000, 10000000)
        if move is not None and board[move[0]][move[1]] == 0:
            return move
    except Exception:
        pass
    if board[7][7] == 0:
        return (7, 7)
    for r in range(N):
        for c in range(N):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
