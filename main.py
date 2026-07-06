"""Gomoku bot ported from kevin2014123/gomoku-ai (script.js, "Ultra v18.5").

Source: github.com/kevin2014123/gomoku-ai  (JavaScript, browser game).
Algorithm: minimax with alpha-beta pruning + iterative deepening, over a
neighbour-restricted candidate set (top-15 by a shape "positionValue" heuristic).
Includes the source's tactical pre-checks run before the deep search:
  1. play an immediate win,
  2. block the opponent's immediate win,
  3. create a double threat (double-open-three / four-three),
  4. block the opponent's double threat,
  5. otherwise iterative-deepening minimax.

Faithful pieces: positionValue shape weights, evaluateBoard (aiScore -
playerScore*15 defensive weighting), genMoves ordering/top-15 cap, the
double-threat detection, and the alpha-beta minimax structure.

Simplifications / flags:
  * DEPTH CAP: source iterates to depth 12/14 with a 2.5-3.5s wall clock. That is
    far too slow in pure Python, so max depth is capped at 4 and the per-move time
    budget at ~0.8s (iterative deepening still bails early on the clock). This is
    the main strength reduction versus the original.
  * Dropped the DOM/UI, sound, ELO/rank, and undo machinery entirely.
  * Internal board uses me=2 / opp=1 to preserve the source's asymmetric
    (AI-favouring) evaluation weights regardless of which colour we play.
"""

import time

SIZE = 15
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]

MAX_DEPTH = 4          # source: 12/14 -- capped for speed
TIME_LIMIT = 0.8       # seconds per move (source: 2.5-3.5s)
MOVE_CAP = 15          # genMoves top-N (matches source)


def _on(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def _check_win(board, row, col):
    p = board[row][col]
    if p == 0:
        return False
    for dx, dy in DIRS:
        cnt = 1
        for i in range(1, 5):
            nr, nc = row + i * dx, col + i * dy
            if not _on(nr, nc) or board[nr][nc] != p:
                break
            cnt += 1
        for i in range(1, 5):
            nr, nc = row - i * dx, col - i * dy
            if not _on(nr, nc) or board[nr][nc] != p:
                break
            cnt += 1
        if cnt >= 5:
            return True
    return False


def _find_winning_move(board, player):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                board[r][c] = player
                win = _check_win(board, r, c)
                board[r][c] = 0
                if win:
                    return (r, c)
    return None


def _line_info(board, row, col, dx, dy, player):
    count = 1
    open_before = open_after = 0
    for i in range(1, 5):
        r, c = row + i * dx, col + i * dy
        if not _on(r, c):
            break
        if board[r][c] == player:
            count += 1
        elif board[r][c] == 0:
            open_after = 1
            break
        else:
            break
    for i in range(1, 5):
        r, c = row - i * dx, col - i * dy
        if not _on(r, c):
            break
        if board[r][c] == player:
            count += 1
        elif board[r][c] == 0:
            open_before = 1
            break
        else:
            break
    return count, open_before + open_after


def _will_create_double_threat(board, row, col, player):
    if board[row][col] != 0:
        return False
    board[row][col] = player
    threats = 0
    result = False
    for dx, dy in DIRS:
        c, o = _line_info(board, row, col, dx, dy, player)
        if c == 3 and o >= 1:
            threats += 1
        if c == 4 and o == 1:
            threats += 2
        if c == 4 and o >= 2:
            result = True
            break
    board[row][col] = 0
    return True if result else threats >= 2


def _position_value(board, row, col, player):
    score = 0
    flex3 = 0
    block4 = 0
    for dx, dy in DIRS:
        c, o = _line_info(board, row, col, dx, dy, player)
        if c >= 5:
            score += 10000000
        elif c == 4 and o >= 1:
            score += 500000
        elif c == 4 and o == 0:
            score += 8000
            block4 += 1
        elif c == 3 and o == 2:
            score += 5000
            flex3 += 1
        elif c == 3 and o == 1:
            score += 1200
        elif c == 2 and o == 2:
            score += 400
        elif c == 2 and o == 1:
            score += 80
        elif c == 1 and o >= 1:
            score += 10
    if flex3 >= 2:
        score += 300000
    if block4 >= 1 and flex3 >= 1:
        score += 250000
    if block4 >= 2:
        score += 200000
    return score


def _evaluate_board(board):
    ai_score = 0
    player_score = 0
    for r in range(SIZE):
        for c in range(SIZE):
            v = board[r][c]
            if v == 2:
                ai_score += _position_value(board, r, c, 2)
            elif v == 1:
                player_score += _position_value(board, r, c, 1)
    for r in range(3, 12):
        for c in range(3, 12):
            v = board[r][c]
            if v == 2:
                ai_score += 30
            elif v == 1:
                player_score += 15
    return ai_score - player_score * 15.0


def _has_neighbor(board, r, c, d=2):
    for i in range(max(0, r - d), min(14, r + d) + 1):
        for j in range(max(0, c - d), min(14, c + d) + 1):
            if board[i][j] != 0:
                return True
    return False


def _gen_moves(board):
    cand = []
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != 0 or not _has_neighbor(board, r, c, 2):
                continue
            board[r][c] = 2
            ai_score = _position_value(board, r, c, 2)
            board[r][c] = 0
            board[r][c] = 1
            player_score = _position_value(board, r, c, 1)
            board[r][c] = 0
            total = ai_score + player_score * 10.0
            total += 14 - (abs(r - 7) + abs(c - 7))
            cand.append((total, r, c))
    cand.sort(key=lambda x: x[0], reverse=True)
    return [(r, c) for _, r, c in cand[:MOVE_CAP]]


def _any_winner(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != 0 and _check_win(board, r, c):
                return board[r][c]
    return 0


def _minimax(board, depth, alpha, beta, is_max, deadline):
    if time.time() > deadline:
        return _evaluate_board(board)
    w = _any_winner(board)
    if w != 0:
        return 100000000 if w == 2 else -100000000
    if depth == 0:
        return _evaluate_board(board)

    moves = _gen_moves(board)
    if not moves:
        return 0

    if is_max:
        best = float("-inf")
        for r, c in moves:
            board[r][c] = 2
            if _check_win(board, r, c):
                board[r][c] = 0
                return 100000000
            ev = _minimax(board, depth - 1, alpha, beta, False, deadline)
            board[r][c] = 0
            if ev > best:
                best = ev
            if ev > alpha:
                alpha = ev
            if beta <= alpha:
                break
        return best
    else:
        best = float("inf")
        for r, c in moves:
            board[r][c] = 1
            if _check_win(board, r, c):
                board[r][c] = 0
                return -100000000
            ev = _minimax(board, depth - 1, alpha, beta, True, deadline)
            board[r][c] = 0
            if ev < best:
                best = ev
            if ev < beta:
                beta = ev
            if beta <= alpha:
                break
        return best


def _ultimate_search(board):
    start = time.time()
    deadline = start + TIME_LIMIT
    moves = _gen_moves(board)
    if not moves:
        return None

    win = _find_winning_move(board, 2)
    if win:
        return win

    best_move = None
    best_score = float("-inf")
    for d in range(2, MAX_DEPTH + 1):
        if time.time() > deadline:
            break
        cur_best = None
        cur_score = float("-inf")
        for r, c in moves:
            if time.time() > deadline:
                break
            board[r][c] = 2
            if _check_win(board, r, c):
                board[r][c] = 0
                return (r, c)
            sc = _minimax(board, d - 1, float("-inf"), float("inf"), False, deadline)
            board[r][c] = 0
            if sc > cur_score:
                cur_score = sc
                cur_best = (r, c)
        if cur_best:
            best_move = cur_best
            best_score = cur_score
        if best_score > 90000000:
            break
    return best_move or moves[0]


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (SIZE // 2, SIZE // 2)


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1
        # remap to source convention: AI(me)=2, human(opp)=1
        b = [[0] * SIZE for _ in range(SIZE)]
        any_stone = False
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                if v == me:
                    b[r][c] = 2
                    any_stone = True
                elif v == opp:
                    b[r][c] = 1
                    any_stone = True
        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        # 1. immediate win
        mv = _find_winning_move(b, 2)
        if mv:
            return mv
        # 2. block opponent win
        mv = _find_winning_move(b, 1)
        if mv:
            return mv
        # 3. create a double threat
        for r in range(SIZE):
            for c in range(SIZE):
                if b[r][c] == 0 and _will_create_double_threat(b, r, c, 2):
                    return (r, c)
        # 4. block opponent double threat
        for r in range(SIZE):
            for c in range(SIZE):
                if b[r][c] == 0 and _will_create_double_threat(b, r, c, 1):
                    return (r, c)
        # 5. deep search
        mv = _ultimate_search(b)
        if mv and b[mv[0]][mv[1]] == 0:
            return mv
        return _first_empty(b)
    except Exception:
        try:
            return _first_empty(board)
        except Exception:
            return (SIZE // 2, SIZE // 2)
