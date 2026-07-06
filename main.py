"""Gomoku bot ported from github.com/Kali-Hac/Gomoku-AI (author: Kali-Hac).

Algorithm: pattern/threat scoring + greedy selection. The repo ships an
alpha-beta minimax (`Alpha_beta_optimize.alpha_beta`), but the code that is
actually used is `machine_thinking()` — the author notes it plays "much better
than alpha-beta". It scores every candidate cell for both colors via
`Calcu_every_step_score.cal_score()` (regex pattern matching over the row /
column / two-diagonal strings through the cell, plus a positional
`board_scores` bonus) and picks the attacking or defending move by a decision
rule.

Faithful port of `cal_score()` (patterns + scores + board_scores from
`Global_variables.py`) and `machine_thinking()` with mode '和我一样6的Level'
(the balanced mode that uses `cal_score`). Per `Chess.py`, the machine plays
WHITE and the opponent plays BLACK, so here me -> 'white', opp -> 'black'.
Simplifications (noted):
  * dropped the tkinter GUI and the unused alpha_beta / _twice search paths;
  * `search_range` (candidate cells) = empties adjacent to a stone, matching
    the original `shrink_range()` radius-1 closure;
  * regex uses stdlib `re` (as the original did).
Pattern tables, scores, board_scores and the greedy decision rule are unchanged.
"""

import re

SIZE = 15

pattern_5 = [re.compile(r"11111")]
pattern_alive_4 = [re.compile(r"011110")]
pattern_to_4 = [re.compile(r"11011"), re.compile(r"011112"), re.compile(r"10111"),
                re.compile(r"201111")]
pattern_double_alive_3 = [re.compile(r"0011100"), re.compile(r"2011100")]
pattern_alive_sleep_3 = [re.compile(r"0011102")]
pattern_alive_3 = [re.compile(r"010110")]
pattern_double_alive_2 = [re.compile(r"001100"), re.compile(r"001102"), re.compile(r"001012")]
pattern_sleep_3 = [re.compile(r"001112"), re.compile(r"010112"), re.compile(r"011012"),
                   re.compile(r"10011"), re.compile(r"10101"), re.compile(r"2011102")]
pattern_alive_sleep_2 = [re.compile(r"0010100"), re.compile(r"00100100")]
pattern_alive_2 = [re.compile(r"201010"), re.compile(r"2010010"), re.compile(r"20100102"),
                   re.compile(r"2010102")]
pattern_sleep_2 = [re.compile(r"000112"), re.compile(r"001012"), re.compile(r"010012"),
                   re.compile(r"10001"), re.compile(r"2010102"), re.compile(r"2011002")]
pattern_dead_4 = [re.compile(r"2\d{3}12"), re.compile(r"2\d{2}1\d{2}2")]
pattern_dead_3 = [re.compile(r"2\d{2}12")]
pattern_dead_2 = [re.compile(r"2\d12")]

all_patterns = [pattern_5, pattern_alive_4, pattern_to_4, pattern_double_alive_3,
                pattern_alive_sleep_3, pattern_alive_3, pattern_double_alive_2,
                pattern_sleep_3, pattern_alive_sleep_2, pattern_alive_2, pattern_sleep_2,
                pattern_dead_4, pattern_dead_3, pattern_dead_2]

all_scores = [100000, 10000, 8000, 5000, 1000, 200, 100, 50, 10, 5, 3, -5, -5, -5]

board_scores = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0],
    [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0],
    [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2, 1, 0],
    [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
]


def cal_score(color, i, j, black, white):
    """Faithful port of Calcu_every_step_score.cal_score."""
    pos_row = "2"
    pos_col = "2"
    bia_right = "2"
    bia_left = "2"
    for ii in range(15):
        if black[i][ii] == 1:
            pos_row += "1" if color == "black" else "2"
        elif white[i][ii] == 1:
            pos_row += "2" if color == "black" else "1"
        else:
            pos_row += "0"
    pos_row += "2"
    for ii in range(15):
        if black[ii][j] == 1:
            pos_col += "1" if color == "black" else "2"
        elif white[ii][j] == 1:
            pos_col += "2" if color == "black" else "1"
        else:
            pos_col += "0"
    pos_col += "2"

    bia_left_pos = -1
    bia_right_pos = -1
    bia_left_pos_rev = -1
    bia_right_pos_rev = -1
    for ii in range(max(0, i - j), min(i + (14 - j) + 1, 15)):
        if bia_right_pos == -1 and ii == i:
            bia_right_pos = ii - max(0, i - j)
            bia_right_pos_rev = min(i + (14 - j), 15) - 1 - bia_right_pos
        if black[ii][ii + j - i] == 1:
            bia_right += "1" if color == "black" else "2"
        elif white[ii][ii + j - i] == 1:
            bia_right += "2" if color == "black" else "1"
        else:
            bia_right += "0"
    bia_right += "2"
    for ii in range(max(0, i - (14 - j)), min(i + j + 1, 15)):
        if bia_left_pos == -1 and ii == i:
            bia_left_pos = ii - max(0, i - (14 - j))
            bia_left_pos_rev = min(i + j + 1, 15) - 1 - bia_left_pos
        if black[ii][j - (ii - i)] == 1:
            bia_left += "1" if color == "black" else "2"
        elif white[ii][j - (ii - i)] == 1:
            bia_left += "2" if color == "black" else "1"
        else:
            bia_left += "0"
    bia_left += "2"

    search_flag = False
    rev_col = pos_col[::-1]
    rev_row = pos_row[::-1]
    rev_bia_left = bia_left[::-1]
    rev_bia_right = bia_right[::-1]
    score = 0
    i += 1
    j += 1
    bia_left_pos += 1
    bia_right_pos += 1
    bia_left_pos_rev += 1
    bia_right_pos_rev += 1

    def covers(span):
        return (span[0] <= i <= span[1]) or (span[0] <= j <= span[1])

    for patterns in all_patterns:
        for p in patterns:
            result = p.search(pos_col)
            if not result or not covers(result.span()):
                result = p.search(rev_col)
            if not result or not covers(result.span()):
                result = p.search(pos_row)
            if not result or not covers(result.span()):
                result = p.search(rev_row)
            if result:
                if covers(result.span()):
                    score = all_scores[all_patterns.index(patterns)]
                    search_flag = True
                    break
            pos = -1
            if not result or not covers(result.span()):
                result = p.search(bia_left)
                if result:
                    pos = bia_left_pos
            if not result or not (result.span()[0] <= pos <= result.span()[1]):
                result = p.search(rev_bia_left)
                if result:
                    pos = bia_left_pos_rev
            if not result or not (result.span()[0] <= pos <= result.span()[1]):
                result = p.search(bia_right)
                if result:
                    pos = bia_right_pos
            if not result or not (result.span()[0] <= pos <= result.span()[1]):
                result = p.search(rev_bia_right)
                if result:
                    pos = bia_right_pos_rev
            if result:
                span = result.span()
                if span[0] <= pos <= span[1]:
                    score = all_scores[all_patterns.index(patterns)]
                    search_flag = True
                    break
        if search_flag:
            break

    return score + board_scores[i - 1][j - 1]


def _shrink_range(flag):
    cover = [[0] * 15 for _ in range(15)]
    for i in range(15):
        for j in range(15):
            if flag[i][j] == 1:
                for k in range(3):
                    cover[max(0, i - 1)][min(14, j - 1 + k)] = 1
                    cover[max(0, i)][min(14, j - 1 + k)] = 1
                    cover[min(14, i + 1)][min(14, j - 1 + k)] = 1
    for i in range(15):
        for j in range(15):
            if flag[i][j] == 1:
                cover[i][j] = 0
    return cover


def machine_thinking(black, white, flag, search_range):
    """Faithful port of Alpha_beta_optimize.machine_thinking (mode uses cal_score)."""
    black_max_score = -5
    white_max_score = -5
    w_best_pos = None
    b_best_pos = None
    for i in range(15):
        for j in range(15):
            if flag[i][j] == 0 and search_range[i][j] == 1:
                white[i][j] = 1
                white_score = cal_score("white", i, j, black, white)
                white[i][j] = 0
                black[i][j] = 1
                black_score = cal_score("black", i, j, black, white)
                black[i][j] = 0
                if black_score > black_max_score:
                    black_max_score = black_score
                    b_best_pos = (i, j)
                if white_score > white_max_score:
                    white_max_score = white_score
                    w_best_pos = (i, j)
    if white_max_score > black_max_score or white_max_score >= 100000:
        return w_best_pos
    return b_best_pos


def get_move(board, color):
    try:
        black = [[0] * 15 for _ in range(15)]  # opponent role
        white = [[0] * 15 for _ in range(15)]  # my role (original AI = white)
        flag = [[0] * 15 for _ in range(15)]
        me_stone = 1 if color == "black" else 2  # arena: 1=black, 2=white
        any_stone = False
        for r in range(15):
            for c in range(15):
                v = board[r][c]
                if v == 0:
                    continue
                any_stone = True
                flag[r][c] = 1
                if v == me_stone:
                    white[r][c] = 1  # my stones -> "white" role
                else:
                    black[r][c] = 1  # opponent stones -> "black" role

        if not any_stone:
            return (SIZE // 2, SIZE // 2)

        search_range = _shrink_range(flag)
        pos = machine_thinking(black, white, flag, search_range)
        if pos is not None:
            r, c = pos
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
                return (r, c)
    except Exception:
        pass
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
