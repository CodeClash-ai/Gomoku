"""Gomoku bot ported from smahot/gomoku-minimax (gomoku.py, class `gomoku`).

Source: https://github.com/smahot/gomoku-minimax  (Steve MAHOT & Matthieu LOUF)
Algorithm: depth-limited minimax with alpha-beta pruning (self.limite == 3).
  * Candidate moves = empty cells within `distanceJeu` (=1) of any stone, sorted by
    squared distance to `position_precedente` (the last move), keeping the nearest
    `maxAction - profondeur` (8 at the root, shrinking with depth).
  * utility() scores the board from the root player's perspective: win = +/-10000,
    else 20 * (#free-4-lines) + 5 * (#free-3-lines) counted via ligneXsuite_libre.
The port is a faithful re-expression using the same 'N'/'B'/' ' char grid.

Simplifications / faithful-but-noted quirks:
  * `position_precedente` (the opponent's last move, unknown from a bare board) is
    defaulted to the center (7,7). This only biases the nearest-N candidate ordering.
  * The source's nb_Xsuite() has nested loops (colonnes/diagonales run inside the
    lignes loop) that overcount lines and a fixed diagonal `nb`=4 -- kept verbatim so
    strength matches the original (a deliberately weak rung).
"""

SIZE = 15


class _Gomoku:
    def __init__(self):
        self.grille = [[' ' for _j in range(SIZE)] for _i in range(SIZE)]
        self.tour = "B"
        self.hauteur = len(self.grille)
        self.largeur = len(self.grille[0])
        self.limite = 3
        self.position_precedente = [7, 7]
        self.maxAction = 8
        self.distanceJeu = 1

    def gagnant(self):
        res = False
        for i in range(self.hauteur):
            if res is False:
                res = self.ligneXsuite(5, self.grille[i])
        if res is False:
            for i in range(self.largeur):
                if res is False:
                    liste = [self.grille[j][i] for j in range(self.hauteur)]
                    res = self.ligneXsuite(5, liste)
        if res is False:
            for start in range(-self.largeur + 1, self.largeur - 1):
                if res is False:
                    liste = [self.grille[abs(start) + i][i]
                             for i in range(self.hauteur - abs(start))]
                    res = self.ligneXsuite(5, liste)
                if res is False:
                    liste = [self.grille[abs(start) - i][i]
                             for i in range(abs(start) + 1)]
                    res = self.ligneXsuite(5, liste)
        return res

    def matchNul(self):
        res = True
        if self.gagnant() == "N" or self.gagnant() == "B":
            res = False
        for i in range(self.hauteur):
            if " " in self.grille[i]:
                res = False
        return res

    def ligneXsuite(self, nb, liste):
        liste = list(liste)
        compteur = 1
        signe = ' '
        for i in range(len(liste)):
            if compteur == nb:
                break
            if liste[i] == signe and signe != ' ':
                compteur += 1
            else:
                compteur = 1
                signe = liste[i]
        if compteur == nb:
            return signe
        return False

    def ligneXsuite_libre(self, nb, liste):
        liste = list(liste)
        case_libre = False
        compteur = 1
        signe = ' '
        i = 0
        for i in range(len(liste)):
            if compteur == nb:
                break
            if liste[i] == signe and signe != ' ':
                signe = liste[i]
                compteur += 1
            elif liste[i] == signe and signe == ' ':
                compteur = 0
                case_libre = True
            elif liste[i] != signe and signe != ' ':
                case_libre = False
                compteur = 1
                signe = liste[i]
            else:
                case_libre = True
                compteur = 1
                signe = liste[i]
        if compteur == nb:
            if case_libre:
                return signe
            elif i < len(liste) and liste[i] == " ":
                return signe
            return False
        return False

    def utility(self):
        if self.matchNul():
            return 0
        joueur1 = self.tour
        joueur2 = "B"
        if joueur1 == "B":
            joueur2 = "N"
        if self.gagnant() == joueur1:
            return 10000
        elif self.gagnant() == joueur2:
            return -10000
        else:
            total = 0
            total += self.nb_Xsuite(4, joueur1) * 20
            total -= self.nb_Xsuite(4, joueur2) * 20
            total += self.nb_Xsuite(3, joueur1) * 5
            total -= self.nb_Xsuite(3, joueur2) * 5
            return total

    def nb_Xsuite(self, nb, joueur):
        total = 0
        for i in range(self.hauteur):
            if joueur == self.ligneXsuite_libre(nb, self.grille[i]):
                total += 1
            # NOTE: the following loops are nested inside the lignes loop in the
            # original source (an overcounting quirk); kept verbatim for fidelity.
            for i in range(self.largeur):
                if joueur == self.ligneXsuite_libre(
                        nb, (self.grille[j][i] for j in range(self.hauteur))):
                    total += 1
            for start in range(-self.largeur + 1, self.largeur - 1):
                liste = [self.grille[abs(start) + i][i]
                         for i in range(self.hauteur - abs(start))]
                if joueur == self.ligneXsuite_libre(4, liste):
                    total += 1
                liste = [self.grille[abs(start) - i][i]
                         for i in range(abs(start) + 1)]
                if joueur == self.ligneXsuite_libre(4, liste):
                    total += 1
        return total

    def EstAutour(self, i, j):
        for k in range((2 * self.distanceJeu) + 1):
            for l in range((2 * self.distanceJeu) + 1):
                ii = i + k - self.distanceJeu
                jj = j + l - self.distanceJeu
                if 0 <= ii < self.hauteur and 0 <= jj < self.largeur:
                    if self.grille[ii][jj] != ' ':
                        return True
        return False

    def Actions(self, taille):
        acts = []
        for i in range(self.hauteur):
            for j in range(self.largeur):
                if self.grille[i][j] == ' ' and self.EstAutour(i, j):
                    acts.append([i, j])
        for i in range(len(acts)):
            acts[i].append(abs((acts[i][0] - self.position_precedente[0]) ** 2
                               + (acts[i][1] - self.position_precedente[1]) ** 2))
        acts.sort(key=lambda x: x[2])
        best_acts = []
        length = min(taille, len(acts))
        for i in range(length):
            best_acts.append([acts[i][0], acts[i][1]])
        return best_acts

    def MinMax(self):
        actions = [self.Actions(self.maxAction), []]
        if not actions[0]:
            return None
        for i in range(len(actions[0])):
            self.grille[actions[0][i][0]][actions[0][i][1]] = self.tour
            position_temp = self.position_precedente
            self.position_precedente = [actions[0][i][0], actions[0][i][1]]
            min_utility = self.Min_AB(-10000, 10000, 1)
            self.grille[actions[0][i][0]][actions[0][i][1]] = " "
            self.position_precedente = position_temp
            actions[1].append(min_utility)
        index = actions[1].index(max(actions[1]))
        return [actions[0][index], actions[1][index]]

    def Max_AB(self, alpha, beta, profondeur):
        if self.gagnant() is not False or self.matchNul():
            return self.utility()
        if profondeur > self.limite:
            return self.utility()
        actions = [self.Actions(self.maxAction - profondeur)]
        joueur = self.tour
        max_utility = -10000
        for i in range(len(actions[0])):
            self.grille[actions[0][i][0]][actions[0][i][1]] = joueur
            position_temp = self.position_precedente
            self.position_precedente = [actions[0][i][0], actions[0][i][1]]
            max_utility = max(max_utility, self.Min_AB(alpha, beta, profondeur + 1))
            self.grille[actions[0][i][0]][actions[0][i][1]] = " "
            self.position_precedente = position_temp
            if max_utility >= beta:
                return max_utility
            alpha = max(alpha, max_utility)
        return max_utility

    def Min_AB(self, alpha, beta, profondeur):
        if self.gagnant() is not False or self.matchNul():
            return self.utility()
        if profondeur > self.limite:
            return self.utility()
        actions = [self.Actions(self.maxAction - profondeur)]
        joueur = 'B' if self.tour == 'N' else 'N'
        min_utility = 10000
        for i in range(len(actions[0])):
            self.grille[actions[0][i][0]][actions[0][i][1]] = joueur
            position_temp = self.position_precedente
            self.position_precedente = [actions[0][i][0], actions[0][i][1]]
            min_utility = min(min_utility, self.Max_AB(alpha, beta, profondeur + 1))
            self.grille[actions[0][i][0]][actions[0][i][1]] = " "
            self.position_precedente = position_temp
            if min_utility <= alpha:
                return min_utility
            beta = min(beta, min_utility)
        return min_utility


def _first_empty(board):
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)


def get_move(board, color):
    try:
        stones = [(r, c) for r in range(SIZE) for c in range(SIZE)
                  if board[r][c] != 0]
        if not stones:
            return (7, 7)
        me = 'N' if color == "black" else 'B'  # noir=black(1), blanc=white(2)
        g = _Gomoku()
        for r in range(SIZE):
            for c in range(SIZE):
                v = board[r][c]
                g.grille[r][c] = 'N' if v == 1 else ('B' if v == 2 else ' ')
        g.tour = me
        g.position_precedente = [7, 7]
        best = g.MinMax()
        if best is not None:
            r, c = best[0][0], best[0][1]
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == 0:
                return (r, c)
        return _first_empty(board)
    except Exception:
        return _first_empty(board)
