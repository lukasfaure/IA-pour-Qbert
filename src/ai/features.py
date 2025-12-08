from typing import Tuple

from game.state import GameState
from game.constants import CUBE_STATE_FINAL


def _count_final_cubes(state: GameState) -> int:
    """Nombre de cubes en état FINAL sur la pyramide."""
    count = 0
    for row in state.grid:
        for v in row:
            if v == CUBE_STATE_FINAL:
                count += 1
    return count


def _bin_final_cubes(n_final: int) -> int:
    """
    Discrétise le nombre de cubes finalisés :
      0 : peu (début de partie)
      1 : milieu
      2 : presque fini
    """
    if n_final < 10:
        return 0
    elif n_final < 20:
        return 1
    else:
        return 2


def _nearest_enemy_info(state: GameState) -> Tuple[int, int, int]:
    """
    Renvoie (dist_bin, dr_code, dc_code) pour l'ennemi actif le plus proche.

      - dist_bin ∈ {0,1,2,3}  : distance de Manhattan bornée
      - dr_code ∈ {0,1,2}     : ennemi au-dessus / même ligne / en dessous
      - dc_code ∈ {0,1,2}     : ennemi à gauche / même col / à droite
    Si aucun ennemi actif : on renvoie une distance grande et neutre.
    """
    qr, qc = state.qbert_pos
    dmin = 999
    best_dr = 0
    best_dc = 0

    for e in state.enemies:
        if not e.active:
            continue
        dr = e.row - qr
        dc = e.col - qc
        d = abs(dr) + abs(dc)
        if d < dmin:
            dmin = d
            best_dr = dr
            best_dc = dc

    if dmin == 999:
        # pas d'ennemi : on met une distance "loin" et direction neutre
        dist_bin = 3
        dr_code = 1  # "même ligne"
        dc_code = 1  # "même colonne"
    else:
        # distance discrétisée
        if dmin <= 1:
            dist_bin = 0
        elif dmin <= 2:
            dist_bin = 1
        elif dmin <= 4:
            dist_bin = 2
        else:
            dist_bin = 3

        # encode dr : -1 -> 0 (ennemi au-dessus), 0 -> 1, +1 -> 2 (en dessous)
        if best_dr < 0:
            dr_code = 0
        elif best_dr == 0:
            dr_code = 1
        else:
            dr_code = 2

        # encode dc : -1 -> 0 (à gauche), 0 -> 1, +1 -> 2 (à droite)
        if best_dc < 0:
            dc_code = 0
        elif best_dc == 0:
            dc_code = 1
        else:
            dc_code = 2

    return dist_bin, dr_code, dc_code


def extract_state(state: GameState) -> Tuple[int, ...]:
    """
    État compact pour le Q-learning :

      (q_row, q_col, final_bin, dist_bin, dr_code, dc_code)

    - q_row, q_col : position actuelle
    - final_bin    : niveau d'avancement de la pyramide
    - dist_bin     : distance approx. du danger
    - dr_code      : ennemi plutôt au-dessus / même ligne / en dessous
    - dc_code      : ennemi plutôt à gauche / même colonne / à droite
    """
    qr, qc = state.qbert_pos
    n_final = _count_final_cubes(state)
    final_bin = _bin_final_cubes(n_final)
    dist_bin, dr_code, dc_code = _nearest_enemy_info(state)

    return (qr, qc, final_bin, dist_bin, dr_code, dc_code)
