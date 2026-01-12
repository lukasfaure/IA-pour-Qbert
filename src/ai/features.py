from typing import List, Tuple

from game.state import GameState
from game.constants import CUBE_STATE_FINAL, GRID_HEIGHT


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

    # Validité des 4 actions (1 = mène sur la pyramide, 0 = tombe)
    def is_valid_move(row, col, action):
        if action == "up_left":
            nr, nc = row - 1, col - 1
        elif action == "up_right":
            nr, nc = row - 1, col
        elif action == "down_left":
            nr, nc = row + 1, col
        else:  # down_right
            nr, nc = row + 1, col + 1

        # Vérifier bornes par rapport à la grille
        if nr < 0 or nr >= len(state.grid):
            return 0
        if nc < 0 or nc > nr:
            return 0
        return 1

    valid_ul = is_valid_move(qr, qc, "up_left")
    valid_ur = is_valid_move(qr, qc, "up_right")
    valid_dl = is_valid_move(qr, qc, "down_left")
    valid_dr = is_valid_move(qr, qc, "down_right")

    # Indique si l'ennemi proche est d'un type potentiellement mortel
    deadly_types = {"coily_snake", "red_ball", "ugg", "wrong_way"}
    nearest_deadly = 0
    # Recompute nearest enemy type-aware
    dmin = 999
    for e in state.enemies:
        if not e.active:
            continue
        dr = e.row - qr
        dc = e.col - qc
        d = abs(dr) + abs(dc)
        if d < dmin:
            dmin = d
            nearest_deadly = 1 if e.type in deadly_types else 0

    return (
        qr, qc, final_bin, dist_bin, dr_code, dc_code,
        valid_ul, valid_ur, valid_dl, valid_dr, nearest_deadly
    )


def _normalize_pos(value: int) -> float:
    if GRID_HEIGHT <= 1:
        return 0.0
    return value / float(GRID_HEIGHT - 1)


def extract_state_dqn(state: GameState, max_enemies: int = 6) -> Tuple[float, ...]:
    """
    Etat plus riche pour le DQN.
    - grille complete (28 cubes) normalisee
    - position de Q*bert
    - avancement (ratio cubes finalises)
    - informations sur ennemis et disques
    - niveau, round, vies, freeze timer
    """
    features: List[float] = []

    total_cubes = sum(len(row) for row in state.grid)
    final_ratio = _count_final_cubes(state) / total_cubes if total_cubes else 0.0

    for row in state.grid:
        for v in row:
            features.append(v / 2.0)

    qr, qc = state.qbert_pos
    features.extend([_normalize_pos(qr), _normalize_pos(qc)])
    features.append(final_ratio)

    def is_valid_move(row: int, col: int, action: str) -> float:
        if action == "up_left":
            nr, nc = row - 1, col - 1
        elif action == "up_right":
            nr, nc = row - 1, col
        elif action == "down_left":
            nr, nc = row + 1, col
        else:  # down_right
            nr, nc = row + 1, col + 1

        if nr < 0 or nr >= len(state.grid):
            return 0.0
        if nc < 0 or nc > nr:
            return 0.0
        return 1.0

    features.extend(
        [
            is_valid_move(qr, qc, "up_left"),
            is_valid_move(qr, qc, "up_right"),
            is_valid_move(qr, qc, "down_left"),
            is_valid_move(qr, qc, "down_right"),
        ]
    )

    level_norm = min(state.level, 5) / 5.0
    round_norm = min(state.round, 4) / 4.0
    lives_norm = min(state.lives, 5) / 5.0
    freeze_norm = min(state.freeze_timer, 10) / 10.0
    features.extend([level_norm, round_norm, lives_norm, freeze_norm])

    type_map = {
        "coily_egg": 0,
        "coily_snake": 1,
        "red_ball": 2,
        "green_ball": 3,
        "slick": 4,
        "sam": 5,
        "ugg": 6,
        "wrong_way": 7,
    }
    max_type = max(type_map.values()) or 1

    active_enemies = [e for e in state.enemies if e.active]
    active_enemies.sort(key=lambda e: abs(e.row - qr) + abs(e.col - qc))

    for e in active_enemies[:max_enemies]:
        row_norm = _normalize_pos(e.row)
        col_norm = _normalize_pos(e.col)
        type_norm = type_map.get(e.type, 0) / float(max_type)
        features.extend([1.0, row_norm, col_norm, type_norm])

    for _ in range(max_enemies - len(active_enemies)):
        features.extend([0.0, 0.0, 0.0, 0.0])

    left_disc = next((d for d in state.discs if d.side == "left"), None)
    right_disc = next((d for d in state.discs if d.side == "right"), None)

    def _disc_features(disc):
        if disc is None:
            return [0.0, 0.0, 0.0]
        return [1.0, _normalize_pos(disc.row), 1.0 if disc.active else 0.0]

    features.extend(_disc_features(left_disc))
    features.extend(_disc_features(right_disc))

    return tuple(features)
