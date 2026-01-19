from __future__ import annotations

import random
from collections import deque
from typing import Tuple

import config
from .state import GameState, create_initial_grid, Enemy, Disc
from .constants import (
    GRID_HEIGHT,
    CUBE_STATE_START,
    CUBE_STATE_INTERMEDIATE,
    CUBE_STATE_FINAL,
)

# Actions possibles côté joueur / IA.
# 'noop' est une action interne, utilisée uniquement par le moteur de jeu.
ACTIONS = ["up_left", "up_right", "down_left", "down_right"]


class QbertEnv:
    """
    Environnement Q*bert : gère l'état du jeu, la logique des sauts,
    des ennemis, des disques, du score et des vies.
    """

    def __init__(self, level: int = 1):
        # auto_update_enemies : si True, les ennemis sont mis à jour à chaque
        # appel de step() (utile pour l'entraînement). Dans la démo Pygame
        # on peut désactiver cette option pour piloter les updates via un
        # timer séparé et éviter les doubles updates.
        self.level = level
        self.auto_update_enemies = True
        self.enemy_update_skip = 2
        self.enemy_spawn_multiplier = 1.0
        self.state: GameState | None = None
        self.prev_qbert_pos: tuple[int, int] | None = None
        self._enemy_step_counter = 0
        self.recent_positions = deque(maxlen=6)
        self.visited_positions: set[tuple[int, int]] = set()
        self.critical_bonus_awarded: set[tuple[int, int]] = set()
        self.potential_gamma = 0.99
        self.total_cubes = GRID_HEIGHT * (GRID_HEIGHT + 1) // 2

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------
    def reset(self):
        """
        Réinitialise l'état de jeu.

        - Si aucune partie n'est en cours ou après un GAME OVER :
          nouvelle partie (niveau 1, round 1, score 0, vies reset).

        - Si le round précédent est terminé (round_complete=True, sans game_over) :
          on avance au round suivant. Après le round 4, on passe
          au niveau suivant et on revient au round 1.
          Le score et les vies sont conservés.
        """
        previous_state = self.state

        # Cas 1 : aucune partie encore, ou game over -> nouvelle partie
        if previous_state is None or previous_state.game_over:
            level = 1
            round_ = 1
            score = 0
            lives = config.START_LIVES

        # Cas 2 : round terminé sans game over -> nouveau round / niveau
        elif previous_state.round_complete and not previous_state.game_over:
            level = previous_state.level
            round_ = previous_state.round

            if round_ < 4:
                round_ += 1
            else:
                # fin du 4ᵉ round : on passe au niveau suivant, round 1
                level += 1
                round_ = 1

            score = previous_state.score
            lives = previous_state.lives

        # Cas de secours : on repart sur une nouvelle partie
        else:
            level = 1
            round_ = 1
            score = 0
            lives = config.START_LIVES

        self.level = level  # on garde self.level cohérent

        # Nouvelle pyramide pour le round courant
        grid = create_initial_grid()
        qbert_pos = (0, 0)  # sommet

        enemies = [Enemy(row=0, col=0, type="coily_egg")]
        discs = self._create_discs_for_round(level, round_)

        self.state = GameState(
            grid=grid,
            qbert_pos=qbert_pos,
            level=level,
            round=round_,
            score=score,
            lives=lives,
            enemies=enemies,
            discs=discs,
        )
        self.critical_bonus_awarded = set()
        self._apply_jump_on_cube(self.state, 0, 0)
        self.prev_qbert_pos = None
        self._enemy_step_counter = 0
        self.recent_positions = deque(maxlen=6)
        self.visited_positions = {qbert_pos}
        self.recent_positions.append(qbert_pos)
        return self.state

    def _create_discs_for_round(self, level: int, round_: int) -> list[Disc]:
        """
        Crée la liste des disques en fonction du niveau et du round.
        Implémentation fidèle pour le level 1, approximation simple pour les suivants.
        """
        discs: list[Disc] = []

        # Level 1 : d'après le tableau arcade
        if level == 1:
            if round_ in (1, 2, 4):
                # 2 disques
                discs.append(Disc(row=GRID_HEIGHT - 2, side="left"))
                discs.append(Disc(row=GRID_HEIGHT - 2, side="right"))
            elif round_ == 3:
                # 1 disque (on le met à gauche pour l'instant)
                discs.append(Disc(row=GRID_HEIGHT - 2, side="left"))
            return discs

        # Niveaux > 1 : par défaut, on met 2 disques (simple)
        discs.append(Disc(row=GRID_HEIGHT - 2, side="left"))
        discs.append(Disc(row=GRID_HEIGHT - 2, side="right"))
        return discs

    def _get_round_bonus(self, level: int, round_: int) -> int:
        """
        Bonus de fin de round d'après le tableau arcade :

        Level 1 : 1000, 1250, 1500, 1750
        Level 2 : 2000, 2250, 2500, 2750
        Level 3 : 3000, 3250, 3500, 3750
        Level 4 : 4000, 4250, 4500, 4750
        Level 5+ : 5000 (quel que soit le round)
        """
        if level >= 5:
            return 5000
        # niveau 1..4
        base = 1000 * level
        # round : 1 -> +0, 2 -> +250, 3 -> +500, 4 -> +750
        return base + 250 * (round_ - 1)

    def _potential_from_count(self, final_cubes: int) -> float:
        if self.total_cubes <= 0:
            return 0.0
        return (final_cubes / self.total_cubes) * 100.0

    def _potential_shaping(self, prev_potential: float, next_potential: float) -> float:
        return self.potential_gamma * next_potential - prev_potential

    def _potential_bonus(self, prev_potential: float, state: GameState) -> float:
        next_potential = self._potential_from_count(self._count_final_cubes(state))
        return self._potential_shaping(prev_potential, next_potential)

    def step(self, action: str):
        """
        Avance le jeu d'un "pas".
        - action = mouvement de Q*bert ("up_left", etc.)
        - action = "noop" : Q*bert ne bouge pas, seuls les ennemis avancent.

        Retourne : (state, reward, done, info)
        """
        assert self.state is not None, "Appel à step() avant reset()."
        state = self.state

        reward = 0
        prev_potential = self._potential_from_count(self._count_final_cubes(state))

        # ------------------------------------------------------------------
        # Cas particulier : 'noop' -> Q*bert ne bouge pas, mais le monde avance
        # (ennemis, collisions, fin de round).
        # ------------------------------------------------------------------
        if action == "noop":
            # 1) mise à jour des ennemis
            reward += self._update_enemies(state)

            # 2) collisions éventuelles avec Q*bert
            reward += self._apply_enemy_collision(state)

            # 3) fin de round ?
            reward += self._maybe_complete_round(state)
            reward += self._potential_bonus(prev_potential, state)

            done = state.round_complete or state.game_over
            reward -= 1.0
            self.state = state
            return state, reward, done, {}

        # ------------------------------------------------------------------
        # Cas standard : Q*bert se déplace
        # ------------------------------------------------------------------
        # Optionnellement, on met à jour les ennemis avant le mouvement du
        # joueur (utile pendant l'entraînement pour que l'agent observe
        # des ennemis dynamiques). En démo Pygame, on peut désactiver cela
        # et piloter les updates via des évènements.
        old_pos = state.qbert_pos
        if self.auto_update_enemies:
            self._enemy_step_counter += 1
            skip = max(1, int(self.enemy_update_skip))
            if self._enemy_step_counter % skip == 0:
                reward += self._update_enemies(state)
                reward += self._apply_enemy_collision(state)
                if state.game_over or state.qbert_pos != old_pos:
                    reward += self._potential_bonus(prev_potential, state)
                    done = state.round_complete or state.game_over
                    reward -= 1.0
                    self.state = state
                    self.prev_qbert_pos = None
                    return state, reward, done, {"event": "enemy_collision"}
        new_row, new_col = self._move_qbert(old_pos, action)

        # 1) Q*bert saute hors de la pyramide ?
        if not self._is_valid_position(new_row, new_col):
            # possibilité d'utiliser un disque
            disc_used, coily_bonus = self._check_disc_use(state, old_pos, action)
            if disc_used:
                # Q*bert utilise un disque : téléportation au sommet,
                # pas de changement de couleur de cube, juste un petit coût.
                reward += coily_bonus
                reward += self._potential_bonus(prev_potential, state)
                done = state.round_complete or state.game_over
                reward -= 1.0
                self.state = state
                self.prev_qbert_pos = None
                self.recent_positions = deque(maxlen=6)
                self.recent_positions.append(state.qbert_pos)
                self.visited_positions.add(state.qbert_pos)
                return state, reward, done, {"event": "disc"}

            # sinon, Q*bert tombe dans le vide
            reward += self._handle_fall(state)
            reward += self._potential_bonus(prev_potential, state)
            done = state.game_over  # fin de partie si plus de vie
            reward -= 1.0
            self.state = state
            self.prev_qbert_pos = None
            return state, reward, done, {"event": "fall"}

        # 2) déplacement normal dans la pyramide
        prev_dist = self._nearest_uncolored_distance(state, old_pos)
        prev_deadly_dist = self._nearest_deadly_distance(state, old_pos)
        prev_final = self._count_final_cubes(state)
        state.qbert_pos = (new_row, new_col)
        if self.prev_qbert_pos is not None and (new_row, new_col) == self.prev_qbert_pos:
            reward -= 5.0
        if (new_row, new_col) in self.recent_positions:
            reward -= 2.0
        else:
            if (new_row, new_col) not in self.visited_positions:
                reward += 2.0
                self.visited_positions.add((new_row, new_col))
        self.recent_positions.append((new_row, new_col))

        # 3) changement de couleur du cube selon le niveau
        landing_was_final = state.grid[new_row][new_col] == CUBE_STATE_FINAL
        reward += self._apply_jump_on_cube(state, new_row, new_col, prev_potential)
        if landing_was_final:
            reward -= 1.0
        new_final = self._count_final_cubes(state)
        delta_final = new_final - prev_final
        if delta_final != 0:
            reward += delta_final * 40

        # 4) petite pénalité par saut (pour éviter le spam)
        reward -= 1.0

        # 4b) shaping : se rapprocher d'un cube non final
        new_dist = self._nearest_uncolored_distance(state, state.qbert_pos)
        if new_dist < prev_dist:
            reward += 0.5
        elif new_dist > prev_dist:
            reward -= 0.5

        # 4c) shaping : s'éloigner des ennemis mortels quand ils sont proches
        new_deadly_dist = self._nearest_deadly_distance(state, state.qbert_pos)
        if (
            prev_deadly_dist is not None
            and new_deadly_dist is not None
            and prev_deadly_dist <= 2
        ):
            if new_deadly_dist > prev_deadly_dist:
                reward += 0.5
            elif new_deadly_dist < prev_deadly_dist:
                reward -= 0.5

        # 5) collisions avec les ennemis déjà présents sur la pyramide
        reward += self._apply_enemy_collision(state)

        # 6) fin de round ?
        reward += self._maybe_complete_round(state)

        done = state.round_complete or state.game_over
        reward -= 1.0
        self.state = state
        self.prev_qbert_pos = old_pos
        return state, reward, done, {}

    # ------------------------------------------------------------------
    # Méthodes internes : Q*bert
    # ------------------------------------------------------------------

    def _handle_fall(self, state: GameState):
        """
        Gère la chute de Q*bert en dehors de la pyramide.
        Retourne la pénalité associée.
        """
        # Pénalité pour encourager l'agent à éviter les chutes/contacts
        # avec ennemis mortels, sans écraser tout le signal de récompense.
        reward = -300

        state.lives -= 1
        if state.lives <= 0:
            state.game_over = True
            reward -= 200
        else:
            # respawn au sommet sans modifier la grille
            state.qbert_pos = (0, 0)
            self.recent_positions = deque(maxlen=6)
            self.recent_positions.append(state.qbert_pos)
            self.visited_positions.add(state.qbert_pos)

        return reward

    def _move_qbert(self, pos: Tuple[int, int], action: str):
        """
        Traduit une action en déplacement (row, col) pour Q*bert.
        """
        row, col = pos
        if action == "up_left":
            return row - 1, col - 1
        if action == "up_right":
            return row - 1, col
        if action == "down_left":
            return row + 1, col
        if action == "down_right":
            return row + 1, col + 1
        return row, col

    def _is_valid_position(self, row: int, col: int):
        """
        Indique si la position (row, col) se trouve sur la pyramide.
        """
        if row < 0 or row >= GRID_HEIGHT:
            return False
        if col < 0 or col > row:
            return False
        return True

    def _apply_jump_on_cube(
        self,
        state: GameState,
        row: int,
        col: int,
        prev_potential: float | None = None,
    ) -> float:
        """
        Applique les règles de changement de couleur selon le niveau.
        Retourne le reward gagné pour ce saut (points pour les cubes).
        """
        current = state.grid[row][col]
        reward = 0
        changed = False
        critical_positions = {(GRID_HEIGHT - 1, 0), (GRID_HEIGHT - 1, GRID_HEIGHT - 1)}

        # LEVEL 1 : un seul saut -> final
        if state.level == 1:
            if current != CUBE_STATE_FINAL:
                state.grid[row][col] = CUBE_STATE_FINAL
                # Augmentation de la récompense locale pour encourager
                # l'agent à colorier toutes les cases.
                reward += 80
                state.score += 80
                changed = True

        # LEVEL 2 : START -> INTERMEDIATE -> FINAL
        elif state.level == 2:
            if current == CUBE_STATE_START:
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                reward += 10
                state.score += 10
                changed = True
            elif current == CUBE_STATE_INTERMEDIATE:
                state.grid[row][col] = CUBE_STATE_FINAL
                reward += 40
                state.score += 40
                changed = True
            # sur FINAL : rien

        # LEVEL 3+ :
        # START -> INTER -> FINAL puis FINAL -> INTER si on ressaute
        else:
            if current == CUBE_STATE_START:
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                reward += 10
                state.score += 10
                changed = True
            elif current == CUBE_STATE_INTERMEDIATE:
                state.grid[row][col] = CUBE_STATE_FINAL
                reward += 40
                state.score += 40
                changed = True
            elif current == CUBE_STATE_FINAL:
                # cube régresse vers l'état intermédiaire
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                # tu peux ajouter une pénalité si tu veux :
                # reward -= 5
                changed = True

        if not changed:
            reward += 0
        elif (row, col) in critical_positions:
            if (row, col) not in self.critical_bonus_awarded:
                reward += 200
                self.critical_bonus_awarded.add((row, col))

        if prev_potential is not None:
            next_potential = self._potential_from_count(self._count_final_cubes(state))
            reward += self._potential_shaping(prev_potential, next_potential)

        return reward

    def _nearest_uncolored_distance(self, state: GameState, pos: tuple[int, int]) -> int:
        """
        Distance Manhattan vers le cube non final le plus proche.
        """
        pr, pc = pos
        best = None
        for r, row in enumerate(state.grid):
            for c, value in enumerate(row):
                if value != CUBE_STATE_FINAL:
                    d = abs(r - pr) + abs(c - pc)
                    if best is None or d < best:
                        best = d
        return best if best is not None else 0

    def _nearest_deadly_distance(self, state: GameState, pos: tuple[int, int]) -> int | None:
        """
        Distance Manhattan vers l'ennemi mortel le plus proche, ou None s'il n'y en a pas.
        """
        deadly_types = {"coily_snake", "red_ball", "ugg", "wrong_way"}
        pr, pc = pos
        best = None
        for enemy in state.enemies:
            if not enemy.active or enemy.type not in deadly_types:
                continue
            d = abs(enemy.row - pr) + abs(enemy.col - pc)
            if best is None or d < best:
                best = d
        return best

    def _all_cubes_final(self, state: GameState):
        """
        Retourne True si tous les cubes sont en état FINAL.
        """
        for row in state.grid:
            for value in row:
                if value != CUBE_STATE_FINAL:
                    return False
        return True

    def _count_final_cubes(self, state: GameState) -> int:
        """
        Compte le nombre de cubes en état FINAL.
        """
        count = 0
        for row in state.grid:
            for value in row:
                if value == CUBE_STATE_FINAL:
                    count += 1
        return count

    def _maybe_complete_round(self, state: GameState):
        """
        Si tous les cubes sont final et que le round n'est pas encore marqué
        comme terminé, met fin au round et ajoute le bonus correspondant.
        Retourne la récompense associée (0 ou bonus fixe de fin de round).
        """
        if state.round_complete:
            return 0

        if self._all_cubes_final(state):
            state.round_complete = True
            state.score += 10000.0
            return 10000.0

        return 0
    def _allowed_random_enemies(self, level: int, round_: int) -> set[str]:
        """
        Renvoie l'ensemble des types d'ennemis qui peuvent apparaître
        aléatoirement pour un (niveau, round) donné.
        """
        if level == 1:
            if round_ in (1, 2):
                # Round 1 & 2 : Red Balls, Coily (Coily géré à part)
                return {"red_ball"}
            elif round_ == 3:
                # Coily, Green Ball, Ugg/Wrong-Way, Slick/Sam
                return {"green_ball", "ugg", "wrong_way", "slick", "sam"}
            elif round_ == 4:
                # Red Balls, Coily, Green Ball, Slick/Sam
                return {"red_ball", "green_ball", "slick", "sam"}

        # Niveaux supérieurs : tous les ennemis sont possibles
        return {"red_ball", "green_ball", "slick", "sam", "ugg", "wrong_way"}

    def _check_disc_use(
        self,
        state: GameState,
        old_pos: tuple[int, int],
        action: str,
    ) -> tuple[bool, int]:
        """
        Vérifie si Q*bert saute sur un disque.
        Si oui :
        - désactive le disque
        - téléporte Q*bert au sommet
        - ajoute un bonus de score
        Retourne (utilise, bonus_disque).
        """
        row, col = old_pos
        trapped_coilies = [
            enemy
            for enemy in state.enemies
            if enemy.active
            and enemy.type == "coily_snake"
            and abs(enemy.row - row) + abs(enemy.col - col) <= 1
        ]
        coily_trapped = bool(trapped_coilies)

        for disc in state.discs:
            if not disc.active:
                continue

            if disc.side == "left":
                # disque attaché au cube (disc.row, 0),
                # utilisé en sautant vers haut-gauche (hors pyramide)
                if row == disc.row and col == 0 and action == "up_left":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    if coily_trapped:
                        for enemy in trapped_coilies:
                            enemy.active = False
                        disc_reward = 3000
                    else:
                        disc_reward = 200
                    state.score += disc_reward
                    self.recent_positions.clear()
                    return True, disc_reward

            elif disc.side == "right":
                # disque attaché au cube (disc.row, disc.row),
                # utilisé en sautant vers haut-droite (hors pyramide)
                if row == disc.row and col == disc.row and action == "up_right":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    if coily_trapped:
                        for enemy in trapped_coilies:
                            enemy.active = False
                        disc_reward = 3000
                    else:
                        disc_reward = 200
                    state.score += disc_reward
                    self.recent_positions.clear()
                    return True, disc_reward

        return False, 0

    # ------------------------------------------------------------------
    # Gestion des ennemis
    # ------------------------------------------------------------------

    def _update_enemies(self, state: GameState):
        """
        Met à jour tous les ennemis et retourne une récompense éventuelle
        (par exemple quand Coily tombe dans le vide).
        """
        reward = 0

        # Si la boule verte a été attrapée récemment, on gèle les ennemis :
        # aucun déplacement ni nouveau spawn tant que freeze_timer > 0.
        if state.freeze_timer > 0:
            state.freeze_timer -= 1
            return reward

        for enemy in state.enemies:
            if not enemy.active:
                continue

            if enemy.type == "coily_egg":
                self._update_coily_egg(enemy, state)
            elif enemy.type == "coily_snake":
                reward += self._update_coily_snake(enemy, state)
            elif enemy.type == "red_ball":
                self._update_red_ball(enemy, state)
            elif enemy.type == "green_ball":
                self._update_green_ball(enemy, state)
            elif enemy.type in ("slick", "sam"):
                self._update_slick_sam(enemy, state)
            elif enemy.type == "ugg":
                self._update_ugg(enemy, state)
            elif enemy.type == "wrong_way":
                self._update_wrong_way(enemy, state)

        # Si aucun Coily actif (œuf ou serpent) et que la manche continue,
        # on respawn un œuf.
        has_active_coily = any(
            e.active and e.type in ("coily_egg", "coily_snake")
            for e in state.enemies
        )
        if (
            not has_active_coily
            and not state.round_complete
            and not state.game_over
        ):
            state.enemies.append(Enemy(row=0, col=0, type="coily_egg"))

        # Occasionnellement, on fait apparaître des boules, Slick/Sam
        # et Ugg/Wrong-Way, selon le (niveau, round).
        if not state.round_complete and not state.game_over:
            allowed = self._allowed_random_enemies(state.level, state.round)
            r = random.random()
            spawn_mult = max(0.0, min(self.enemy_spawn_multiplier, 1.0))

            if "red_ball" in allowed and r < 0.05 * spawn_mult:
                state.enemies.append(Enemy(row=0, col=0, type="red_ball"))
            elif "green_ball" in allowed and r < 0.07 * spawn_mult:
                state.enemies.append(Enemy(row=0, col=0, type="green_ball"))
            elif "slick" in allowed and r < 0.09 * spawn_mult:
                state.enemies.append(Enemy(row=0, col=0, type="slick"))
            elif "sam" in allowed and r < 0.11 * spawn_mult:
                state.enemies.append(Enemy(row=0, col=0, type="sam"))
            elif "ugg" in allowed and r < 0.13 * spawn_mult:
                state.enemies.append(Enemy(row=GRID_HEIGHT - 1, col=0, type="ugg"))
            elif "wrong_way" in allowed and r < 0.15 * spawn_mult:
                state.enemies.append(
                    Enemy(row=GRID_HEIGHT - 1, col=GRID_HEIGHT - 1, type="wrong_way")
                )

        return reward

    def _update_slick_sam(self, enemy: Enemy, state: GameState):
        """
        Déplacement de Slick & Sam : ils descendent la pyramide
        et re-colorent les cubes vers l'état précédent.
        """
        if not enemy.active:
            return

        # simple descente verticale pour commencer
        new_row = enemy.row + 1
        new_col = enemy.col

        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        # effet sur le cube : on décrémente la couleur si possible
        cur_val = state.grid[new_row][new_col]
        if cur_val > 0:
            state.grid[new_row][new_col] = cur_val - 1

        enemy.row = new_row
        enemy.col = new_col

        # Arrivé en bas -> disparition
        if enemy.row >= GRID_HEIGHT - 1:
            enemy.active = False

    def _update_red_ball(self, enemy: Enemy, state: GameState):
        """
        Fait tomber une boule rouge dans la pyramide.
        Elle descend d'une rangée en diagonale (gauche/droite).
        Quand elle atteint le bas ou sort, on la désactive.
        """
        if not enemy.active:
            return
        if enemy.row >= GRID_HEIGHT - 1:
            enemy.active = False
            return

        candidates = [(enemy.row + 1, enemy.col), (enemy.row + 1, enemy.col + 1)]
        valid_moves = [pos for pos in candidates if self._is_valid_position(*pos)]
        if not valid_moves:
            enemy.active = False
            return

        new_row, new_col = random.choice(valid_moves)
        enemy.row = new_row
        enemy.col = new_col

    def _update_green_ball(self, enemy: Enemy, state: GameState):
        """
        Fait tomber une boule verte dans la pyramide, comme une boule rouge.
        """
        if not enemy.active:
            return
        if enemy.row >= GRID_HEIGHT - 1:
            enemy.active = False
            return

        candidates = [(enemy.row + 1, enemy.col), (enemy.row + 1, enemy.col + 1)]
        valid_moves = [pos for pos in candidates if self._is_valid_position(*pos)]
        if not valid_moves:
            enemy.active = False
            return

        new_row, new_col = random.choice(valid_moves)
        enemy.row = new_row
        enemy.col = new_col

    def _update_coily_egg(self, enemy: Enemy, state: GameState):
        """
        Fait descendre l'oeuf dans la pyramide.
        Ici : descente en diagonale gauche/droite, puis transformation en bas.
        """
        if enemy.row >= GRID_HEIGHT - 1:
            enemy.type = "coily_snake"
            return

        candidates = [(enemy.row + 1, enemy.col), (enemy.row + 1, enemy.col + 1)]
        valid_moves = [pos for pos in candidates if self._is_valid_position(*pos)]
        if not valid_moves:
            enemy.type = "coily_snake"
            return

        new_row, new_col = random.choice(valid_moves)
        enemy.row = new_row
        enemy.col = new_col

    def _update_coily_snake(self, enemy: Enemy, state: GameState):
        """
        Déplace Coily (serpent) vers Q*bert.
        Si le déplacement mène hors de la pyramide, Coily tombe dans le vide :
        - Coily est désactivé
        - une récompense est retournée
        """
        qr, qc = state.qbert_pos
        er, ec = enemy.row, enemy.col

        # Coily saute comme Q*bert : on choisit le mouvement valide
        # qui rapproche le plus de Q*bert (tie-break aléatoire).
        candidates = [
            (er - 1, ec - 1),  # up_left
            (er - 1, ec),      # up_right
            (er + 1, ec),      # down_left
            (er + 1, ec + 1),  # down_right
        ]
        valid_moves = [pos for pos in candidates if self._is_valid_position(*pos)]
        if not valid_moves:
            return 0

        best_dist = None
        best_moves: list[tuple[int, int]] = []
        for nr, nc in valid_moves:
            dist = abs(qr - nr) + abs(qc - nc)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_moves = [(nr, nc)]
            elif dist == best_dist:
                best_moves.append((nr, nc))

        new_er, new_ec = random.choice(best_moves)
        enemy.row, enemy.col = new_er, new_ec
        return 0

    def _handle_coily_fall_on_disc(self, state: GameState) -> int:
        """
        Quand Q*bert prend un disque, Coily tombe s'il est en mode serpent.
        Retourne le bonus associé.
        """
        bonus = 0
        for enemy in state.enemies:
            if enemy.active and enemy.type == "coily_snake":
                enemy.active = False
                state.score += 3000
                bonus += 3000
        return bonus

    # ------------------------------------------------------------------
    # Collisions
    # ------------------------------------------------------------------

    def _check_enemy_collision(self, state: GameState):
        """
        Retourne True si un ennemi actif occupe la même case que Q*bert.
        """
        return self._get_colliding_enemy(state) is not None

    def _get_colliding_enemy(self, state: GameState):
        """
        Renvoie l'ennemi qui collide avec Q*bert, ou None si aucun.
        """
        qr, qc = state.qbert_pos
        for enemy in state.enemies:
            if enemy.active and enemy.row == qr and enemy.col == qc:
                return enemy
        return None

    def _apply_enemy_collision(self, state: GameState):
        """
        Applique les effets d'une collision éventuelle entre Q*bert
        et un ennemi (mort, bonus, etc.). Retourne le reward associé.
        """
        enemy = self._get_colliding_enemy(state)
        if enemy is None:
            return 0

        # ennemis mortels
        if enemy.type in ("coily_snake", "red_ball", "ugg", "wrong_way"):
            return self._handle_fall(state)

        # boule verte bénéfique : bonus de score, disparition et freeze temporaire des ennemis
        if enemy.type == "green_ball":
            enemy.active = False
            state.score += 100
            # pendant quelques steps d'update_ennemis, on gèle tous les ennemis
            state.freeze_timer = 5  # valeur à ajuster selon le feeling (~durée du freeze)
            return 100

        # Slick & Sam : Q*bert les attrape, bonus de score
        if enemy.type in ("slick", "sam"):
            enemy.active = False
            state.score += 300
            return 300

        return 0
    def _update_ugg(self, enemy: Enemy, state: GameState):
        """
        Déplacement simple de Ugg : remonte le bord gauche de la pyramide.
        """
        if not enemy.active:
            return

        new_row = enemy.row - 1
        new_col = enemy.col  # reste sur le bord gauche (col = 0)

        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        enemy.row = new_row
        enemy.col = new_col

    def _update_wrong_way(self, enemy: Enemy, state: GameState):
        """
        Déplacement simple de Wrong-way : remonte le bord droit de la pyramide.
        """
        if not enemy.active:
            return

        new_row = enemy.row - 1
        new_col = enemy.col - 1  # suit le bord droit (col == row)

        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        enemy.row = new_row
        enemy.col = new_col
