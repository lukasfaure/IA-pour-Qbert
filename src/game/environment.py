from __future__ import annotations

import random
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

    def __init__(self, level: int = 1) -> None:
        self.level = level
        self.state: GameState | None = None

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def reset(self) -> GameState:
        """
        Réinitialise la partie / le round et renvoie le nouvel état.
        """
        grid = create_initial_grid()
        qbert_pos = (0, 0)  # sommet de la pyramide

        # Pour l'instant : un œuf de Coily au sommet.
        enemies = [Enemy(row=0, col=0, type="coily_egg")]

        # Deux disques : un à gauche, un à droite, sur l’avant-dernière rangée.
        discs = [
            Disc(row=GRID_HEIGHT - 2, side="left"),
            Disc(row=GRID_HEIGHT - 2, side="right"),
        ]

        self.state = GameState(
            grid=grid,
            qbert_pos=qbert_pos,
            level=self.level,
            score=0,
            lives=config.START_LIVES,
            enemies=enemies,
            discs=discs,
        )
        return self.state

    def step(self, action: str) -> tuple[GameState, int, bool, dict]:
        """
        Avance le jeu d'un "pas".
        - action = mouvement de Q*bert ("up_left", etc.)
        - action = "noop" : Q*bert ne bouge pas, seuls les ennemis avancent.

        Retourne : (state, reward, done, info)
        """
        assert self.state is not None, "Appel à step() avant reset()."
        state = self.state

        reward = 0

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

            done = state.round_complete or state.game_over
            self.state = state
            return state, reward, done, {}

        # ------------------------------------------------------------------
        # Cas standard : Q*bert se déplace
        # ------------------------------------------------------------------
        old_pos = state.qbert_pos
        new_row, new_col = self._move_qbert(old_pos, action)

        # 1) Q*bert saute hors de la pyramide ?
        if not self._is_valid_position(new_row, new_col):
            # possibilité d'utiliser un disque
            if self._check_disc_use(state, old_pos, action):
                # Q*bert utilise un disque : téléportation au sommet,
                # pas de changement de couleur de cube, juste un petit coût.
                reward -= 1
                done = state.round_complete or state.game_over
                self.state = state
                return state, reward, done, {"event": "disc"}

            # sinon, Q*bert tombe dans le vide
            reward += self._handle_fall(state)
            done = state.game_over  # fin de partie si plus de vie
            self.state = state
            return state, reward, done, {"event": "fall"}

        # 2) déplacement normal dans la pyramide
        state.qbert_pos = (new_row, new_col)

        # 3) changement de couleur du cube selon le niveau
        reward += self._apply_jump_on_cube(state, new_row, new_col)

        # 4) petite pénalité par saut (pour éviter le spam)
        reward -= 1

        # 5) collisions avec les ennemis déjà présents sur la pyramide
        reward += self._apply_enemy_collision(state)

        # 6) fin de round ?
        reward += self._maybe_complete_round(state)

        done = state.round_complete or state.game_over
        self.state = state
        return state, reward, done, {}

    # ------------------------------------------------------------------
    # Méthodes internes : Q*bert
    # ------------------------------------------------------------------

    def _handle_fall(self, state: GameState) -> int:
        """
        Gère la chute de Q*bert en dehors de la pyramide.
        Retourne la pénalité associée.
        """
        reward = -1000  # grosse pénalité pour la chute

        state.lives -= 1
        if state.lives <= 0:
            state.game_over = True
        else:
            # respawn au sommet sans modifier la grille
            state.qbert_pos = (0, 0)

        return reward

    def _move_qbert(self, pos: Tuple[int, int], action: str) -> tuple[int, int]:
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

    def _is_valid_position(self, row: int, col: int) -> bool:
        """
        Indique si la position (row, col) se trouve sur la pyramide.
        """
        if row < 0 or row >= GRID_HEIGHT:
            return False
        if col < 0 or col > row:
            return False
        return True

    def _apply_jump_on_cube(self, state: GameState, row: int, col: int) -> int:
        """
        Applique les règles de changement de couleur selon le niveau.
        Retourne le reward gagné pour ce saut (points pour les cubes).
        """
        current = state.grid[row][col]
        reward = 0

        # LEVEL 1 : un seul saut -> final
        if state.level == 1:
            if current != CUBE_STATE_FINAL:
                state.grid[row][col] = CUBE_STATE_FINAL
                reward += 25
                state.score += 25

        # LEVEL 2 : START -> INTERMEDIATE -> FINAL
        elif state.level == 2:
            if current == CUBE_STATE_START:
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                reward += 25
                state.score += 25
            elif current == CUBE_STATE_INTERMEDIATE:
                state.grid[row][col] = CUBE_STATE_FINAL
                reward += 25
                state.score += 25
            # sur FINAL : rien

        # LEVEL 3+ :
        # START -> INTER -> FINAL puis FINAL -> INTER si on ressaute
        else:
            if current == CUBE_STATE_START:
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                reward += 25
                state.score += 25
            elif current == CUBE_STATE_INTERMEDIATE:
                state.grid[row][col] = CUBE_STATE_FINAL
                reward += 25
                state.score += 25
            elif current == CUBE_STATE_FINAL:
                # cube régresse vers l'état intermédiaire
                state.grid[row][col] = CUBE_STATE_INTERMEDIATE
                # tu peux ajouter une pénalité si tu veux :
                # reward -= 5

        return reward

    def _all_cubes_final(self, state: GameState) -> bool:
        """
        Retourne True si tous les cubes sont en état FINAL.
        """
        for row in state.grid:
            for value in row:
                if value != CUBE_STATE_FINAL:
                    return False
        return True

    def _maybe_complete_round(self, state: GameState) -> int:
        """
        Si tous les cubes sont final et que le round n'est pas encore marqué
        comme terminé, met fin au round et ajoute le bonus correspondant.
        Retourne la récompense associée (0 ou 500).
        """
        if state.round_complete:
            return 0

        if self._all_cubes_final(state):
            state.round_complete = True
            state.score += 500
            return 500

        return 0

    def _check_disc_use(
        self,
        state: GameState,
        old_pos: tuple[int, int],
        action: str,
    ) -> bool:
        """
        Vérifie si Q*bert saute sur un disque.
        Si oui :
        - désactive le disque
        - téléporte Q*bert au sommet
        - ajoute un bonus de score
        Retourne True si un disque a été utilisé, sinon False.
        """
        row, col = old_pos

        for disc in state.discs:
            if not disc.active:
                continue

            if disc.side == "left":
                # disque attaché au cube (disc.row, 0),
                # utilisé en sautant vers haut-gauche (hors pyramide)
                if row == disc.row and col == 0 and action == "up_left":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    state.score += 100
                    return True

            elif disc.side == "right":
                # disque attaché au cube (disc.row, disc.row),
                # utilisé en sautant vers haut-droite (hors pyramide)
                if row == disc.row and col == disc.row and action == "up_right":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    state.score += 100
                    return True

        return False

    # ------------------------------------------------------------------
    # Gestion des ennemis
    # ------------------------------------------------------------------

    def _update_enemies(self, state: GameState) -> int:
        """
        Met à jour tous les ennemis et retourne une récompense éventuelle
        (par exemple quand Coily tombe dans le vide).
        """
        reward = 0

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

        # Occasionnellement, on fait apparaître des boules et Slick/Sam
        # en haut de la pyramide.
        if not state.round_complete and not state.game_over:
            r = random.random()
            if r < 0.05:  # ~5% de chance pour une boule rouge
                state.enemies.append(Enemy(row=0, col=0, type="red_ball"))
            elif r < 0.07:  # ~2% pour une boule verte
                state.enemies.append(Enemy(row=0, col=0, type="green_ball"))
            elif r < 0.09:  # ~2% pour Slick
                state.enemies.append(Enemy(row=0, col=0, type="slick"))
            elif r < 0.11:  # ~2% pour Sam
                state.enemies.append(Enemy(row=0, col=0, type="sam"))

        return reward

    def _update_slick_sam(self, enemy: Enemy, state: GameState) -> None:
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

    def _update_red_ball(self, enemy: Enemy, state: GameState) -> None:
        """
        Fait tomber une boule rouge dans la pyramide.
        Elle descend d'une rangée, en restant dans la pyramide si possible.
        Quand elle atteint le bas ou sort, on la désactive.
        """
        if not enemy.active:
            return

        new_row = enemy.row + 1
        new_col = enemy.col

        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        enemy.row = new_row
        enemy.col = new_col

        if enemy.row >= GRID_HEIGHT - 1:
            enemy.active = False

    def _update_green_ball(self, enemy: Enemy, state: GameState) -> None:
        """
        Fait tomber une boule verte dans la pyramide, comme une boule rouge.
        """
        if not enemy.active:
            return

        new_row = enemy.row + 1
        new_col = enemy.col

        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        enemy.row = new_row
        enemy.col = new_col

        if enemy.row >= GRID_HEIGHT - 1:
            enemy.active = False

    def _update_coily_egg(self, enemy: Enemy, state: GameState) -> None:
        """
        Fait descendre l'oeuf dans la pyramide.
        Ici : descente en diagonale droite jusqu'en bas, puis transformation.
        """
        if enemy.row < GRID_HEIGHT - 1:
            # toujours descendre en diagonale droite
            enemy.row += 1
            enemy.col = min(enemy.col + 1, enemy.row)
        else:
            # transformation en serpent
            enemy.type = "coily_snake"

    def _update_coily_snake(self, enemy: Enemy, state: GameState) -> int:
        """
        Déplace Coily (serpent) vers Q*bert.
        Si le déplacement mène hors de la pyramide, Coily tombe dans le vide :
        - Coily est désactivé
        - une récompense est retournée
        """
        qr, qc = state.qbert_pos
        er, ec = enemy.row, enemy.col

        # se rapprocher verticalement
        if qr > er:
            er += 1
        elif qr < er:
            er -= 1

        # se rapprocher horizontalement
        if qc > ec:
            ec += 1
        elif qc < ec:
            ec -= 1

        # vérifier si la nouvelle position est encore valide
        if not self._is_valid_position(er, ec):
            # Coily tombe dans le vide
            enemy.active = False
            state.score += 500
            return 500

        # sinon, on met simplement à jour sa position
        enemy.row, enemy.col = er, ec
        return 0

    # ------------------------------------------------------------------
    # Collisions
    # ------------------------------------------------------------------

    def _check_enemy_collision(self, state: GameState) -> bool:
        """
        Retourne True si un ennemi actif occupe la même case que Q*bert.
        """
        return self._get_colliding_enemy(state) is not None

    def _get_colliding_enemy(self, state: GameState) -> Enemy | None:
        """
        Renvoie l'ennemi qui collide avec Q*bert, ou None si aucun.
        """
        qr, qc = state.qbert_pos
        for enemy in state.enemies:
            if enemy.active and enemy.row == qr and enemy.col == qc:
                return enemy
        return None

    def _apply_enemy_collision(self, state: GameState) -> int:
        """
        Applique les effets d'une collision éventuelle entre Q*bert
        et un ennemi (mort, bonus, etc.). Retourne le reward associé.
        """
        enemy = self._get_colliding_enemy(state)
        if enemy is None:
            return 0

        # ennemis mortels
        if enemy.type in ("coily_snake", "red_ball"):
            return self._handle_fall(state)

        # boule verte bénéfique : bonus de score et disparition
        if enemy.type == "green_ball":
            enemy.active = False
            state.score += 100
            return 100

        # Slick & Sam : Q*bert les attrape, bonus de score
        if enemy.type in ("slick", "sam"):
            enemy.active = False
            state.score += 300
            return 300

        return 0