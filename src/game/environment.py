from __future__ import annotations
from typing import Tuple
from .state import GameState, create_initial_grid, Enemy, Disc
from .constants import (
    GRID_HEIGHT,
    CUBE_STATE_START,
    CUBE_STATE_FINAL,
)
import config
import random

# Actions possibles pour l’instant
ACTIONS = ["up_left", "up_right", "down_left", "down_right"]

class QbertEnv:
    def __init__(self, level: int = 1):
        self.level = level
        self.state: GameState | None = None

    #API principale

    def reset(self):
        grid = create_initial_grid()
        qbert_pos = (0, 0)  # sommet
        
        enemies = [Enemy(row=0, col=0, type="coily_egg")] # pour l'instant que ce type d'ennemi
          # deux disques : un à gauche, un à droite, sur l’avant-dernière rangée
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

    def step(self, action: str):


        assert self.state is not None
        state = self.state

        reward = 0
        old_pos = state.qbert_pos
        # calcul nouvelle position
        new_row, new_col = self._move_qbert(state.qbert_pos, action)

        #si la position est invalide, Q*bert tombe
        if not self._is_valid_position(new_row, new_col):
            if self._check_disc_use(state, old_pos, action):
                # Q*bert utilise un disque : il est téléporté en haut
                # pas de changement de couleur de cube, juste un petit coût de saut
                reward -= 1
                done = state.round_complete or state.game_over
                self.state = state
                return state, reward, done, {"event": "disc"}
            
            else :
                reward = self._handle_fall(state)
                done = state.game_over  # fin de partie si plus de vie
                self.state = state
                return state, reward, done, {"event": "fall"}

        
        # déplacement normal
        state.qbert_pos = (new_row, new_col)

        # 4. modification de la couleur du cube (Level 1: direct final)
        reward = 0
        current_color = state.grid[new_row][new_col]
        if current_color != CUBE_STATE_FINAL:
            state.grid[new_row][new_col] = CUBE_STATE_FINAL
            reward += 25  # valeur arcade approximative
            state.score += 25

        # 5. pénalité légère par saut
        reward -= 1
        
        # après le mouvement de Q*bert, on met à jour les ennemis
        reward += self._update_enemies(state)

        # collision avec Q*bert ?
        collided = self._get_colliding_enemy(state)
        if collided is not None:
            if collided.type in ("coily_egg", "coily_snake", "red_ball"):
                # ennemi mortel
                death_reward = self._handle_fall(state)  # perte de vie
                reward += death_reward
            elif collided.type == "green_ball":
                # boule verte bénéfique : bonus de score et disparition
                collided.active = False
                reward += 100
                state.score += 100
            
            
            
        # 6. vérification fin de round
        if self._all_cubes_final(state):
            state.round_complete = True
            reward += 500
            state.score += 500

        done = state.round_complete or state.game_over
        self.state = state
        return state, reward, done, {}

    # méthodes internes 

    def _handle_fall(self, state: GameState) -> int:
        """Gère la chute de Q*bert en dehors de la pyramide."""
        reward = -1000  # grosse pénalité pour la chute

        state.lives -= 1
        if state.lives <= 0:
            state.game_over = True
        else:
            # respawn au sommet sans modifier la grille
            state.qbert_pos = (0, 0)

        return reward

    def _move_qbert(self, pos: Tuple[int, int], action: str):
        row, col = pos
        if action == "up_left":
            return row - 1, col - 1
        elif action == "up_right":
            return row - 1, col
        elif action == "down_left":
            return row + 1, col
        elif action == "down_right":
            return row + 1, col + 1
        return row, col

    def _is_valid_position(self, row: int, col: int):
        if row < 0 or row >= GRID_HEIGHT:
            return False
        if col < 0 or col > row:
            return False
        return True

    def _all_cubes_final(self, state: GameState):
        for r in state.grid:
            for v in r:
                if v != CUBE_STATE_FINAL:
                    return False
        return True
    
    def _check_disc_use(self, state: GameState, old_pos: tuple[int, int], action: str) -> bool:
        """
        Vérifie si Q*bert saute sur un disque.
        Si oui :
        - désactive le disque
        - téléporte Q*bert au sommet
        - renvoie True
        Sinon renvoie False.
        """
        row, col = old_pos

        for disc in state.discs:
            if not disc.active:
                continue

            if disc.side == "left":
                # disque attaché au cube (disc.row, 0), utilisé en sautant vers haut-gauche (hors pyramide)
                if row == disc.row and col == 0 and action == "up_left":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    state.score += 100  # petit bonus pour l'utilisation du disque
                    return True

            elif disc.side == "right":
                # disque attaché au cube (disc.row, disc.row), utilisé en sautant vers haut-droite (hors pyramide)
                if row == disc.row and col == disc.row and action == "up_right":
                    disc.active = False
                    state.qbert_pos = (0, 0)
                    state.score += 100
                    return True

        return False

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

        # Si aucun Coily actif (œuf ou serpent) et que la manche continue, on respawn un œuf
        has_active_coily = any(
            e.active and e.type in ("coily_egg", "coily_snake")
            for e in state.enemies
        )  # any c'est un ou logique sur une liste de booléens
        if (not has_active_coily) and (not state.round_complete) and (not state.game_over):
            state.enemies.append(Enemy(row=0, col=0, type="coily_egg"))

        # Occasionnellement, on fait apparaître une boule rouge ou verte en haut de la pyramide
        if (not state.round_complete) and (not state.game_over):
            r = random.random()
            if r < 0.05:  # ~5% de chance pour une rouge
                state.enemies.append(Enemy(row=0, col=0, type="red_ball"))
            elif r < 0.07:  # ~2% pour une verte
                state.enemies.append(Enemy(row=0, col=0, type="green_ball"))

        return reward


    def _update_red_ball(self, enemy: Enemy, state: GameState) -> None:
        """
        Fait tomber une boule rouge dans la pyramide.
        Elle descend d'une rangée, en restant dans la pyramide si possible.
        Quand elle atteint le bas ou sort, on la désactive.
        """
        # si déjà inactive, on ne fait rien
        if not enemy.active:
            return

        # logique simple : descendre d'une rangée en conservant la même colonne si possible
        new_row = enemy.row + 1
        new_col = enemy.col

        # si la nouvelle position n'est pas valide, on désactive simplement la boule
        if not self._is_valid_position(new_row, new_col):
            enemy.active = False
            return

        enemy.row = new_row
        enemy.col = new_col

        # si on est à la dernière rangée, on désactive la boule au prochain tour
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

    def _update_coily_egg(self, enemy: Enemy, state: GameState):
        """
        Fait descendre l'oeuf dans la pyramide.
        Dans le vrai jeu, il suit un chemin prévisible.
        Ici on le fait descendre en zigzag simple.
        """
        # tant qu'il peut descendre, on alterne bas gauche / bas droite
        if enemy.row < GRID_HEIGHT - 1:
            #toujours descendre en diagonale droite
            enemy.row += 1
            enemy.col = min(enemy.col + 1, enemy.row)
        else:
            #transformation en serpent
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
        
        
        
    def _check_enemy_collision(self, state: GameState) -> bool:
        qr, qc = state.qbert_pos
        for enemy in state.enemies:
            if enemy.active and enemy.row == qr and enemy.col == qc:
                return True
        return False

    def _get_colliding_enemy(self, state: GameState):
        qr, qc = state.qbert_pos
        for enemy in state.enemies:
            if enemy.active and enemy.row == qr and enemy.col == qc:
                return enemy
        return None