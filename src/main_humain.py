import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from game.environment import QbertEnv, ACTIONS
from game.pygame_view import PygameView

ENEMY_EVENT = pygame.USEREVENT + 1


def action_from_key(key: int) -> str | None:
    """
    Traduit une touche du clavier en action Q*bert.
    Z/E/S/D = diagonales.
    """
    if key == pygame.K_z:
        return "up_left"
    if key == pygame.K_e:
        return "up_right"
    if key == pygame.K_s:
        return "down_left"
    if key == pygame.K_d:
        return "down_right"
    return None


def main() -> None:
    pygame.init()

    # Timer pour mettre à jour les ennemis à intervalles réguliers (en ms)
    pygame.time.set_timer(ENEMY_EVENT, 700)

    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q*bert – prototype Level 1")
    clock = pygame.time.Clock()

    env = QbertEnv(level=1)
    env.auto_update_enemies = False
    state = env.reset()
    view = PygameView(screen)

    running = True
    done = False  # round ou partie terminée

    while running:
        # ----- GESTION DES ÉVÉNEMENTS -----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == ENEMY_EVENT and not done:
                # Mise à jour des ennemis (Q*bert ne bouge pas)
                state, reward, done, info = env.step("noop")

            elif event.type == pygame.KEYDOWN:
                # Quitter
                if event.key == pygame.K_q:
                    running = False

                # Entrée = relancer une partie/round quand terminé
                elif event.key == pygame.K_RETURN and (state.round_complete or state.game_over):
                    state = env.reset()
                    done = False

                # Déplacements joueur
                else:
                    action = action_from_key(event.key)
                    if action in ACTIONS and not done:
                        # Un déplacement de Q*bert = un step logique complet
                        state, reward, done, info = env.step(action)

        # ----- AFFICHAGE -----
        view.draw(state)
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
