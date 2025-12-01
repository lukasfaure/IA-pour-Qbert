# src/main_human.py
import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from game.environment import QbertEnv, ACTIONS
from game.pygame_view import PygameView

def action_from_key(key):
    # mapping clavier -> actions Q*bert
    if key == pygame.K_z:
        return "up_left"
    if key == pygame.K_e:
        return "up_right"
    if key == pygame.K_s:
        return "down_left"
    if key == pygame.K_d:
        return "down_right"
    return None

def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q*bert – prototype Level 1")
    clock = pygame.time.Clock()

    env = QbertEnv(level=1)
    state = env.reset()

    view = PygameView(screen)

    running = True
    done = False

    while running:
        action = None
        # gestion événements
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_RETURN and (getattr(state, "round_complete", False) or getattr(state, "game_over", False)):
                    # Reset du round ou de la partie
                    state = env.reset()
                    done = False
                else:
                    a = action_from_key(event.key)
                    if a in ACTIONS and not done:
                        action = a

        if not done and action is not None:
            state, reward, done, info = env.step(action)
            # pour debug :
            # print(f"Action={action}, reward={reward}, done={done}")

        view.draw(state)
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()