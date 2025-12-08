import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from game.environment import QbertEnv, ACTIONS
from game.pygame_view import PygameView
from ai.qlearning_agent import QLearningAgent
from ai.features import extract_state

# Les mêmes events que dans main_humain + 1 en plus pour l'agent
ENEMY_EVENT = pygame.USEREVENT + 1
AGENT_EVENT = pygame.USEREVENT + 2



# ---------------------------
# 1) Entraînement de l'agent
# ---------------------------

N_EPISODES = 10000
MAX_STEPS = 500


def train_agent() -> QLearningAgent:
    env = QbertEnv(level=1)
    agent = QLearningAgent(n_actions=len(ACTIONS))

    for ep in range(1, N_EPISODES + 1):
        state = env.reset()
        s = extract_state(state)

        done = False
        total_r = 0.0
        steps = 0

        while not done and steps < MAX_STEPS:
            action_idx = agent.act(s)
            action_str = ACTIONS[action_idx]

            next_state, reward, done, info = env.step(action_str)
            s2 = extract_state(next_state)

            agent.observe(s, action_idx, reward, s2, done)

            s = s2
            state = next_state
            total_r += reward
            steps += 1

        agent.end_episode(ep)
        print(f"Épisode {ep} | reward={total_r:.1f} | steps={steps}")

    return agent


# ---------------------------
# 2) Démo LIVE avec Pygame
# ---------------------------

def demo_live(agent: QLearningAgent, episodes: int = 5) -> None:
    """
    Affiche Q*bert contrôlé par l'IA dans la fenêtre Pygame,
    avec des déplacements plus lents et plus "humains".
    On réutilise PygameView exactement comme dans main_humain.
    """
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q*bert – Agent IA")
    clock = pygame.time.Clock()

    # Comme dans main_humain : les ennemis bougent toutes les 700 ms
    pygame.time.set_timer(ENEMY_EVENT, 700)
    # Nouveau : l'agent joue une action toutes les 350 ms (à ajuster si tu veux)
    pygame.time.set_timer(AGENT_EVENT, 200)

    env = QbertEnv(level=1)
    state = env.reset()
    view = PygameView(screen)

    running = True
    done = False

    current_episode = 1

    while running and current_episode <= episodes:
        # ---------- GESTION ÉVÈNEMENTS ----------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == ENEMY_EVENT and not done:
                # Mise à jour des ennemis sans bouger Q*bert
                state, reward, done, info = env.step("noop")

            elif event.type == AGENT_EVENT and not done:
                # L'agent choisit une action de manière gloutonne
                features = extract_state(state)
                action_idx = agent.act(features)
                action_str = ACTIONS[action_idx]

                state, reward, done, info = env.step(action_str)

        # Si round terminé ou game over : on passe à l'épisode suivant
        if done:
            current_episode += 1
            if current_episode <= episodes:
                state = env.reset()
                done = False

        # ---------- AFFICHAGE ----------
        view.draw(state)
        clock.tick(FPS)

    pygame.quit()


# ---------------------------
# 3) Point d'entrée
# ---------------------------

def main():
    # 1. Entraînement
    print("Entraînement de l'agent Q-learning...")
    agent = train_agent()

    # 2. On passe en mode "exploitation" : plus d'exploration aléatoire
    agent.epsilon = 0.0

    # 3. Démo live
    print("Démonstration de l'agent en live...")
    demo_live(agent, episodes=5)


if __name__ == "__main__":
    main()
