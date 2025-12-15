import argparse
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


def train_agent(
    episodes: int = N_EPISODES,
    max_steps: int = MAX_STEPS,
    checkpoint: str | None = None,
    save_every: int = 100,
    load_path: str | None = None,
) -> QLearningAgent:
    """
    Entraîne un agent Q-learning. Options : charger un checkpoint, sauvegarder périodiquement.

    Retourne l'agent entraîné.
    """
    env = QbertEnv(level=1)

    if load_path:
        print(f"Chargement du checkpoint depuis {load_path}...")
        agent = QLearningAgent.load(load_path)
    else:
        agent = QLearningAgent(n_actions=len(ACTIONS))

    for ep in range(1, episodes + 1):
        state = env.reset()
        s = extract_state(state)

        done = False
        total_r = 0.0
        steps = 0

        while not done and steps < max_steps:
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
        print(f"Épisode {ep} | reward={total_r:.1f} | steps={steps} | epsilon={agent.epsilon:.4f}")

        # Sauvegarde périodique
        if checkpoint and save_every > 0 and ep % save_every == 0:
            try:
                agent.save(checkpoint)
                print(f"Checkpoint sauvegardé: {checkpoint} (épisode {ep})")
            except Exception as e:
                print(f"Erreur lors de la sauvegarde du checkpoint : {e}")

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


def evaluate_agent(agent: QLearningAgent, episodes: int = 5, max_steps: int = MAX_STEPS) -> float:
    """Évalue l'agent en jouant quelques épisodes et retourne la récompense moyenne."""
    env = QbertEnv(level=1)
    total_rewards = 0.0

    # Évaluation en mode greedy
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        ep_r = 0.0

        while not done and steps < max_steps:
            s = extract_state(state)
            action_idx = agent.act(s)
            action_str = ACTIONS[action_idx]
            state, reward, done, info = env.step(action_str)
            ep_r += reward
            steps += 1

        total_rewards += ep_r

    agent.epsilon = old_epsilon
    avg = total_rewards / episodes
    print(f"Évaluation : récompense moyenne sur {episodes} épisodes = {avg:.2f}")
    return avg


# ---------------------------
# 3) Point d'entrée
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "demo", "train-demo", "eval"], default="train-demo")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin pour sauvegarder le checkpoint (pickle)")
    parser.add_argument("--load", type=str, default=None, help="Chemin vers un checkpoint préexistant à charger")
    parser.add_argument("--save-every", type=int, default=50, help="Sauvegarde checkpoint toutes les N épisodes (0 = jamais)")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Nombre d'épisodes pour l'évaluation")

    args = parser.parse_args()

    agent = None

    if args.mode in ("train", "train-demo"):
        print("Entraînement de l'agent Q-learning...")
        agent = train_agent(
            episodes=args.episodes,
            max_steps=args.max_steps,
            checkpoint=args.checkpoint,
            save_every=args.save_every,
            load_path=args.load,
        )

        # Optionnel : sauvegarde finale
        if args.checkpoint:
            try:
                agent.save(args.checkpoint)
                print(f"Checkpoint final sauvegardé: {args.checkpoint}")
            except Exception as e:
                print(f"Erreur lors de la sauvegarde finale : {e}")

    elif args.mode == "demo":
        if args.load is None:
            raise SystemExit("Pour la démo, fournissez --load path_vers_checkpoint")
        print(f"Chargement de l'agent depuis {args.load} pour la démo...")
        agent = QLearningAgent.load(args.load)

    elif args.mode == "eval":
        if args.load is None:
            raise SystemExit("Pour l'évaluation, fournissez --load path_vers_checkpoint")
        print(f"Chargement de l'agent depuis {args.load} pour l'évaluation...")
        agent = QLearningAgent.load(args.load)

    # Si on a un agent chargé/entraîné : exploitation / démo / éval
    if agent is None:
        raise SystemExit("Aucun agent disponible. Choisissez --mode train/train-demo/demo/eval et/ou fournissez --load.")

    # Mode évaluation simple
    if args.mode == "eval":
        evaluate_agent(agent, episodes=args.eval_episodes, max_steps=args.max_steps)
        return

    # Réduction de l'exploration pour démonstration
    agent.epsilon = 0.0

    if args.mode == "train-demo":
        print("Évaluation rapide après entraînement...")
        evaluate_agent(agent, episodes=3, max_steps=args.max_steps)

    # Démo live
    print("Démonstration de l'agent en live...")
    demo_live(agent, episodes=5)


if __name__ == "__main__":
    main()
