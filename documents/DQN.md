# DQN (Deep Q-Network) pour Q*bert

Ce document decrit l'implementation du DQN dans ce projet et comment le lancer
en ligne de commande.

## 1) Qu'est-ce que le DQN ici ?

Le DQN approxime la fonction de valeur d'action Q(s, a) avec un reseau de
neurones. Au lieu d'une table Q, on apprend un reseau qui sort une valeur par
action :

Q(s, a) -> valeur pour chaque action a dans {up_left, up_right, down_left, down_right}

On entraine avec experience replay, un reseau cible, et une exploration
epsilon-greedy.

## 2) Representation d'etat utilisee par le DQN

Le DQN utilise un etat enrichi (voir `src/ai/features.py`) :

- Grille complete (28 cubes) normalisee dans [0, 1]
- Position de Q*bert (row, col), normalisee
- Ratio de cubes finalises (progression)
- Flags de mouvements valides (4 actions)
- Niveau, round, vies, freeze timer (normalises)
- Infos ennemis : jusqu'a N ennemis (actif, row, col, type) normalises
- Infos disques : disque gauche et droit (actif, row)

Cela donne plus de contexte que l'etat compact du Q-learning.

## 3) Architecture du reseau (detail)

Dans `src/ai/dqn_agent.py`, le reseau est un MLP simple :

- Entree : vecteur d'etat DQN
- Couche 1 : Linear(state_dim -> 128) + ReLU
- Couche 2 : Linear(128 -> 128) + ReLU
- Sortie : Linear(128 -> 4) (une valeur Q par action)

Les tailles cachees sont configurables (defaut : 128, 128).

### Taille exacte de l'entree

Avec les features actuelles, la taille du vecteur d'entree est :

- Grille (28 cubes)
- Position Q*bert (2)
- Ratio final (1)
- Flags mouvements valides (4)
- Infos globales (niveau, round, vies, freeze) (4)
- Ennemis (max_enemies=6) : 6 * 4 = 24
- Disques (2 disques) : 2 * 3 = 6

Total : 28 + 2 + 1 + 4 + 4 + 24 + 6 = 69

Ce total peut changer si `max_enemies` ou les features evoluent.

## 4) Boucle d'apprentissage (detaillee)

Schema general :

1) Choix d'action (epsilon-greedy)
2) Transition env : (s, a) -> (s', r, done)
3) Stockage dans le replay buffer
4) Update DQN si buffer assez rempli
5) Soft update du reseau cible

Details du calcul :

- Online Q : Q_theta(s, a)
- Target Q : r + gamma * max_a' Q_theta_target(s', a')
- Loss : SmoothL1Loss (Huber)

Note : l'update commence seulement quand le buffer a au moins
`min_buffer_size` transitions.

La loss est une Huber loss entre :

Q(s, a) et r + gamma * max_a' Q_target(s', a')

### Epsilon schedule (depuis le cours)
Epsilon decroit de facon exponentielle avec le nombre global de steps :

eps = eps_min + (1 - eps_min) * exp(-t / eps_decay)

### Reseau cible (soft update)
Les parametres du reseau cible sont mis a jour progressivement :

theta_target = (1 - tau) * theta_target + tau * theta

## 5) Aides a la stabilite

Ajouts dans l'environnement / la boucle :

- Action masking : les mouvements invalides ne sont jamais choisis
- Anti-boucle : penalite si l'agent revisite des positions recentes
- Progress shaping : bonus pour finaliser des cubes et finir un round
- Curriculum : debut sans ennemis, puis activation progressive

Details de shaping (valeurs actuelles) :

- Penalite par pas : -0.1
- Chute / collision mortelle : -250
- Retour immediat sur la case precedente : -3
- Revenir sur une position recente : -2
- Premiere visite d'une position : +1
- Gain cube finalise : +100 par cube
- Fin de round (toutes cases finalisees) : bonus +3000

Ces valeurs sont dans `src/game/environment.py`.

## 6) Hyperparametres importants (valeurs par defaut)

Ces valeurs sont dans `src/ai/dqn_agent.py` :

- lr = 3e-4 (AdamW, amsgrad)
- gamma = 0.99
- batch_size = 128
- buffer_size = 100000
- min_buffer_size = 2000
- hidden_sizes = (128, 128)
- epsilon_min = 0.01
- epsilon_decay = 2500.0 (decroissance exponentielle par step)
- tau = 0.005 (soft update)

## 7) Curriculum d'entrainement

Le curriculum est gere dans `src/main_agent.py` :

- Phase facile : ennemis desactives
- Phase moyenne : ennemis ralentis + spawn reduit
- Phase finale : ennemis normaux

On controle les phases avec :

- `--easy-episodes`
- `--medium-episodes`
- `--medium-enemy-skip`
- `--medium-spawn-mult`

## 8) Action masking

L'action masking evite les actions qui font tomber Q*bert :

- On calcule les actions valides selon la position
- Si toutes les actions valides sont des retours arriere, on les autorise
- Sinon, on bloque l'action de retour immediat

Le code est dans `src/main_agent.py`.

## 9) Fichiers impliques

## 10) Fichiers impliques

- `src/ai/dqn_agent.py` : modele DQN + replay + entrainement
- `src/ai/features.py` : encodage d'etat DQN
- `src/main_agent.py` : CLI train/eval/demo + curriculum
- `src/game/environment.py` : shaping, penalites de boucle, ennemis

## 11) Commandes

### Installer les dependances

```bash
pip install -r requirements.txt
```

### Entrainement DQN (curriculum actif par defaut)

```bash
python src/main_agent.py --agent dqn --episodes 1200
```

Entrainement conseille avec curriculum renforce :

```bash
python src/main_agent.py --agent dqn --episodes 1200 \
  --easy-episodes 400 --medium-episodes 400 \
  --medium-enemy-skip 3 --medium-spawn-mult 0.4
```

### Entrainement avec checkpoints

```bash
python src/main_agent.py --agent dqn --episodes 1200 \
  --checkpoint dqn_qbert.pt --save-every 50
```

### Demo (jouer un agent sauvegarde)

```bash
python src/main_agent.py --agent dqn --mode demo --load dqn_qbert.pt
```

### Evaluation (moyenne sur quelques episodes)

```bash
python src/main_agent.py --agent dqn --mode eval --load dqn_qbert.pt \
  --eval-episodes 5
```

### Desactiver le curriculum (jeu complet direct)

```bash
python src/main_agent.py --agent dqn --curriculum off
```

### Forcer chaque episode a redemarrer au round 1

```bash
python src/main_agent.py --agent dqn --fixed-round on
```

## 12) Notes

- Si le vecteur d'etat change (features modifiees), les anciens checkpoints
  peuvent devenir incompatibles. Re-entrainer depuis zero.
- Utiliser `--agent qlearning` pour le baseline tabulaire.
- Si l'entrainement est instable, augmenter `--episodes` ou ralentir le curriculum.
