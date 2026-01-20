# DQN (Deep Q-Network) pour Q*bert

Ce document décrit l’implémentation du DQN dans ce projet et comment l’entraîner en ligne de commande via `src/main_agent.py`.

Les ajouts principaux (vs DQN “vanilla”) :
- État 2D (7×7) + frame stacking (features, pas de pixels)
- Dueling DQN (streams Value / Advantage)
- Double DQN + masque d’actions valides (aussi utilisé dans la cible TD)
- Prioritized Experience Replay (PER)
- Reward scaling + clipping optionnel
- Data augmentation par symétrie horizontale (mirroring)
- Soft update du réseau cible (τ) + gradient clipping
- Curriculum (ennemis) + arrêt optionnel en cas de stagnation

## 1) Qu’est-ce que le DQN ici ?

Le DQN approxime la fonction de valeur d’action `Q(s, a)` avec un réseau de neurones.
Le réseau retourne une valeur par action (4 actions) :

`{up_left, up_right, down_left, down_right}`

L’entraînement est off-policy avec experience replay, réseau cible et exploration epsilon-greedy.

## 2) Représentation d’état (Feature Engineering)

L’état DQN n’est pas une image : c’est une grille 2D 7×7 encodée en canaux binaires (one-hot “par type d’objet”).
Les cases hors pyramide sont marquées explicitement.

### Canaux par frame (7 canaux)

Définition (voir `src/ai/features.py`, `FeatureExtractor._build_dqn_frame`) :

0. Hors pyramide (cellules invalides)
1. Cube non visité (`CUBE_STATE_START`)
2. Cube visité (≠ `CUBE_STATE_START`, donc `INTERMEDIATE` ou `FINAL`)
3. Q*bert (position actuelle)
4. Ennemis mortels (actuellement : `coily_snake`, `ugg`, `wrong_way`)
5. Disques actifs (positions utilisables)
6. Cibles bonus (actuellement : `green_ball`, `slick`, `sam`)

### Frame stacking

- On empile les `stack_size` dernières frames (par défaut `stack_size = 4`).
- La concaténation se fait sur l’axe des canaux.
- Forme finale : `(28, 7, 7)` = `4 × 7` canaux.
- Le stack est réinitialisé en début d’épisode (`FeatureExtractor.reset()` appelé après `env.reset()`).

### Data augmentation (mirroring)

Dans `src/ai/dqn_agent.py`, chaque transition est dupliquée par symétrie horizontale :

- `state` et `next_state` sont “miroirés” via `flip_state_horizontal(...)`
- l’action est transformée : `up_left ↔ up_right`, `down_left ↔ down_right`
- le masque d’actions valides est miroiré aussi

Cela augmente la diversité du replay buffer en exploitant la symétrie gauche/droite de la pyramide.

### Limites actuelles (important)

Cette représentation est volontairement compacte :
- elle ne distingue pas `INTERMEDIATE` vs `FINAL` (seulement “START vs non-START”),
- elle regroupe certains ennemis (et n’encode pas tous les types individuellement).

Si vous entraînez sur des niveaux > 1, ces choix peuvent limiter les performances.

## 3) Architecture du réseau (Dueling DQN)

Le réseau (`src/ai/dqn_agent.py`, classe `QNetwork`) est un Dueling DQN avec une base convolutionnelle quand l’entrée est de forme `(C, H, W)` :

1) Base Conv:
- `Conv2d(in_channels, 32, kernel=3, padding=1)` + ReLU
- `Conv2d(32, 64, kernel=3, padding=1)` + ReLU
- Flatten

2) Tronc MLP (shared):
- MLP défini par `hidden_sizes` (fourni par la CLI)

3) Têtes dueling :
- Value stream : `Linear -> ReLU -> Linear -> 1`
- Advantage stream : `Linear -> ReLU -> Linear -> n_actions`

Recombinaison :

`Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))`

Note : si l’entrée est un vecteur 1D, le réseau bascule automatiquement en MLP pur.

## 4) Boucle d’apprentissage (détaillée)

Schéma général (dans `src/main_agent.py`) :
1) Choix d’action (epsilon-greedy, avec masque d’actions valides)
2) Transition environnement : `(s, a) -> (s', r, done)`
3) Stockage dans le replay buffer (PER activé par défaut)
4) Une étape d’optimisation après `min_buffer_size`
5) Soft update du réseau cible toutes les `target_update_every` updates

### Cible TD (Double DQN + action masking)

- Online Q : `Qθ(s, a)`
- Double DQN : `r + γ * Qθ_target(s', argmax_a' Qθ(s', a'))`
- Masque : les actions invalides dans `s'` sont forcées à une très grande valeur négative avant `argmax`/`gather`.

### Loss et optimisation

- Loss : `SmoothL1Loss` (Huber)
- Optimiseur : `AdamW(amsgrad=True)`
- Gradient clipping : `clip_grad_norm_` (configuré dans `DQNAgent`)
- PER : la loss est pondérée par les poids d’importance, et les priorités sont mises à jour via `|TD error|`

### Reward scaling + clipping (pré-traitement côté agent)

Dans `src/ai/dqn_agent.py`, le reward brut de l’environnement est transformé en :

- `r' = r / reward_scale` (par défaut `reward_scale = 100.0`)
- si `reward_clip` est défini : `r' = clip(r', -reward_clip, +reward_clip)`

Ces paramètres sont exposés en CLI : `--reward-scale` et `--reward-clip`.

### Récompenses (environnement)

Les rewards viennent de `src/game/environment.py` (valeurs indicatives) :

- Coût par step : pénalité systématique (≈ `-1` à `-2` selon le cas)
- Chute / collision mortelle (`coily_snake`, `red_ball`, `ugg`, `wrong_way`) : `-300` (et `-500` si game over)
- Coloration des cubes (niveau 1) : +`80` quand un cube devient `FINAL` (+ bonus “progression” supplémentaire)
- Bonus coins critiques (bas gauche / bas droite) : +`200` (une fois chacun)
- Fin de round (tous les cubes `FINAL`) : +`10000`
- Disque : +`200` (ou +`3000` si Coily est “piégé” près du disque)
- Boule verte : +`100` + gel temporaire des ennemis
- Slick/Sam : +`300`
- Shaping : bonus/malus sur distance à un cube non-final, distance aux ennemis, anti-boucle (retours arrière, répétitions)

## 5) Aides à la stabilité

- Double DQN (cible plus stable)
- Dueling DQN (meilleure séparation valeur/avantage)
- Reward scaling / clipping optionnel
- PER (sur-échantillonne les transitions à gros TD error)
- Soft target update (τ)
- Gradient clipping
- Action masking (évite les actions invalides, y compris dans la cible TD)
- “No progress” optionnel (coupe un épisode qui stagne)

## 6) Hyperparamètres importants (valeurs par défaut)

### Valeurs par défaut via la CLI (`src/main_agent.py`)

En lançant `python src/main_agent.py --agent dqn` :

- `--lr` : `3e-4`
- `--epsilon-start` : `1.0` (ou `0.5` si `--load` est utilisé)
- `--epsilon-min` : `0.05`
- `--epsilon-decay` : `2500`
- `--batch-size` : `128`
- `--buffer-size` : `100000`
- `--min-buffer-size` : `2000`
- `--target-update-every` : `1`
- `--hidden-sizes` : `128,128`
- `--reward-scale` : `100.0`
- `--reward-clip` : `None`
- `--device` : auto (`mps` si dispo, sinon `cuda`, sinon `cpu`)

### Paramètres non exposés en CLI (dans `src/ai/dqn_agent.py`)

- `gamma = 0.99`
- `tau = 0.005`
- `gradient_clip_norm = 5.0`
- `use_per = True`, `per_alpha = 0.6`, `per_beta_start = 0.4`, `per_beta_frames = 100000`
- `mirror_prob = 1.0` (augmentation miroir activée systématiquement)

## 7) Curriculum d’entraînement

Le curriculum est géré dans `src/main_agent.py` (`_apply_curriculum`) et est activé par défaut pour le DQN.

- Phase facile : ennemis non mis à jour (`auto_update_enemies=False`) + pas de spawns aléatoires (`enemy_spawn_multiplier=0.0`)
- Phase moyenne : ennemis ralentis (`enemy_update_skip`) + spawns réduits (`enemy_spawn_multiplier`)
- Phase finale : ennemis “normaux” (`enemy_update_skip=2`, spawn `=1.0`)

Contrôles :
- `--curriculum on|off`
- `--easy-episodes`
- `--medium-episodes`
- `--medium-enemy-skip`
- `--medium-spawn-mult`

Option utile : `--fixed-round on|off` (activé par défaut pour le DQN) pour réinitialiser complètement l’environnement à chaque épisode.

## 8) Action masking

L’action masking évite les actions qui font tomber Q*bert :

- les sauts hors pyramide sont interdits, sauf si un disque actif est disponible sur le bord correspondant,
- on évite (si possible) le retour immédiat à la position précédente,
- si le retour arrière est la seule option, il redevient autorisé.

Implémentation : `src/main_agent.py` (`_valid_action_indices` / `_valid_action_mask`).
Le masque est utilisé :
- au choix d’action (`agent.act(..., valid_actions=...)`),
- dans le calcul de la cible (masquage des actions invalides dans `s'`).

## 9) Fichiers impliqués

- `src/ai/dqn_agent.py` : DQN, dueling, Double DQN, PER, reward scaling/clipping, mirroring
- `src/ai/features.py` : état 2D (7 canaux) + frame stacking + mirroring
- `src/main_agent.py` : CLI train/eval/demo + curriculum + action masking
- `src/game/environment.py` : environnement, rewards/shaping, ennemis, disques

## 10) Commandes

### Installer les dépendances

```bash
pip install -r requirements.txt
```

### Entraînement DQN (sans ouvrir la fenêtre Pygame)

```bash
python src/main_agent.py --agent dqn --mode train --episodes 3000 --max-steps 800 \
  --lr 1e-4 --epsilon-decay 60000 --epsilon-min 0.1 \
  --batch-size 256 --buffer-size 300000 --min-buffer-size 10000 \
  --target-update-every 4 --hidden-sizes 256,256,128 \
  --reward-scale 100 --reward-clip 1 \
  --curriculum on --fixed-round on \
  --easy-episodes 500 --medium-episodes 1500 \
  --medium-enemy-skip 2 --medium-spawn-mult 0.1 \
  --device mps \
  --no-progress-steps 200 --no-progress-penalty 100 \
  --checkpoint checkpoints/dqn_reward.pt --save-every 200 \
  --best-checkpoint checkpoints/dqn_reward.best.pt
```

### Évaluation (moyenne sur quelques épisodes, mode greedy)

```bash
python src/main_agent.py --agent dqn --mode eval --load checkpoints/dqn_reward.best.pt \
  --eval-episodes 20 --max-steps 800
```

### Démo (jouer un agent sauvegardé)

```bash
python src/main_agent.py --agent dqn --mode demo --load checkpoints/dqn_speedrun.pt.best
```

La démo lance une partie “classique” (progression automatique round → niveau, 3 vies) et s’arrête sur `GAME OVER` (Entrée pour relancer).

## 11) Notes

- Un checkpoint DQN dépend de la forme de l’état (`state_shape`). Avec la config actuelle : `(28, 7, 7)` (4 frames × 7 canaux). Changer `stack_size` ou les canaux rend les anciens checkpoints incompatibles.
- Si l’entraînement est instable : augmenter `--min-buffer-size`, réduire l’agressivité du curriculum (plus d’épisodes “easy/medium”, `--medium-spawn-mult` plus bas), ajuster `--reward-scale/--reward-clip`, ou augmenter le nombre d’épisodes.
