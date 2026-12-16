# Start Trek — Lunar Lander

Un module lunaire apprend à se poser tout seul dans `LunarLander-v3` (Gymnasium + Box2D). Deux agents d'apprentissage par renforcement sont entraînés, évalués et comparés : DQN et PPO.

L'environnement est considéré comme résolu avec un score moyen ≥ 200 sur 100 épisodes, sans exploration.

## Contenu du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `dqn.ipynb` | Agent DQN : boucle d'apprentissage, replay buffer, epsilon-greedy, réseau cible, courbes, évaluation, seeds, expérience |
| `ppo.ipynb` | Agent PPO : actor/critic, rollout storage, GAE, perte à trois termes, courbes, évaluation, seeds, expérience, comparaison avec le DQN |
| `model.py` | Recharge un modèle sauvegardé et le fait jouer dans une fenêtre, sans exploration |
| `models/` | Modèles sauvegardés : `dqn_best.pt` et `ppo_best.pt` (les meilleurs), plus un fichier par seed |
| `figures/` | Courbes utilisées dans les notebooks |
| `requirements.txt` | Bibliothèques nécessaires |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer un modèle : `model.py`

```
$ python model.py -h
USAGE
    python model.py ALGO MODEL [EPISODES]

DESCRIPTION
    ALGO        algorithm of the saved model: dqn or ppo
    MODEL       path to the saved model file
    EPISODES    number of episodes to run (default: 1)
```

Exemples :

```bash
python model.py dqn models/dqn_best.pt
python model.py ppo models/ppo_best.pt 5
```

Ce que fait le script :

- Il vérifie les arguments, puis charge le fichier `.pt` et reconstruit le réseau avec les mêmes couches que dans le notebook (DQN : ReLU ; PPO : Tanh). Pour le PPO, seul l'actor sert à jouer.
- Une fenêtre s'ouvre et l'agent joue sans exploration : il choisit toujours l'action qu'il juge la meilleure (DQN : plus grande valeur Q ; PPO : plus grand score de l'actor).
- Il affiche le score de chaque épisode, puis la moyenne s'il y en a plusieurs :

```
$ python model.py dqn models/dqn_best.pt 3
Episode 1/3: score = 290.2
Episode 2/3: score = 150.0
Episode 3/3: score = 283.2
Mean score over 3 episodes: 241.2
```

Les épisodes utilisent des seeds fixes : deux lancements donnent les mêmes scores.

En cas d'erreur (mauvais argument, fichier absent ou illisible, modèle qui ne correspond pas à l'algorithme, bibliothèque manquante…), le message est écrit sur la sortie d'erreur et le programme quitte avec le code 84 (0 sinon).

Sur une machine sans écran, `STARTTREK_HEADLESS=1 python model.py ppo models/ppo_best.pt 3` joue sans ouvrir de fenêtre. Cette option n'est pas demandée par le sujet : par défaut, la fenêtre s'ouvre.

## Réentraîner les agents

Ouvrir `dqn.ipynb` ou `ppo.ipynb` avec JupyterLab (`jupyter lab`) et exécuter les cellules dans l'ordre. Les seeds et tous les hyperparamètres sont écrits dans le dictionnaire `CONFIG` de chaque notebook, ce qui rend les entraînements reproductibles. Les notebooks créent les dossiers `models/` et `figures/`.

Le DQN prend environ 3 à 7 minutes par seed, le PPO environ 6 minutes par seed (sur une machine à 16 cœurs). Attention : relancer un notebook écrase les modèles et les figures existants.

## Résultats

Évaluation sur 100 épisodes, sans exploration (agent aléatoire : −192.0).

| Agent | Seed | Score moyen | Écart-type |
|---|---|---|---|
| DQN | 0 | 234.9 | 42.1 |
| DQN | 1 | 240.7 | 48.8 |
| DQN | 2 | 249.9 | 49.2 |
| PPO | 0 | 229.4 | 23.2 |
| PPO | 1 | 177.6 | 86.5 |
| PPO | 2 | 238.2 | 22.8 |

- **DQN** : résout l'environnement avec ses 3 seeds (moyenne 241.8, écart de 6 points entre seeds). La moyenne mobile dépasse 200 après 256 000 à 284 000 pas selon la seed.
- **PPO** : résout l'environnement avec 2 seeds sur 3 (moyenne 215.1). La seed 1 reste sous 200, et aucune des variantes testées ne la corrige. Il a besoin de 520 000 à 890 000 pas, mais ses épisodes sont plus réguliers quand il réussit (écart-type d'environ 23 contre 47 pour le DQN).
- Les deux modèles `*_best.pt` correspondent à la seed 2 de chaque algorithme.

L'analyse complète (courbes, causes de fin d'épisode, expériences sur les hyperparamètres, comparaison DQN / PPO, échecs et pistes écartées) est dans les notebooks.

## Choix principaux

| | DQN | PPO |
|---|---|---|
| Réseau | MLP 8 → 128 → 128 → 4 (ReLU) | actor et critic séparés, MLP 8 → 64 → 64 (Tanh) |
| Mémoire | replay buffer de 100 000 expériences | rollout de 16 × 1024 expériences, jeté après chaque mise à jour |
| Exploration | epsilon-greedy, ε de 1.0 à 0.01 (−0.5 % par épisode) | politique stochastique + bonus d'entropie |
| Stabilité | réseau cible (mise à jour douce, τ = 1e-3) | clipping du ratio à [0.8, 1.2], avantages GAE |
| Budget | 1500 épisodes maximum, arrêt anticipé | 1 000 000 de pas, 16 environnements en parallèle |

`terminated` (le module s'est écrasé ou posé) et `truncated` (limite de 1000 pas) ne sont pas la même chose : après un `truncated`, l'épisode aurait pu continuer. Les deux agents en tiennent compte :

- **DQN** : le `done` stocké vaut `terminated` seulement, donc la valeur du futur reste dans la cible après un `truncated`.
- **PPO** : les deux informations sont stockées séparément. Après un `truncated`, la valeur V du vrai dernier état est utilisée ; après un `terminated`, il n'y a plus de futur.

## Format des modèles sauvegardés

Chaque fichier `.pt` est un dictionnaire enregistré avec `torch.save` : `algo` (`"dqn"` ou `"ppo"`), `state_dict` (poids), `state_dim`, `n_actions` et `hidden` (tailles des couches cachées). `model.py` s'en sert pour reconstruire le bon réseau avant de charger les poids.
