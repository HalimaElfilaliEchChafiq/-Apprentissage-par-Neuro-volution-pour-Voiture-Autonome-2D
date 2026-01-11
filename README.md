# Apprentissage par Neuroévolution pour Voiture Autonome 2D

**Résumé** : Ce projet implémente un système d'apprentissage par renforcement basé sur la neuroévolution (EANNs) pour contrôler une voiture autonome en 2D. L'agent apprend à naviguer sur des pistes procédurales de complexité variable en utilisant un algorithme génétique (GA) avec sélection par tournoi, crossover uniforme et mutation gaussienne. Le système compare trois types d'agents (random, heuristique, neuroévolution) et offre des outils complets de visualisation et d'analyse.

---

## 1. Introduction

### 1.1 Contexte du Reinforcement Learning

L'apprentissage par renforcement (RL) vise à entraîner un agent à maximiser une récompense cumulative par interaction avec un environnement. Dans le cadre de la conduite autonome 2D, l'agent doit apprendre à naviguer sans collision en atteignant des checkpoints séquentiels sur une piste fermée.

### 1.2 Neuroévolution vs. Méthodes à Gradient

Les approches classiques de RL moderne (DQN, PPO, SAC) reposent sur la descente de gradient et nécessitent généralement un échantillonnage intensif et une stabilisation numérique complexe. La **neuroévolution** (Evolutionary Algorithms for Neural Networks, EANNs) offre une alternative en optimisant directement les poids du réseau via des algorithmes génétiques. Cette approche présente plusieurs avantages pour notre contexte :

- **Absence de backpropagation** : pas besoin de calculer les gradients, ce qui simplifie l'implémentation et évite les problèmes de stabilité numérique.
- **Exploration parallèle** : évaluation simultanée de multiples solutions candidates (population), favorisant la diversité.
- **Robustesse aux récompenses bruitées** : les GA fonctionnent avec des fitness moyennées sur plusieurs épisodes.
- **Adaptabilité aux actions discrètes** : le mapping direct logits → argmax évite les complications liées aux distributions de probabilité.

Dans ce projet, nous utilisons un algorithme génétique standard avec élitisme, sélection par tournoi, crossover uniforme et mutation gaussienne pour optimiser un perceptron multicouche (MLP) produisant des logits pour 4 actions discrètes.

---

## 2. Formulation du Problème (MDP)

### 2.1 État (_State_)

L'état de l'agent est un vecteur de dimension fixe composé de :

1. **Capteurs raycast** (5 par défaut) : distances normalisées dans les directions angulaires relatives à la voiture `[-60°, -30°, 0°, 30°, 60°]`. Chaque lecture est normalisée telle que :
   - `1.0` = aucune détection (portée maximale)
   - `0.0` = contact immédiat (mur ou obstacle)

2. **Vitesse normalisée** : composantes `vx` et `vy` normalisées par `MAX_SPEED` (définie dans `settings.py`).

3. **Angle normalisé** : orientation de la voiture normalisée par `π`, produisant une valeur dans `[-1, 1]`.

**Dimension totale** : `STATE_DIM = SENSOR_COUNT + 3` (par défaut : `5 + 3 = 8`).

### 2.2 Actions

L'espace d'actions est **discret** avec 4 choix :

| Action Index | Nom            | Conversion (steer, throttle) | Comportement                     |
|--------------|----------------|------------------------------|----------------------------------|
| 0            | `NO_OP`        | `(0.0, 0.0)`                 | Aucune action, friction appliquée|
| 1            | `ACCELERATE`   | `(0.0, 1.0)`                 | Accélération en ligne droite     |
| 2            | `TURN_LEFT`    | `(-1.0, 0.5)`                | Virage à gauche + accélération modérée |
| 3            | `TURN_RIGHT`   | `(1.0, 0.5)`                 | Virage à droite + accélération modérée |

Le réseau de neurones produit des **logits** (scores non normalisés) pour chaque action, et l'action choisie est celle avec le score maximal (`argmax`).

### 2.3 Récompense

La fonction de récompense est composée de plusieurs termes pour façonner le comportement souhaité :

- **Survival reward** : `+0.05` par frame de survie (encourage la longévité).
- **Checkpoint reward** : `+100.0` lors du passage d'un checkpoint (encourage la progression structurée).
- **Distance progress reward** : `+delta_distance × 0.1` (encourage le déplacement avant, mesure par `car.total_distance`).
- **Collision penalty** : `-50.0` lors d'une collision avec un mur ou obstacle.
- **Stuck penalty** : `-20.0` si la voiture reste immobile (vitesse < 0.1) pendant plus de 200 frames.
- **Bonus directionnel (optionnel)** : récompense supplémentaire proportionnelle au cosinus de l'angle entre la direction de la voiture et le checkpoint suivant (`+dot × 0.2`).

Ces valeurs sont configurables via `settings.py`.

### 2.4 Conditions de Terminaison

Un épisode se termine lorsque l'une des conditions suivantes est remplie :

1. **Collision** : détection d'intersection avec les murs (segments) ou obstacles (rectangles).
2. **Timeout** : dépassement du nombre maximal de frames (`MAX_TIME_STEPS = 1500`).
3. **Stuck** : voiture immobile pendant `STUCK_FRAMES_LIMIT = 200` frames consécutives.
4. **Succès** : passage de tous les checkpoints de la piste.

---

## 3. Pistes Procédurales

Le système génère trois types de pistes paramétriques via `build_track(track_id)` :

### 3.1 Easy (Ovale)

- **Géométrie** : ovale lisse obtenu par interpolation circulaire (superellipse).
- **Largeur corridor** : 150 pixels (très large).
- **Obstacles** : aucun.
- **Checkpoints** : 8 répartis uniformément.
- **Difficulté** : faible courbure, idéal pour tests initiaux et convergence rapide.

### 3.2 Medium (Slalom)

- **Géométrie** : trajectoire sinusoïdale avec 6 ondulations horizontales.
- **Largeur corridor** : 100 pixels (modérée).
- **Obstacles** : 3 rectangles placés aléatoirement le long de la piste.
- **Checkpoints** : 12.
- **Difficulté** : nécessite des virages coordonnés et évitement d'obstacles.

### 3.3 Hard (Circuit complexe)

- **Géométrie** : parcours avec waypoints multiples créant des virages serrés et chicanes.
- **Largeur corridor** : 80 pixels (étroit).
- **Obstacles** : 5 rectangles.
- **Checkpoints** : 16.
- **Difficulté** : courbure élevée, espaces restreints, coordination précise requise.

Chaque piste est définie par des segments de murs (`walls`), des obstacles rectangulaires (`obstacles`), des checkpoints circulaires, un point de spawn et un objectif final (`goal`).

---

## 4. Agents

### 4.1 Random Baseline

Agent sélectionnant une action aléatoire parmi `{0, 1, 2, 3}` à chaque pas de temps. Sert de **baseline inférieur** pour valider que l'environnement permet l'apprentissage et que les métriques de performance sont significatives.

### 4.2 Heuristic Baseline

Agent utilisant une règle simple basée sur les lectures des capteurs :

```python
if capteur_centre < 0.3:
    action = TURN_LEFT si capteur_gauche > capteur_droit sinon TURN_RIGHT
elif capteur_gauche < 0.4:
    action = TURN_RIGHT
elif capteur_droit < 0.4:
    action = TURN_LEFT
else:
    action = ACCELERATE
```

Cette heuristique réactive évite les collisions frontales en tournant vers le côté le plus dégagé. Elle fournit une **baseline intermédiaire** sans apprentissage, permettant d'évaluer l'intérêt de l'optimisation neuroévolutive.

### 4.3 Neuroévolution (EANN)

L'agent neuroévolutif repose sur un perceptron multicouche (MLP) optimisé par algorithme génétique.

#### Architecture du Réseau

- **Entrée** : vecteur d'état de dimension `STATE_DIM` (défaut : 8).
- **Couches cachées** : tailles configurables via `NN_HIDDEN_SIZES` (défaut : `[16, 12]`).
- **Activation** : `tanh` par défaut (configurable : `relu`, `sigmoid`).
- **Sortie** : `NN_OUTPUT_DIM = 4` logits (pas de softmax, argmax direct).

**Total paramètres** : environ `(8×16 + 16) + (16×12 + 12) + (12×4 + 4) = 128 + 204 + 52 = 384` poids et biais.

#### Algorithme Génétique (GA)

Le GA optimise les paramètres du réseau (vecteur θ de dimension 384) selon le processus suivant :

1. **Initialisation** : population de `POPULATION_SIZE = 50` individus, poids ~ N(0, 0.5).
2. **Évaluation** : chaque individu exécute `EPISODES_PER_GENOME = 3` épisodes, fitness = récompense cumulative moyenne.
3. **Sélection** : 
   - **Élitisme** : préservation des `ELITE_COUNT = 2` meilleurs individus.
   - **Tournoi** : sélection de parents par tournoi de taille `TOURNAMENT_K = 5`.
4. **Crossover uniforme** : avec probabilité `CROSSOVER_RATE = 0.7`, création d'un enfant par mélange gène par gène (masque binaire aléatoire).
5. **Mutation gaussienne** : avec probabilité `MUTATION_RATE = 0.15` par gène, ajout de bruit ~ N(0, `MUTATION_STRENGTH = 0.3`).
6. **Remplacement** : génération de `POPULATION_SIZE` nouveaux individus (élites + offspring).

Ce cycle se répète pour `GENERATIONS = 150` itérations.

---

## 5. Protocole Expérimental

### 5.1 Reproductibilité

- **Seed global** : `GLOBAL_SEED = 42` pour NumPy et random.
- **Seeds multiples** : possibilité d'exécuter des runs avec `SEEDS = [42, 123, 456]` pour analyse statistique.
- **Déterminisme** : génération de pistes, initialisation de population et exécution des épisodes sont reproductibles.

### 5.2 Métriques Enregistrées

Pour chaque génération, les métriques suivantes sont enregistrées dans `logs/train_{track}.csv` :

- `generation` : numéro de génération.
- `best` : meilleure fitness de la génération.
- `mean` : fitness moyenne de la population.
- `std` : écart-type des fitness.
- `success_rate` : proportion d'individus ayant complété tous les checkpoints.
- `avg_distance` : distance moyenne parcourue par la population.

### 5.3 Études d'Ablation Proposées

Le fichier `settings.py` contient des configurations pour plusieurs ablations :

#### A) Sensibilité au taux de mutation

**Variable** : `MUTATION_RATE`  
**Valeurs testées** : `[0.05, 0.15, 0.30, 0.50]`  
**Intérêt** : évaluer l'équilibre exploration/exploitation. Un taux faible peut converger prématurément, un taux élevé introduit trop de bruit.

#### B) Impact du nombre de capteurs

**Variable** : `SENSOR_COUNT` et `SENSOR_ANGLES_DEG`  
**Configurations testées** :
- 3 capteurs : `[-45°, 0°, 45°]`
- 5 capteurs : `[-60°, -30°, 0°, 30°, 60°]` (défaut)
- 7 capteurs : `[-90°, -60°, -30°, 0°, 30°, 60°, 90°]`
- 9 capteurs : `[-90°, -67°, -45°, -22°, 0°, 22°, 45°, 67°, 90°]`

**Intérêt** : déterminer le compromis entre richesse d'information et complexité de l'espace d'état. Plus de capteurs augmentent la dimension d'entrée et le nombre de paramètres.

#### C) Architecture des couches cachées

**Variable** : `NN_HIDDEN_SIZES`  
**Configurations testées** :
- `[8]` (réseau peu profond)
- `[16, 12]` (défaut)
- `[32, 24, 16]` (réseau plus profond)

**Intérêt** : évaluer la capacité de représentation vs. complexité d'optimisation. Des réseaux plus grands peuvent capturer des comportements plus subtils mais nécessitent plus de générations pour converger.

---

## 6. Reproduction des Expériences

### 6.1 Installation

```bash
# Cloner le dépôt (ou extraire l'archive)
cd Car_2D_Course

# Installer les dépendances
pip install numpy pygame matplotlib

# Vérifier la structure du projet
# Car_2D_Course/
#   ├── main.py
#   ├── settings.py
#   ├── README.md
#   ├── simulation/
#   │   ├── car.py
#   │   └── sensor.py
#   ├── ai/
#   │   ├── neural_network.py
#   │   └── evolution.py
#   └── assets/  (vide, non requis)
```

### 6.2 Entraînement (TRAIN)

#### Piste Easy
```bash
python main.py --mode train --track easy --agent neuro --seed 42
```

#### Piste Medium (défaut)
```bash
python main.py --mode train --track medium --agent neuro --seed 42
```

#### Piste Hard
```bash
python main.py --mode train --track hard --agent neuro --seed 42
```

#### Mode headless (sans affichage)
```bash
python main.py --mode train --track medium --agent neuro --headless
```

**Sortie attendue** : 
- Logs console par génération : `Gen XXX | Best: YYY | Mean: ZZZ | Success: W% ...`
- Fichier CSV : `logs/train_medium.csv`
- Modèle sauvegardé : `models/best_medium.json` (lors d'amélioration)
- Checkpoints : `models/checkpoints/checkpoint_medium_genXX.json` (tous les 10 générations)

### 6.3 Visualisation (PLAY)

```bash
python main.py --mode play --track medium --agent neuro
```

**Contrôles** :
- `ESC` : quitter
- `SPACE` : pause/reprise
- `R` : réinitialiser l'épisode
- `T` : afficher/masquer les rayons des capteurs

**Affichage** : 
- Piste avec murs, obstacles, checkpoints
- Voiture avec capteurs raycast (optionnel)
- HUD : agent, track, épisode, récompense, checkpoints, temps, FPS

### 6.4 Évaluation (EVAL)

```bash
python main.py --mode eval --track medium --agent neuro --seed 42
```

**Sortie** : statistiques sur `EVAL_EPISODES = 100` épisodes :
- Récompense moyenne ± écart-type
- Taux de succès
- Distance moyenne parcourue

### 6.5 Visualisation des Courbes (PLOT)

#### Syntaxe standard
```bash
python main.py --mode plot --track medium
```

#### Syntaxe raccourcie (avec flag --plot)
```bash
python main.py --plot --track medium
```

**Sortie** :
- Affichage interactif (matplotlib) avec 2 graphiques :
  - **Fitness vs. Génération** : courbes best et mean
  - **Success Rate vs. Génération** : évolution du taux de réussite
- Sauvegarde automatique : `results/plots/training_medium.png`

### 6.6 Comparaison d'Agents

#### Random baseline
```bash
python main.py --mode play --track easy --agent random
python main.py --mode eval --track easy --agent random
```

#### Heuristic baseline
```bash
python main.py --mode play --track easy --agent heuristic
python main.py --mode eval --track easy --agent heuristic
```

---

## 7. Résultats Attendus (Analyse Qualitative)

### 7.1 Piste Easy

**Comportement attendu** : convergence rapide (20-40 générations) vers une politique fonctionnelle. Les agents apprennent rapidement à suivre l'ovale sans collision. Le taux de succès augmente progressivement jusqu'à 80-100% en fin de training.

**Métriques observées** :
- Fitness best : croissance stable puis plateau
- Success rate : augmentation progressive jusqu'à saturation
- Distance moyenne : atteint rapidement la longueur complète de la piste

### 7.2 Piste Medium

**Comportement attendu** : convergence modérée (50-80 générations). Les agents doivent apprendre à négocier les virages sinusoïdaux et éviter les obstacles. Le taux de succès reste variable (40-70%) en raison des obstacles aléatoires.

**Métriques observées** :
- Fitness best : croissance plus lente avec possibles plateaux intermédiaires
- Success rate : progression graduelle mais instable
- Variance plus élevée entre les runs

### 7.3 Piste Hard

**Comportement attendu** : convergence lente et instable (100+ générations). Les virages serrés et le corridor étroit nécessitent une coordination précise. Le taux de succès reste faible (<30%) même après training complet, certains runs peuvent ne jamais converger.

**Métriques observées** :
- Fitness best : progression irrégulière avec de nombreux plateaux
- Success rate : reste faible et très variable
- Possibilité de convergence prématurée vers des optima locaux (agents restant bloqués)

### 7.4 Comparaison des Agents

- **Random** : performance nulle (~0% succès), sert de sanity check.
- **Heuristic** : performance modeste sur Easy (~30-50% succès), échoue sur Medium/Hard.
- **Neuroévolution** : surpasse systématiquement les baselines, mais efficacité dépend fortement de la difficulté de la piste.


## 9. Structure des Fichiers

```
Car_2D_Course/
├── main.py                  # Point d'entrée (train/play/eval/plot)
├── settings.py              # Hyperparamètres et configuration
├── README.md                # Ce document
├── requirements.txt         # Dépendances Python
├── simulation/
│   ├── __init__.py
│   ├── car.py               # Modèle physique de la voiture (2D top-down)
│   └── sensor.py            # Capteurs raycast pour détection d'obstacles
├── ai/
│   ├── __init__.py
│   ├── neural_network.py    # MLP feedforward (numpy pur)
│   └── evolution.py         # Algorithme génétique (GA)
├── logs/                    # Créé automatiquement
│   └── train_{track}.csv    # Logs CSV par piste
├── models/                  # Créé automatiquement
│   ├── best_{track}.json    # Meilleurs modèles par piste
│   └── checkpoints/         # Checkpoints périodiques du GA
└── results/                 # Créé automatiquement
    └── plots/               # Graphiques matplotlib
        └── training_{track}.png
```

### Note sur le dossier `assets/`
Le dossier `assets/` existe dans la structure mais est **entièrement vide**. Il n'est pas utilisé par le code actuel et peut être ignoré. Les pistes sont générées procéduralement au runtime par `build_track()`, et le rendu utilise les primitives de pygame (lignes, cercles, rectangles) sans fichiers externes.

---

## 10. Configuration Avancée

### Modifier les Hyperparamètres

Éditer `settings.py` pour ajuster :

```python
# GA
POPULATION_SIZE = 50        # Taille de la population
GENERATIONS = 150           # Nombre de générations
MUTATION_RATE = 0.15        # Probabilité de mutation par gène
MUTATION_STRENGTH = 0.3     # Amplitude du bruit gaussien

# Neural Network
NN_HIDDEN_SIZES = [16, 12]  # Architecture des couches cachées
NN_ACTIVATION = "tanh"      # Fonction d'activation

# Sensors
SENSOR_COUNT = 5
SENSOR_ANGLES_DEG = [-60, -30, 0, 30, 60]
SENSOR_MAX_RANGE = 200

# Rewards
REWARD_SURVIVAL = 0.05
REWARD_CHECKPOINT = 100.0
PENALTY_COLLISION = -50.0
```

### Exécuter une Ablation

Exemple : tester l'impact de 3 capteurs vs. 7 capteurs

1. Modifier `settings.py` :
```python
SENSOR_COUNT = 3
SENSOR_ANGLES_DEG = [-45, 0, 45]
STATE_DIM = 3 + 3  # sensors + vx/vy/angle
```

2. Entraîner :
```bash
python main.py --mode train --track medium --agent neuro --seed 42
```

3. Comparer les logs et plots avec la configuration par défaut.

---

## 11. Limitations et Perspectives

### Limitations Actuelles

1. **Scalabilité** : GA devient coûteux avec des réseaux très profonds (>500 paramètres).
2. **Exploration** : pas de mécanisme de novelty search, risque de convergence prématurée.
3. **Généralisation** : agents entraînés sur une piste spécifique ne se transfèrent pas directement aux autres.
4. **Physique simplifiée** : modèle top-down 2D, friction et accélération linéaires.

### Améliorations Possibles

- **Coévolution** : évolution simultanée de la topologie du réseau et des poids (NEAT).
- **Transfer learning** : pré-entraînement sur Easy puis fine-tuning sur Hard.
- **Curriculum learning** : augmentation progressive de la difficulté des pistes.
- **Méta-apprentissage** : optimisation des hyperparamètres du GA par méta-GA.
- **Multi-objectifs** : optimiser simultanément fitness, efficacité énergétique, smoothness.

---

## 12. Références

- **Neuroévolution** : Stanley, K. O., & Miikkulainen, R. (2002). "Evolving Neural Networks through Augmenting Topologies" (NEAT).
- **Reinforcement Learning** : Sutton, R. S., & Barto, A. G. (2018). "Reinforcement Learning: An Introduction" (2nd ed.).
- **Algorithmes Génétiques** : Mitchell, M. (1998). "An Introduction to Genetic Algorithms".
- **Raycast Sensors** : Documentation Pygame : collision detection et ray-segment intersection.

---

## 13. Licence et Contact

Ce projet est développé à des fins éducatives et de recherche. Le code est fourni "tel quel" sans garantie.

**AUTEUR** : ELFILALI ECH-CHAFIQ Halima
**Date** : Janvier 2026

---

## 14. FAQ

**Q : Pourquoi neuroévolution plutôt que DQN ?**  
R : La neuroévolution évite les complications liées aux gradients (explosion/vanishing), fonctionne bien avec des fitness bruitées, et permet une parallélisation naturelle de l'évaluation.

**Q : Combien de temps prend un training complet ?**  
R : Sur CPU moderne, environ 5-15 minutes pour Easy, 15-30 minutes pour Medium, 30-60 minutes pour Hard (avec 50 individus × 150 générations).

**Q : Peut-on entraîner avec GPU ?**  
R : Le code actuel utilise numpy pur (pas de framework deep learning), donc pas d'accélération GPU. Pour GPU, migrer vers PyTorch/JAX nécessiterait une refonte significative.

**Q : Les agents généralisent-ils à d'autres pistes ?**  
R : Non, les agents sont fortement spécialisés sur la piste d'entraînement. Tester un agent Easy sur Hard donne de mauvais résultats.

**Q : Que faire si matplotlib n'est pas installé ?**  
R : Le mode PLOT affichera un message d'erreur clair. Installer via `pip install matplotlib`.

---

**Fin du README**