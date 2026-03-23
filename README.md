# TP Deep Learning — Master Big Data ISM

## 📋 Présentation du projet

Ce projet regroupe les trois exercices du TP Deep Learning dans un seul projet VS Code structuré, propre et exécutable.

| Exercice | Sujet | Fichier CSV | Type de problème |
|---|---|---|---|
| **Exercice 1** | Classification MNIST (chiffres manuscrits) | *(intégré dans Keras)* | Classification multiclasse |
| **Exercice 2** | Prédiction gamme de prix téléphones mobiles | `train.csv` | Classification multiclasse |
| **Exercice 3** | Prédiction rendement du riz (Paddy yield) | `rice_yield_data.csv` | Régression |

---

## 📁 Structure du projet

```
tp_deep_learning/
│
├── data/                          # Fichiers CSV
│   ├── train.csv                  # Données téléphones mobiles (Exercice 2)
│   └── rice_yield_data.csv        # Données rendement du riz (Exercice 3)
│
├── notebooks/                     # Notebooks Jupyter (un par exercice)
│   ├── exercice1_mnist.ipynb      # Ex.1 : MNIST — Perceptron, MLP, Grid Search
│   ├── exercice2_mobile_price.ipynb  # Ex.2 : Mobile Price Classification
│   └── exercice3_rice_yield.ipynb    # Ex.3 : Régression Paddy Yield
│
├── figures/                       # Graphiques générés automatiquement
│   └── (générés à l'exécution)
│
├── models/                        # Modèles Keras sauvegardés
│   └── (générés à l'exécution)
│
├── requirements.txt               # Dépendances Python
└── README.md                      # Ce fichier
```

---

##  Installation et exécution

### 1. Prérequis
- Python 3.8 ou supérieur
- VS Code avec l'extension **Jupyter** installée

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Lancer les notebooks dans VS Code

Ouvrir VS Code dans le dossier `tp_deep_learning/`, puis ouvrir chaque notebook dans `notebooks/`.

Ordre recommandé d'exécution :
1. `exercice1_mnist.ipynb`
2. `exercice2_mobile_price.ipynb`
3. `exercice3_rice_yield.ipynb`

> **Important :** Exécuter les cellules dans l'ordre (Kernel → Run All).

---

## 📚 Détail des exercices

### Exercice 1 — Classification MNIST (10 parties)

| Partie | Contenu |
|---|---|
| Partie 1 | Chargement et exploration du dataset MNIST |
| Partie 2 | Prétraitement : reshape, float32, normalisation |
| Partie 3 | Encodage One-Hot des labels |
| Partie 4 | Perceptron multiclasses (Dense 10 + Softmax) |
| Partie 5 | Analyse de l'apprentissage (loss, accuracy, SGD) |
| Partie 6 | Validation croisée, courbes train vs validation |
| Partie 7 | Grid Search hyperparamètres (SciKeras + GridSearchCV) |
| Partie 8 | Sauvegarde et rechargement du modèle |
| Partie 9 | MLP 1 couche cachée (100 neurones, ReLU) |
| Partie 10 | MLP 2 couches cachées (300+300 neurones) |
| Q. Supp. 1 | Impact learning rate et batch size |
| Q. Supp. 2 | Amélioration avec Dropout |

### Exercice 2 — Mobile Price Classification

- Exploration des données (corrélations, distribution)
- Modèles : Régression Logistique, KNN, Arbre de Décision, Random Forest, Gradient Boosting, MLP
- Évaluation : Accuracy, Matrice de confusion, Precision/Recall/F1, Courbe ROC
- Importance des features

### Exercice 3 — Rice Yield Prediction

- Prétraitement tabulaire (encodage, normalisation)
- MLP dense pour régression (sortie linéaire)
- Callbacks : EarlyStopping, ReduceLROnPlateau
- Évaluation : MSE, RMSE, MAE, R²
- Comparaison MLP vs Random Forest

---

##  Figures générées

Toutes les figures sont automatiquement sauvegardées dans le dossier `figures/` :

| Fichier | Description |
|---|---|
| `mnist_une_image.png` | Une image MNIST |
| `mnist_grille_images.png` | Grille 5×5 images MNIST |
| `partie5_analyse_apprentissage.png` | Loss et accuracy perceptron |
| `partie6_train_vs_validation.png` | Courbes train vs val (perceptron) |
| `partie9_taille_couche_cachee.png` | Impact taille couche cachée |
| `partie10_comparaison_profondeur.png` | MLP 1 vs 2 couches |
| `qsupp2_dropout_comparaison.png` | Impact du Dropout |
| `ex2_distribution_prix.png` | Distribution price_range |
| `ex2_correlations.png` | Corrélations features vs prix |
| `ex2_heatmap_correlation.png` | Heatmap complète |
| `ex2_comparaison_modeles.png` | Comparaison tous modèles |
| `ex2_matrice_confusion.png` | Matrice de confusion |
| `ex2_courbe_roc.png` | Courbes ROC |
| `ex2_feature_importance.png` | Importance des features |
| `ex3_distribution_cible.png` | Distribution Paddy Yield |
| `ex3_rendement_par_variete.png` | Rendement par variété |
| `ex3_learning_curves.png` | Courbes apprentissage régression |
| `ex3_predictions_vs_reel.png` | Prédictions vs valeurs réelles |
| `ex3_feature_importance.png` | Importance features régression |

---

##  Checklist de vérification

- [x] Exercice 1 — Toutes les 10 parties + 2 questions supplémentaires
- [x] Exercice 2 — 5 méthodes ML + MLP + évaluation complète
- [x] Exercice 3 — Prétraitement tabulaire + MLP régression + évaluation
- [x] Données correctes utilisées (train.csv → Ex.2, rice_yield_data.csv → Ex.3)
- [x] Visualisations sauvegardées dans `figures/`
- [x] Modèles sauvegardés dans `models/`
- [x] Code commenté et résultats interprétés

---

##  Erreurs fréquentes à éviter

1. **Mauvais séparateur CSV** : `rice_yield_data.csv` utilise `;` (point-virgule), pas `,`
2. **Données non normalisées** : Toujours normaliser avant d'entraîner un réseau de neurones
3. **Oublier le reshape** : MNIST nécessite de passer de (28,28) à (784,) avant le MLP
4. **One-Hot encoding** : Obligatoire pour `categorical_crossentropy`
5. **Activation de sortie** : Softmax pour classification, Linéaire pour régression
6. **Ordre d'exécution** : Les cellules doivent être exécutées dans l'ordre
7. **EarlyStopping** : Ne pas oublier `restore_best_weights=True`

---

*Projet réalisé dans le cadre du Master Big Data — ISM*
