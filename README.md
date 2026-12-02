# Prédiction du niveau d'obésité

Projet universitaire de classification multiclasse visant à prédire le niveau d'obésité à partir des habitudes alimentaires et du mode de vie. Ce projet consiste à entraîner, évaluer et comparer deux modèles de Machine Learning : Support Vector Machine (SVM) et CatBoost.

## Informations sur le projet

- **Auteur :** Chahd Belkahla
- **Formation :** Licence en Sciences Informatiques – Génie Logiciel
- **Établissement :** ISSAT Sousse
- **Année universitaire :** 2026–2027
- **Type de projet :** Projet universitaire
- **Domaine :** Intelligence Artificielle / Machine Learning

## Contenu du projet

| Fichier ou dossier | Rôle |
|---|---|
| `dataset/ObesityDataSet.csv` | Jeu de données brut ; la cible d'origine est `NObeyesdad`. |
| `analyse_exploratoire_obesity.py` | Analyse exploratoire, retrait des doublons exacts et génération du split commun. |
| Analyse_Exploratoire_Obesity.ipynb | Version interactive de l'analyse exploratoire, organisée en cellules Markdown et Python pour faciliter l'exécution et la visualisation des résultats étape par étape. |
| `train.csv`, `test.csv` | Jeux d'entraînement et de test générés à la racine du projet. |
| `dataset/svm.ipynb` | Entraînement et évaluation du SVM. |
| `dataset/catboost_obesity.ipynb` | Entraînement et évaluation de CatBoost. |
| `Comparaison_Modeles_Obesity.ipynb` | Comparaison des métriques, des rapports par classe et des matrices de confusion. |
| `requirements.txt` | Dépendances Python du projet. |
| `resultats_catboost.csv` | Résultats sauvegardés du modèle CatBoost. |
| `dataset/resultats_svm/sans_HW/` | Résultats sauvegardés du SVM sans `Height` et `Weight`. |
| `rapport_analyse_exploratoire.pdf` | Rapport de l'analyse exploratoire. |

Le dossier `dataset/` contient également une version ARFF du dataset et des copies des fichiers train/test.

## Méthodologie

- La cible `NObeyesdad` est renommée `Obesity_Level` lors de la préparation des données.
- Après retrait des doublons exacts, le split est stratifié à 80/20 avec `random_state=42` : 1 669 observations pour l'entraînement et 418 pour le test.
- Les notebooks SVM et CatBoost retirent `Height` et `Weight` conformément à la décision du projet.
- Le SVM utilise une standardisation des variables numériques et un encodage one-hot des catégories dans un pipeline.
- CatBoost utilise les variables catégorielles natives.
- Les évaluations comprennent notamment l'accuracy, les scores F1 macro et pondéré, les rapports par classe et les matrices de confusion. La validation croisée utilise cinq plis sur les données d'entraînement.

## Résultats expérimentaux

Résultats obtenus sur le jeu de test :

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| SVM de base | 76,79 % | 75,84 % |
| SVM optimisé | 78,95 % | 78,33 % |
| CatBoost | 83,49 % | 83,29 % |

CatBoost obtient les meilleures performances parmi les modèles évalués, avec une accuracy de 83,49 % et un F1-score macro de 83,29 %.

Ces résultats concernent ce dataset et ce split ; ils ne garantissent pas les mêmes performances sur de nouvelles données réelles.

## Technologies utilisées

- **Langage :** Python
- **Environnement :** Jupyter Notebook / VS Code
- **Bibliothèques :** Scikit-learn, CatBoost, Pandas, NumPy, Matplotlib, Seaborn
- **Gestion des données :** CSV, ARFF
- **Versionnement :** Git et GitHub

## Installation

Depuis la racine du projet, dans PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dans VS Code, ouvrez le notebook voulu, sélectionnez comme noyau Python l'interpréteur `.venv`, puis choisissez **Run All**. Le noyau doit utiliser l'environnement où les dépendances ont été installées.

## Exécution

Exécutez d'abord l'analyse exploratoire pour créer ou régénérer les partitions communes :

```powershell
.\.venv\Scripts\python.exe .\analyse_exploratoire_obesity.py
```

Ensuite, depuis VS Code :

1. Exécutez `dataset/catboost_obesity.ipynb` et `dataset/svm.ipynb` pour entraîner et évaluer les modèles.
2. Exécutez `Comparaison_Modeles_Obesity.ipynb` pour afficher la comparaison.

Le notebook de comparaison utilise également les fichiers de résultats sauvegardés produits par les notebooks de modèles. Si vous régénérez les partitions ou relancez les modèles, relancez les notebooks concernés avant la comparaison.

## Publication sur GitHub

Avant le premier `git add`, vérifiez les fichiers sélectionnés. Ne publiez pas les environnements `.venv/` ou `.venv-1/`, les caches Python, ni les fichiers temporaires de CatBoost (`dataset/catboost_info/`). Vérifiez également les conditions de réutilisation du dataset avant de le publier.

Exemple de publication après avoir créé un dépôt vide sur GitHub :

```powershell
git init
git add README.md requirements.txt analyse_exploratoire_obesity.py Comparaison_Modeles_Obesity.ipynb
git add train.csv test.csv resultats_catboost.csv rapport_analyse_exploratoire.pdf
git add dataset/ObesityDataSet.csv dataset/ObesityDataSet.arff dataset/svm.ipynb dataset/catboost_obesity.ipynb
git add dataset/train.csv dataset/test.csv dataset/resultats_svm/sans_HW/resultats_svm_sans_HW.csv
git commit -m "Initial project upload"
git branch -M main
git remote add origin <URL_DU_DEPOT_GITHUB>
git push -u origin main
```

Remplacez `<URL_DU_DEPOT_GITHUB>` par l'adresse HTTPS ou SSH de votre dépôt.

Si vous souhaitez aussi publier le fichier d'importance du SVM, ajoutez explicitement `dataset/resultats_svm/sans_HW/importance_svm_sans_HW.csv` à la commande `git add`.

## Auteur

**Chahd Belkahla**

- GitHub : [github.com/chahd33](https://github.com/chahd33)
- LinkedIn : [Profil LinkedIn](https://www.linkedin.com/in/chahd-belkahla-0aa058331/)

---

*Projet réalisé dans le cadre de la Licence en Sciences Informatiques, spécialité Génie Logiciel, à l'ISSAT Sousse.*
