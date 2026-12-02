# Analyse exploratoire des données (EDA) + préparation commune
# Projet : Prédiction du niveau d'obésité à partir des habitudes alimentaires et du mode de vie
# Dataset : Obesity Levels
#
# Ce script est COMMUN aux deux membres de l'équipe (SVM et CatBoost).
# Il traite les doublons exacts et crée un partage train/test commun.
# Les CSV conservent Height et Weight ; les notebooks les retirent selon
# la décision de l'équipe avant l'entraînement.

# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["figure.dpi"] = 120

RANDOM_STATE = 42  # à garder identique pour les deux membres

# Dossier du script (ou dossier courant si on est dans Jupyter/Colab,
# où __file__ n'existe pas).
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

OUTPUT_DIR = BASE_DIR / "resultats_analyse_exploratoire"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def show(obj):
    """Affiche un tableau dans Jupyter, ou en texte dans un terminal."""
    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        print(obj)
        return

    if get_ipython() is None:
        print(obj)
    else:
        display(obj)


def sauvegarder_figure(nom_fichier):
    """Enregistre la figure courante en haute résolution puis l'affiche."""
    chemin = OUTPUT_DIR / nom_fichier
    plt.tight_layout()
    plt.savefig(chemin, dpi=300, bbox_inches="tight")
    print(f"Graphique enregistré : {chemin}")
    if plt.get_backend().lower() == "agg":
        plt.close()
    else:
        plt.show()


# ============================================================
# 2. CHARGEMENT DU DATASET
# ============================================================
# Le chemin ne dépend plus du dossier depuis lequel on lance le script.
# On cherche le fichier dans dataset/ puis à côté du script.
# Attention : sous WSL/Linux, le nom est sensible à la casse.

NOM_FICHIER = "ObesityDataSet.csv"
candidats = [BASE_DIR / "dataset" / NOM_FICHIER, BASE_DIR / NOM_FICHIER]
chemin_csv = next((p for p in candidats if p.exists()), None)

if chemin_csv is None:
    raise FileNotFoundError(
        f"'{NOM_FICHIER}' introuvable. Emplacements testés : "
        + ", ".join(str(p) for p in candidats)
    )

df = pd.read_csv(chemin_csv)

# Renommer la variable cible pour avoir un nom plus explicite.
df = df.rename(columns={"NObeyesdad": "Obesity_Level"})
target_column = "Obesity_Level"

if target_column not in df.columns:
    raise KeyError(
        f"La colonne cible '{target_column}' est absente du dataset. "
        "Vérifiez le nom de la colonne."
    )

print(f"Dataset chargé avec succès : {chemin_csv}")
show(df.head())


# ============================================================
# 3. DIMENSIONS ET STRUCTURE DU DATASET
# ============================================================

print("Dimensions du dataset :", df.shape)
print("Nombre d'observations :", df.shape[0])
print("Nombre de variables :", df.shape[1])

print("\nInformations générales :")
df.info()


# ============================================================
# 4. TYPES DES VARIABLES
# ============================================================

print("\nTypes des variables :")
print(df.dtypes)

numeric_features = df.select_dtypes(include=["number"]).columns.tolist()
# "string" ajouté pour rester compatible avec les versions récentes de pandas
categorical_features = df.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()
# La cible n'est pas une variable explicative
categorical_features = [c for c in categorical_features if c != target_column]

print("\nVariables numériques :")
print(numeric_features)

print("\nVariables catégorielles (sans la cible) :")
print(categorical_features)

print("\nStatistiques descriptives des variables numériques :")
show(df.describe())

print("\nStatistiques descriptives des variables catégorielles :")
show(df[categorical_features].describe())


# ============================================================
# 5. VÉRIFICATION DES VALEURS MANQUANTES
# ============================================================

print("Valeurs manquantes par variable :")
print(df.isnull().sum())
print("\nNombre total de valeurs manquantes :", int(df.isnull().sum().sum()))

valeurs_manquantes = df.isnull()
plt.figure(figsize=(12, 5))
if valeurs_manquantes.any().any():
    sns.heatmap(valeurs_manquantes, cbar=False, cmap="viridis")
    plt.xlabel("Variables")
    plt.ylabel("Observations")
else:
    plt.axis("off")
    plt.text(
        0.5, 0.5, "Aucune valeur manquante",
        ha="center", va="center", fontsize=18,
    )
plt.title("Vérification des valeurs manquantes")
sauvegarder_figure("valeurs_manquantes.png")


# ============================================================
# 6. TRAITEMENT DES DOUBLONS
# ============================================================
# Le dataset contient des lignes exactement dupliquées. Leur origine précise
# n'est pas démontrable avec le seul CSV (pas d'identifiant individuel) : on
# les traite comme de simples doublons exacts.
# Contexte (page UCI du dataset) : environ 77 % des lignes sont synthétiques
# (générées avec Weka/SMOTE) et 23 % proviennent d'une enquête en ligne.
# On les supprime AVANT la séparation train/test : sinon une même ligne
# peut se retrouver dans l'apprentissage ET dans le test, ce qui gonfle
# artificiellement les scores.

n_avant = df.shape[0]
n_doublons = int(df.duplicated().sum())
print("Nombre de lignes dupliquées :", n_doublons)

df = df.drop_duplicates().reset_index(drop=True)

print("Dimensions avant suppression :", n_avant)
print("Dimensions après suppression :", df.shape[0])
print("Lignes supprimées :", n_avant - df.shape[0])


# ============================================================
# 6bis. VARIABLES ORDINALES ET QUASI-DOUBLONS
# ============================================================
# Choix d'équipe (à décider ensemble, valeurs par défaut = ne rien modifier) :
ARRONDIR_ORDINALES = False          # True : arrondit FCVC, NCP, CH2O, FAF, TUE à l'entier
SUPPRIMER_QUASI_DOUBLONS = False    # True : supprime les quasi-doublons détectés ci-dessous

# --- Variables ordinales (réponses d'enquête codées 0, 1, 2, 3...) ---
# Des valeurs non entières (ex. 2.45) sont probablement un artefact de la
# génération synthétique : on le vérifie au lieu de le supposer.
ORDINALES = [c for c in ["FCVC", "NCP", "CH2O", "FAF", "TUE"] if c in df.columns]

print("\nContrôle des variables ordinales :")
for c in ORDINALES:
    part_non_entiere = float((df[c] % 1 != 0).mean() * 100)
    print(f"  {c} : {part_non_entiere:.1f} % de valeurs non entières, "
          f"{df[c].nunique()} valeurs distinctes")

if ARRONDIR_ORDINALES:
    for c in ORDINALES:
        df[c] = df[c].round().astype(int)
    print("Variables ordinales arrondies à l'entier.")

# --- Quasi-doublons ---
# Deux lignes qui ne diffèrent que par des décimales ne sont pas des doublons
# exacts, mais le modèle les voit comme quasi identiques. Les tolérances
# ci-dessous sont un choix arbitraire (décimales conservées par variable).
TOLERANCES = {"Age": 0, "Height": 2, "Weight": 0}  # autres numériques : 0 décimale


def cles_arrondies(data):
    """Clé texte par ligne : numériques arrondis + catégorielles (sans la cible)."""
    arr = data[numeric_features].copy()
    for c in numeric_features:
        arr[c] = arr[c].round(TOLERANCES.get(c, 0))
    return pd.concat([arr, data[categorical_features]], axis=1).astype(str).agg("|".join, axis=1)


cle_avec_cible = cles_arrondies(df) + "|" + df[target_column].astype(str)
masque_quasi = cle_avec_cible.duplicated(keep="first")
print(f"\nQuasi-doublons (après arrondi, cible incluse) : {int(masque_quasi.sum())}")

if SUPPRIMER_QUASI_DOUBLONS:
    df = df.loc[~masque_quasi].reset_index(drop=True)
    print("Quasi-doublons supprimés. Nouvelles dimensions :", df.shape)
else:
    print("Quasi-doublons conservés (SUPPRIMER_QUASI_DOUBLONS = False).")


# ============================================================
# 7. DISTRIBUTION DES CLASSES (après suppression des doublons)
# ============================================================

class_counts = df[target_column].value_counts()
print("Nombre d'observations par classe :")
print(class_counts)
print(f"\nRapport classe majoritaire / minoritaire : "
      f"{class_counts.max() / class_counts.min():.2f}")

plt.figure(figsize=(12, 6))
sns.countplot(data=df, x=target_column, order=class_counts.index)
plt.title("Distribution des niveaux d'obésité")
plt.xlabel("Niveau d'obésité")
plt.ylabel("Nombre d'observations")
plt.xticks(rotation=45, ha="right")
sauvegarder_figure("distribution_niveaux_obesite.png")

class_percentages = df[target_column].value_counts(normalize=True) * 100

plt.figure(figsize=(10, 8))
plt.pie(
    class_percentages,
    labels=None,
    autopct="%1.1f%%",
    startangle=90,
)
plt.title("Répartition des classes en pourcentage")
plt.legend(
    class_percentages.index,
    title="Niveau d'obésité",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
)
sauvegarder_figure("repartition_classes_pourcentage.png")


# ============================================================
# 8. DISTRIBUTION DES VARIABLES NUMÉRIQUES
# ============================================================

df[numeric_features].hist(figsize=(15, 12), bins=20, edgecolor="black")
plt.suptitle("Distribution des variables numériques", y=1.02)
sauvegarder_figure("distributions_variables_numeriques.png")


# ============================================================
# 9. CORRÉLATIONS
# ============================================================
# 9a. Variables numériques (corrélations LINÉAIRES uniquement).
# Une corrélation décrit une association, pas une causalité.

plt.figure(figsize=(12, 8))
sns.heatmap(df[numeric_features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de corrélation des variables numériques")
sauvegarder_figure("matrice_correlation.png")

# 9b. Variables catégorielles vs cible : V de Cramér (0 = aucune association,
# 1 = association parfaite).

def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


assoc_cat = pd.Series(
    {c: cramers_v(df[c], df[target_column]) for c in categorical_features}
).sort_values(ascending=False)

print("\nAssociation des variables catégorielles avec la cible (V de Cramér) :")
print(assoc_cat.round(3))

plt.figure(figsize=(10, 5))
sns.barplot(x=assoc_cat.values, y=assoc_cat.index, color="steelblue")
plt.title("Association des variables catégorielles avec le niveau d'obésité")
plt.xlabel("V de Cramér")
plt.ylabel("")
sauvegarder_figure("association_categorielles_cible.png")


# ============================================================
# 10. RELATION ENTRE LE POIDS ET LE NIVEAU D'OBÉSITÉ
# ============================================================

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x=target_column, y="Weight", order=class_counts.index)
plt.title("Distribution du poids selon le niveau d'obésité")
plt.xlabel("Niveau d'obésité")
plt.ylabel("Poids (kg)")
plt.xticks(rotation=45, ha="right")
sauvegarder_figure("poids_par_niveau_obesite.png")


# ============================================================
# 11. RELATION ENTRE L'ACTIVITÉ PHYSIQUE ET LE NIVEAU D'OBÉSITÉ
# ============================================================

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x=target_column, y="FAF", order=class_counts.index)
plt.title("Activité physique selon le niveau d'obésité")
plt.xlabel("Niveau d'obésité")
plt.ylabel("Fréquence de l'activité physique (FAF)")
plt.xticks(rotation=45, ha="right")
sauvegarder_figure("activite_physique_par_niveau_obesite.png")


# ============================================================
# 11bis. CONTRÔLE DU LIEN ENTRE IMC ET CLASSE
# ============================================================
# L'IMC (Weight / Height²) est calculé ici uniquement pour le contrôle ;
# il n'est PAS ajouté aux données d'entraînement.
# Constat attendu : l'IMC augmente avec la classe, mais les plages de classes
# voisines se chevauchent. Cela montre une forte association, sans prouver
# comment les étiquettes ont été construites (à vérifier dans la
# documentation de la source).

imc = df["Weight"] / df["Height"] ** 2
ordre_classes = (
    df.assign(IMC=imc).groupby(target_column)["IMC"].median().sort_values().index
)

print("\nIMC par classe (médiane, min, max) :")
show(
    df.assign(IMC=imc)
    .groupby(target_column)["IMC"]
    .agg(["median", "min", "max"])
    .loc[ordre_classes]
    .round(2)
)

plt.figure(figsize=(12, 6))
sns.boxplot(
    data=df.assign(IMC=imc), x=target_column, y="IMC", order=ordre_classes
)
plt.title("IMC calculé selon le niveau d'obésité (contrôle)")
plt.xlabel("Niveau d'obésité")
plt.ylabel("IMC (kg/m²)")
plt.xticks(rotation=45, ha="right")
sauvegarder_figure("imc_par_niveau_obesite.png")


# ============================================================
# 12. SÉPARATION TRAIN / TEST (COMMUNE AUX DEUX MEMBRES)
# ============================================================
# Height et Weight restent dans le partage commun ; les notebooks les retirent
# conformément à la décision de l'équipe avant l'entraînement.
# Attention : la cible est fortement associée à l'IMC (voir 11bis). Si elle
# en est dérivée, un modèle disposant de Height et Weight peut surtout
# reconstituer cette règle et les scores seront très élevés. Pour mesurer
# l'apport des habitudes de vie, comparer aussi les modèles SANS ces deux
# variables (voir COLONNES_SANS_IMC ci-dessous).

X = df.drop(columns=[target_column])
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("Apprentissage :", X_train.shape, "| Test :", X_test.shape)
print("\nRépartition des classes (apprentissage) :")
print(y_train.value_counts(normalize=True).round(3))
print("\nRépartition des classes (test) :")
print(y_test.value_counts(normalize=True).round(3))

# Fuite potentielle : lignes du test quasi identiques à une ligne de l'apprentissage
cles_train = set(cles_arrondies(X_train))
n_fuites = int(cles_arrondies(X_test).isin(cles_train).sum())
print(f"\nLignes du test quasi identiques à une ligne du train : {n_fuites} "
      f"sur {len(X_test)} ({100 * n_fuites / len(X_test):.1f} %)")
if n_fuites > 0:
    print("-> Les scores peuvent être surestimés ; à signaler dans les limites.")

# Colonnes à utiliser pour la comparaison "sans Height/Weight"
COLONNES_SANS_IMC = [c for c in X.columns if c not in ("Height", "Weight")]
print("\nVariables sans Height/Weight :", COLONNES_SANS_IMC)

# Sauvegarde : chacun charge ces fichiers dans son propre notebook
train = X_train.copy()
train[target_column] = y_train
test = X_test.copy()
test[target_column] = y_test
train.to_csv(BASE_DIR / "train.csv", index=False)
test.to_csv(BASE_DIR / "test.csv", index=False)
print(f"\nFichiers train.csv et test.csv créés dans : {BASE_DIR}")


# ============================================================
# 13. FONCTION D'ÉVALUATION COMMUNE
# ============================================================
# À copier telle quelle dans le notebook SVM et dans celui de CatBoost,
# puis À APPELER après la prédiction, par exemple :
#   evaluer("SVM", y_test, y_pred, labels=sorted(y.unique()),
#           fichier_figure="matrice_confusion_svm.png")
# Le paramètre fichier_figure évite que la matrice d'un modèle écrase
# celle de l'autre.

def evaluer(nom_modele, y_vrai, y_pred, labels=None,
            fichier_figure="matrice_confusion.png"):
    """Affiche et retourne exactitude, F1 macro, rapport et matrice de confusion."""
    y_pred = np.ravel(y_pred)
    acc = accuracy_score(y_vrai, y_pred)
    f1 = f1_score(y_vrai, y_pred, average="macro")
    print(f"===== {nom_modele} =====")
    print(f"Exactitude : {acc:.4f}")
    print(f"F1 macro   : {f1:.4f}")
    print("\nRapport par classe :")
    print(classification_report(y_vrai, y_pred, digits=3))

    ConfusionMatrixDisplay.from_predictions(
        y_vrai, y_pred, labels=labels, xticks_rotation=45, cmap="Blues"
    )
    plt.title(f"Matrice de confusion : {nom_modele}")
    sauvegarder_figure(fichier_figure)
    return {"modele": nom_modele, "exactitude": acc, "f1_macro": f1}


# ============================================================
# 13bis. VALIDATION CROISÉE COMMUNE
# ============================================================
# À utiliser sur le jeu d'APPRENTISSAGE uniquement (jamais sur le test), avec
# un pipeline (encodage + modèle) pour que le prétraitement soit ajusté dans
# chaque pli. Mêmes plis pour les deux modèles grâce à RANDOM_STATE.
# Exemple : validation_croisee("SVM", pipeline_svm, X_train, y_train)
# Note : des quasi-doublons entre plis peuvent aussi gonfler ces scores.

def validation_croisee(nom_modele, modele, X_app, y_app, n_plis=5):
    """Retourne moyenne et écart-type de l'exactitude et du F1 macro."""
    cv = StratifiedKFold(n_splits=n_plis, shuffle=True, random_state=RANDOM_STATE)
    res = cross_validate(
        modele, X_app, y_app, cv=cv,
        scoring={"exactitude": "accuracy", "f1_macro": "f1_macro"},
    )
    sortie = {
        "modele": nom_modele,
        "exactitude_moy": res["test_exactitude"].mean(),
        "exactitude_std": res["test_exactitude"].std(),
        "f1_macro_moy": res["test_f1_macro"].mean(),
        "f1_macro_std": res["test_f1_macro"].std(),
    }
    print(f"===== Validation croisée ({n_plis} plis) : {nom_modele} =====")
    print(f"Exactitude : {sortie['exactitude_moy']:.4f} ± {sortie['exactitude_std']:.4f}")
    print(f"F1 macro   : {sortie['f1_macro_moy']:.4f} ± {sortie['f1_macro_std']:.4f}")
    return sortie


# ============================================================
# 14. RÉSUMÉ
# ============================================================

print("\n========== RÉSUMÉ DU DATASET ==========")
print("Observations (après suppression des doublons) :", df.shape[0])
print("Variables :", df.shape[1])
print("Variables numériques :", len(numeric_features))
print("Variables catégorielles (sans la cible) :", len(categorical_features))
print("Valeurs manquantes :", int(df.isnull().sum().sum()))
print("Doublons restants :", int(df.duplicated().sum()))
print("Classes :", df[target_column].nunique())
print("=======================================")
