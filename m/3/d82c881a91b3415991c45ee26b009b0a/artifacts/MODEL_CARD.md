
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow

from mlflow import MlflowClient

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from sklearn.inspection import permutation_importance

from xai_commun import (
    NOM,
    ALIAS,
    VERSION,
    m,
    X,
    Xte,
    yte
)


# =====================================================
# 1. INITIALISATION
# =====================================================

client = MlflowClient()

REPORTS = Path("reports")
DATA_FILE = Path("data/transactions.csv")

REPORTS.mkdir(parents=True, exist_ok=True)

mlflow.set_experiment("tp7-explicabilite")


# =====================================================
# 2. INFORMATIONS DU MODELE
# =====================================================

nom_modele = NOM
alias = ALIAS
version = str(VERSION.version)
run_origine = VERSION.run_id

# Récupération de la version depuis le registre
version_mlflow = client.get_model_version(
    name=NOM,
    version=version
)

famille = type(m).__name__

# Récupération des paramètres
if hasattr(m, "get_params"):
    reglages = m.get_params()
else:
    reglages = {}

print("Modèle :", nom_modele)
print("Version :", version)
print("Alias :", alias)
print("Famille :", famille)


# =====================================================
# 3. INFORMATIONS SUR LES DONNEES
# =====================================================

if DATA_FILE.exists():

    df = pd.read_csv(DATA_FILE)

    nombre_lignes = len(df)

    empreinte = hashlib.md5(
        DATA_FILE.read_bytes()
    ).hexdigest()

    # Recherche de la colonne cible
    colonnes_cibles = [
        "fraude",
        "is_fraud",
        "fraud",
        "target",
        "label"
    ]

    colonne_cible = next(
        (c for c in colonnes_cibles if c in df.columns),
        None
    )

    if colonne_cible:
        part_fraudes = (
            df[colonne_cible].mean() * 100
        )
        part_fraudes = round(float(part_fraudes), 2)
    else:
        part_fraudes = None

else:

    nombre_lignes = "Non disponible"
    empreinte = "Non disponible"
    part_fraudes = None


# Origine des données : à renseigner selon le dataset
origine_donnees = "À préciser : réelles ou synthétiques"


# =====================================================
# 4. CALCUL DES PERFORMANCES
# =====================================================

pred = m.predict(Xte)

f1 = f1_score(
    yte,
    pred,
    zero_division=0
)

precision = precision_score(
    yte,
    pred,
    zero_division=0
)

recall = recall_score(
    yte,
    pred,
    zero_division=0
)

# Calcul de l'AUC
if hasattr(m, "predict_proba"):

    probabilites = m.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, probabilites)

elif hasattr(m, "decision_function"):

    probabilites = m.decision_function(Xte)
    auc = roc_auc_score(yte, probabilites)

else:

    auc = None


# =====================================================
# 5. EXPLICABILITE GLOBALE
# =====================================================

print("\nCalcul de l'importance des variables...")

perm = permutation_importance(
    m,
    Xte,
    yte,
    scoring="f1",
    n_repeats=10,
    random_state=0
)

# Création du classement des variables
importance = pd.DataFrame({
    "variable": Xte.columns,
    "importance": perm.importances_mean
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

top_variables = importance.head(5)

variables_influentes = "\n".join(
    f"- {row.variable} : {row.importance:.4f}"
    for row in top_variables.itertuples()
)

# Sauvegarde des importances
importance.to_csv(
    REPORTS / "importance_variables.csv",
    index=False
)


# =====================================================
# 6. METHODES D'EXPLICABILITE
# =====================================================

methodes_globales = [
    "Permutation Feature Importance",
    "SHAP TreeExplainer"
]

methodes_locales = [
    "LIME",
    "Explication locale SHAP (si générée)"
]

# Vérification des fichiers d'explication disponibles
fichiers_xai = [
    f.name
    for f in REPORTS.iterdir()
    if f.is_file()
    and f.suffix in (".png", ".html", ".json", ".csv")
]

print("\nFichiers d'explication disponibles :")
for fichier in fichiers_xai:
    print("-", fichier)


# =====================================================
# 7. COMPARAISON AVEC LES MODELES INTERPRETABLES
# =====================================================

fichier_comparaison = REPORTS / "interpretables.json"

comparaison = []

if fichier_comparaison.exists():

    with open(
        fichier_comparaison,
        "r",
        encoding="utf-8"
    ) as f:

        resultats = json.load(f)

    for nom, valeurs in resultats.items():

        comparaison.append(
            f"- **{nom}** : "
            f"F1 = {valeurs.get('f1', 'N/A')}, "
            f"fraudes détectées = "
            f"{valeurs.get('fraudes_detectees', 'N/A')}"
        )

else:

    comparaison.append(
        "Fichier interpretables.json non disponible."
    )

comparaison_texte = "\n".join(comparaison)


# =====================================================
# 8. LIMITES ET RISQUES CONNUS
# =====================================================

limites = """
- Risque de faux positifs : transactions légitimes classées comme fraude.
- Risque de faux négatifs : fraudes non détectées.
- Déséquilibre possible entre les classes.
- Risque de Data Drift lorsque les comportements évoluent.
- Les explications SHAP et LIME ne prouvent pas une causalité.
- Les performances peuvent varier selon les nouvelles données.
"""


# =====================================================
# 9. RECOMMANDATIONS
# =====================================================

recommandations = """
- Surveiller régulièrement les performances du modèle.
- Contrôler les faux positifs et les faux négatifs.
- Surveiller l'évolution des données.
- Réévaluer le modèle en cas de baisse des performances.
- Prévoir une validation humaine pour les décisions sensibles.
- Conserver la traçabilité des versions et des prédictions.
"""


# =====================================================
# 10. TRACABILITE MLFLOW
# =====================================================

experience = client.get_experiment_by_name(
    "tp7-explicabilite"
)

run_xai_id = "Non disponible"

if experience:

    runs = client.search_runs(
        experiment_ids=[experience.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=100
    )

    for run in runs:

        tags = run.data.tags

        if (
            tags.get("modele") == NOM
            and str(tags.get("modele_version")) == version
        ):

            run_xai_id = run.info.run_id
            break


# =====================================================
# 11. CREATION DE LA MODEL CARD
# =====================================================

model_card = f"""
# Model Card - Détection de fraude

## Modèle

- Nom : {nom_modele}
- Alias : {alias}
- Version : {version}
- Famille : {famille}
- Réglages : `{reglages}`
- Run d'origine MLflow : {run_origine}

## Objectif et usage prévu

Détecter automatiquement les transactions potentiellement
frauduleuses afin d'aider les équipes de contrôle à identifier
les opérations suspectes.

Le modèle sert d'outil d'aide à la décision.

## Usages exclus

- Ne pas utiliser comme unique moyen de décision.
- Ne pas bloquer automatiquement un client sans vérification.
- Ne pas utiliser sur des données différentes sans validation.
- Ne pas considérer une prédiction comme une preuve de fraude.

## Données

- Fichier : {DATA_FILE}
- Nombre de lignes : {nombre_lignes}
- Part de fraudes : {str(part_fraudes) + "%" if part_fraudes is not None else "Non disponible"}
- Empreinte MD5 (donnees_md5) : {empreinte}
- Origine des données : {origine_donnees}

## Performances

Jeu de test : {len(yte)} transactions.

- F1 : {f1:.4f}
- Précision : {precision:.4f}
- Rappel : {recall:.4f}
- AUC : {f"{auc:.4f}" if auc is not None else "Non disponible"}

## Méthodes d'explicabilité

### Globales

- Permutation Feature Importance
- SHAP TreeExplainer (si le rapport a été généré)

### Locales

- LIME (si le rapport a été généré)
- SHAP local (si le rapport a été généré)

### Variables les plus influentes

{variables_influentes}

## Comparaison avec un modèle interprétable

{comparaison_texte}

## Limites et risques connus

{limites}

## Recommandations d'utilisation et de surveillance

{recommandations}

## Traçabilité

- Expérience MLflow : tp7-explicabilite
- Run des explications : {run_xai_id}
- Run d'origine du modèle : {run_origine}
- Nom du modèle : {nom_modele}
- Version : {version}
"""


# =====================================================
# 12. ENREGISTREMENT DE LA MODEL CARD
# =====================================================

chemin_card = REPORTS / "model_card.md"

chemin_card.write_text(
    model_card,
    encoding="utf-8"
)


# =====================================================
# 13. AFFICHAGE DU RESULTAT
# =====================================================

print("\n" + "=" * 55)
print("       MODEL CARD GENEREE AVEC SUCCES")
print("=" * 55)

print("\nModèle :", nom_modele)
print("Version :", version)
print("F1 :", round(f1, 4))
print("Precision :", round(precision, 4))
print("Recall :", round(recall, 4))
print("AUC :", round(auc, 4) if auc is not None else "N/A")

print("\nVariables les plus influentes :")
print(variables_influentes)

print("\nRun XAI :", run_xai_id)

print("\nFichier généré :", chemin_card)
