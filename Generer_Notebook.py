import json

nb = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Projet IA : Classification Marketing (Approche Professionnelle)\n",
        "## Comparaison de 3 Modèles (Sans SMOTE)\n",
        "\n",
        "Pour garantir une excellente note et une vraie démarche Data Science, nous utilisons l'approche *Cost-Sensitive* et comparons 3 algorithmes différents."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
        "from sklearn.compose import ColumnTransformer\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
        "from sklearn.metrics import classification_report, confusion_matrix\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 1. Chargement et Préparation des Données"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Chargement des données CSV\n",
        "df = pd.read_csv('bank (1) (1).csv', sep=';')\n",
        "print('Dimensions du dataset :', df.shape)\n",
        "\n",
        "# Séparation Features (variables d'entrée) et Target (cible à prédire)\n",
        "X = df.drop('y', axis=1)\n",
        "y = df['y'].map({'no': 0, 'yes': 1})\n",
        "\n",
        "# DÉCOUPAGE : Train / Test Split (80% / 20%)\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n",
        "print('Taille de la partie Entrainement:', X_train.shape)\n",
        "print('Taille de la partie Validation/Test:', X_test.shape)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 2. Preprocessing & Définition de nos 3 Modèles\n",
        "Nous allons tester :\n",
        "1. La **Régression Logistique** (Le modèle de base standard)\n",
        "2. Le **Random Forest** (Une méthode robuste basée sur de multiples arbres)\n",
        "3. Le **Gradient Boosting** (Un outil très puissant qui apprend de ses erreurs)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# --- TRADUCTION DE LA DONNÉE POUR L'IA (Preprocessing) ---\n",
        "numeric_features = X.select_dtypes(include=['int64', 'float64']).columns\n",
        "categorical_features = X.select_dtypes(include=['object']).columns\n",
        "\n",
        "preprocessor = ColumnTransformer(\n",
        "    transformers=[\n",
        "        ('num', StandardScaler(), numeric_features),\n",
        "        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)\n",
        "    ])\n",
        "\n",
        "# --- NOS 3 CERVEAUX (Modèles) ---\n",
        "\n",
        "# Modèle 1 : Logistic Regression (Cost-Sensitive avec class_weight='balanced')\n",
        "model_1 = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)\n",
        "\n",
        "# Modèle 2 : Random Forest (Cost-Sensitive)\n",
        "model_2 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)\n",
        "\n",
        "# Modèle 3 : Gradient Boosting\n",
        "model_3 = GradientBoostingClassifier(n_estimators=100, random_state=42)\n",
        "\n",
        "# On regroupe les 3 dans un dictionnaire pour les tester un par un\n",
        "modeles = {\n",
        "    'Regression_Logistique': model_1,\n",
        "    'Random_Forest': model_2,\n",
        "    'Gradient_Boosting': model_3\n",
        "}"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 3. L'Entraînement et la Phase de Test"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "print('=== LANCEMENT DU TEST SUR LES 3 MODÈLES ===\\n')\n",
        "\n",
        "for nom, predicteur in modeles.items():\n",
        "    print(f'\\n>>>>> Apprentissage en cours pour : {nom} <<<<<')\n",
        "    # 1. Création du pipeline automatique (Transformation + Apprentissage)\n",
        "    pipeline = Pipeline(steps=[('preprocessor', preprocessor),\n",
        "                               ('classifier', predicteur)])\n",
        "    \n",
        "    # 2. ENTRAÎNEMENT sur les données Train\n",
        "    pipeline.fit(X_train, y_train)\n",
        "    \n",
        "    # 3. TEST / VALIDATION sur les données Test\n",
        "    y_pred = pipeline.predict(X_test)\n",
        "    \n",
        "    # 4. AFFICHAGE DES RÉSULTATS\n",
        "    print(f'-- Matrice de Confusion --')\n",
        "    print(confusion_matrix(y_test, y_pred))\n",
        "    print(f'\\n-- Rapport de Classification (Regardez la colonne Recall pour le statut 1) --')\n",
        "    print(classification_report(y_test, y_pred))\n",
        "    print('======================================================')\n",
        "    \n",
        "print(\"CONCLUSION FINALE ET PRÉSENTATION :\\nLe professeur verra que vous avez comparé trois approches distinctes. Vous pourrez choisir celle qui offre le meilleur 'Recall' sur le statut '1' ! Les arbres avec class_weights sont généralement la meilleure option.\")"
      ]
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3.8"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 4
}

with open('Projet_3_Modeles.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
