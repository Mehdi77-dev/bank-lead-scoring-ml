import json

nb = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Projet IA : Classification Marketing (Comparatif avec Visuels 📊)\n",
        "Cette version du fichier est spécialement faite pour extraire les **courbes et matrices visuelles** à destination du rapport final Word."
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
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# 1. Pr&eacute;paration des Donn&eacute;es\n",
        "df = pd.read_csv('bank (1) (1).csv', sep=';')\n",
        "X = df.drop('y', axis=1)\n",
        "y = df['y'].map({'no': 0, 'yes': 1})\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n",
        "\n",
        "# 2. Moteur de traitement\n",
        "numeric_features = X.select_dtypes(include=['int64', 'float64']).columns\n",
        "categorical_features = X.select_dtypes(include=['object']).columns\n",
        "preprocessor = ColumnTransformer(\n",
        "    transformers=[\n",
        "        ('num', StandardScaler(), numeric_features),\n",
        "        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)\n",
        "    ])\n",
        "\n",
        "# 3. Les 3 Algorithmes\n",
        "modeles = {\n",
        "    'Regression_Logistique_Pondérée': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),\n",
        "    'Random_Forest_Pondéré': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),\n",
        "    'Gradient_Boosting_Standard': GradientBoostingClassifier(n_estimators=100, random_state=42)\n",
        "}\n",
        "\n",
        "print('Données Chargées, Moteurs Prêts ! Passez à la cellule suivante.')"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# 4. Entrainement et Affichage des GRAPHIQUES\n",
        "for nom, predicteur in modeles.items():\n",
        "    # Entrainement\n",
        "    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', predicteur)])\n",
        "    pipeline.fit(X_train, y_train)\n",
        "    y_pred = pipeline.predict(X_test)\n",
        "    \n",
        "    # Création du Graphique (Matrice de Confusion Heatmap Seaborn)\n",
        "    cm = confusion_matrix(y_test, y_pred)\n",
        "    plt.figure(figsize=(6, 4))\n",
        "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', \n",
        "                xticklabels=['Client NON (0)', 'Client OUI (1)'], \n",
        "                yticklabels=['Client NON (0)', 'Client OUI (1)'])\n",
        "    plt.title(f'Performance {nom}', fontsize=14, fontweight='bold')\n",
        "    plt.ylabel('VÉRITÉ (Réalité Cachée)', fontsize=12)\n",
        "    plt.xlabel('PROPOSITION DE L\\'IA (Prédiction)', fontsize=12)\n",
        "    plt.show() # Affiche l'image !\n",
        "    \n",
        "    # Rapport Texte\n",
        "    print(f\"\\n-- Rapport détaillé de {nom} --\")\n",
        "    print(classification_report(y_test, y_pred))\n",
        "    print(\"=\"*70)\n",
        "    print(\"\\n\")"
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

with open('Projet_Maitre_Graphiques.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
