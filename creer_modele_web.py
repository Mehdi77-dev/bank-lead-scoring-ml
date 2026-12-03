import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

print("1. Chargement des données métier...")
df = pd.read_csv('bank (1) (1).csv', sep=';')

# On ne garde que les 6 colonnes vitales pour une interface fluide
cols = ['age', 'job', 'marital', 'balance', 'housing', 'duration', 'y']
df = df[cols].dropna()

X = df.drop('y', axis=1)
y = df['y'].map({'no': 0, 'yes': 1})

numeric_features = ['age', 'balance', 'duration']
categorical_features = ['job', 'marital', 'housing']

print("2. Construction de l'architecture d'intelligence...")
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# Le cœur de notre métier : Régression Logistique avec Pondération
model = LogisticRegression(class_weight='balanced', max_iter=1000)

pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])

print("3. Apprentissage I.A en cours...")
pipeline.fit(X, y)

print("4. Sauvegarde du Cerveau...")
joblib.dump(pipeline, 'modele_final.pkl')

print("✅ Modèle d'entreprise entraîné et exporté dans : modele_final.pkl !")
