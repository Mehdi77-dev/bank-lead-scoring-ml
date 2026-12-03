from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# On précharge le cerveau artificiel
try:
    model = joblib.load('modele_final.pkl')
    print("Modèle chargé avec succès pour le Web !")
except:
    print("ATTENTION : Le modèle 'modele_final.pkl' n'est pas trouvé. Exécutez creer_modele_web.py d'abord !")
    model = None

@app.route('/')
def home():
    # Affiche la fameuse page HTML premium
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Le modèle IA n\'est pas chargé.'})
    
    try:
        # Récupération des données tapées par l'utilisateur
        data = {
            'age': [int(request.form['age'])],
            'job': [request.form['job']],
            'marital': [request.form['marital']],
            'balance': [int(request.form['balance'])],
            'housing': [request.form['housing']],
            'duration': [int(request.form['duration'])]
        }
        df = pd.DataFrame(data)
        
        # L'IA rend son jugement instantanément
        prediction = model.predict(df)[0]
        probabilite = model.predict_proba(df)[0][1] * 100
        
        resultat = "yes" if prediction == 1 else "no"
        return jsonify({'prediction': resultat, 'prob': round(probabilite, 2)})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("=== SERVEUR IA DÉMARRÉ ===")
    print("Ouvrez votre navigateur web sur l'adresse : http://127.0.0.1:5000")
    app.run(debug=True)
