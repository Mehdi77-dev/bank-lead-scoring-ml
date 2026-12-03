# Bank Marketing Lead Scoring (Cost-Sensitive ML + Flask Dashboard)

A machine learning and web-scoring solution built on the **UCI Bank Marketing** dataset (`bank (1) (1).csv`) to predict whether a banking client will subscribe to a term deposit, using **cost-sensitive learning** (class weighting & threshold tuning without synthetic oversampling) and an interactive **Flask** scoring dashboard.

---

## 🎯 Objectives

- Predict client subscription propensity on imbalanced banking campaign data (~11% positive class).
- Avoid synthetic oversampling bias (SMOTE) by using `class_weight="balanced"` and precision-recall threshold tuning (`Modele_Cost_Sensitive.py`).
- Expose real-time lead scoring through a lightweight Flask web dashboard (`app.py`).

---

## ✨ Features

- **Cost-Sensitive Pipeline** (`Modele_Cost_Sensitive.py`): Stratified train/test split, `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), `RandomForestClassifier`, and Precision-Recall threshold optimization.
- **Model Export for Web** (`creer_modele_web.py`): Trains a balanced `LogisticRegression` pipeline on 6 key client features (`age`, `job`, `marital`, `balance`, `housing`, `duration`) and saves `modele_final.pkl`.
- **Flask Web Dashboard** (`app.py`, `templates/dashboard.html`, `static/style.css`): Interactive scoring form returning conversion prediction (`yes`/`no`) and probability percentage.
- **Notebooks & Documentation**: Exploratory analysis and modeling in `Projet_3_Modeles.ipynb`, `Projet_Maitre_Graphiques.ipynb`, plus architecture & training PDFs.

---

## 🛠️ Technologies & Tools

- **Language**: Python 3.9+
- **ML & Data**: `scikit-learn`, `pandas`, `numpy`, `joblib`, `matplotlib`, `seaborn`
- **Web Framework**: `Flask`, HTML5/CSS3, JavaScript
- **Notebooks**: Jupyter Notebook

---

## ⚙️ Installation & Execution

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Retrain the web scoring model**:
   ```bash
   python creer_modele_web.py
   ```

4. **Launch the Flask scoring dashboard**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser (or run `LANCER_IA_DASHBOARD.bat` on Windows).
