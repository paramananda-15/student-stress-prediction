# Student Stress & Burnout Prediction

This project uses machine learning to predict student stress levels based on self-reported lifestyle and academic factors. It analyzes survey data to identify key contributors to stress, aiming to build a model that can help institutions proactively manage student mental well-being.

## 🚀 How to Run

1.  **Clone the repository:**
    ```bash
    git clone [your-repo-url]
    cd [your-repo-name]
    ```

2.  **Install dependencies:**
    (It's highly recommended to use a virtual environment)
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the analysis:**
    ```bash
    python predict_stress.py
    ```
    This will run the full pipeline, print the results to your terminal, and save three images:
    * `stress_correlation_heatmap.png`
    * `confusion_matrix.png`
    * `feature_importance.png`

## 📊 Key Findings

* **Model:** `RandomForestClassifier`
* **Accuracy:** **[Your Accuracy Here]%** *(e.g., 94.50%)*

### Key Contributors to Stress

The model identified the following factors as the most important for predicting a student's stress level:

![Feature Importance Plot](feature_importance.png)