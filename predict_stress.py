import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys

def load_and_clean_data(file_path):
    """Loads the original CSV and renames columns."""
    print("Step 1: Loading and Cleaning Data...")
    
    # Define the new, simpler column names
    new_columns = [
        "sleep_quality", "headaches", "academic_performance",
        "study_load", "extracurricular_activities", "stress_level"
    ]
    
    try:
        df = pd.read_csv(file_path)
        # Overwrite the old column names with the new ones
        df.columns = new_columns
        print("Data loaded and cleaned successfully.\n")
        return df
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        sys.exit(1) # Stop the script if the data isn't found
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        sys.exit(1)

def run_exploratory_data_analysis(df, filename="stress_correlation_heatmap.png"):
    """Generates and saves a correlation heatmap to see initial relationships."""
    print("Step 2: Generating Correlation Heatmap...")
    
    # Calculate the correlation between all columns
    corr_matrix = df.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_matrix, 
        annot=True,     # Show the numbers in the squares
        fmt=".2f",      # Format to 2 decimal places
        cmap="coolwarm",  # Use a blue-to-red color map
        linewidths=.5
    )
    plt.title("Correlation Heatmap of Student Stress Factors", fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename) # Save the plot as an image file
    plt.clf() # Clear the plot figure for the next plot
    print(f"Saved '{filename}'\n")

def preprocess_and_split_data(df, features, target):
    """Splits data into train/test sets and scales features."""
    print("Step 3: Preprocessing Data for Modeling...")
    X = df[features]
    y = df[target]
    
    # Split the data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,      # 20% of data is for testing
        random_state=42,    # Ensures the split is the same every time
        stratify=y          # Ensures train/test sets have the same mix of stress levels
    )
    
    # Scale the features so they all have a similar range
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(X_train_scaled, y_train):
    """Trains a Random Forest Classifier."""
    print("Step 4: Training the Random Forest Model...")
    
    # Initialize the model with 100 "trees"
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train the model on the training data
    model.fit(X_train_scaled, y_train)
    
    print("Model training complete.\n")
    return model

def evaluate_model(model, X_test_scaled, y_test, target_names):
    """Evaluates the model's accuracy and saves a confusion matrix."""
    print("Step 5: Evaluating Model Performance...")
    
    # Make predictions on the unseen test data
    y_pred = model.predict(X_test_scaled)
    
    # Calculate the accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"--- Model Accuracy: {accuracy * 100:.2f}% ---")
    
    # Print a detailed report (precision, recall, f1-score)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Create and save a confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=target_names, 
        yticklabels=target_names
    )
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Stress Level')
    plt.ylabel('Actual Stress Level')
    plt.savefig("confusion_matrix.png") # Save the plot
    plt.clf() # Clear the plot
    print("Saved 'confusion_matrix.png'\n")

def analyze_feature_importance(model, features, filename="feature_importance.png"):
    """Finds the most important features and saves a plot."""
    print("Step 6: Identifying Key Contributors to Stress...")
    
    # Get the importance scores from the trained model
    importances = model.feature_importances_
    
    # Create a DataFrame to see the features and their scores
    feature_importance_df = pd.DataFrame({
        'feature': features,
        'importance': importances
    }).sort_values(by='importance', ascending=False) # Sort most important first
    
    print("\nKey Contributors (Feature Importances):")
    print(feature_importance_df)
    
    # Create and save a bar plot of the importances
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x='importance', 
        y='feature', 
        data=feature_importance_df, 
        palette='viridis'
    )
    plt.title('Feature Importance for Predicting Stress', fontsize=16)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(filename) # Save the plot
    print(f"\nSaved '{filename}'")

def main():
    """Main function to run the end-to-end pipeline."""
    
    # Define constants
    DATA_FILE = "Student Stress Factors (2).csv"
    FEATURES = [
        "sleep_quality", "headaches", "academic_performance",
        "study_load", "extracurricular_activities"
    ]
    TARGET = "stress_level"
    
    # Run the full pipeline
    df = load_and_clean_data(DATA_FILE)
    run_exploratory_data_analysis(df)
    
    # Get the names for the stress levels (e.g., "Level 1", "Level 2")
    target_names = [f"Level {i}" for i in sorted(df[TARGET].unique())]
    
    X_train, X_test, y_train, y_test, scaler = preprocess_and_split_data(df, FEATURES, TARGET)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, target_names)
    analyze_feature_importance(model, FEATURES)
    
    print("\n--- End-to-End Project Complete ---")

if __name__ == "__main__":
    main()