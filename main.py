import os
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
import joblib
from datetime import datetime

def load_data():
    """Load and prepare test data for prediction"""
    test_df = pd.read_csv('data/raw/test.csv')
    return test_df

def preprocess_data(test_df, preprocessor_path='models/preprocessor.joblib'):
    """Preprocess test data using saved preprocessor"""
    # Load preprocessor
    preprocessor = joblib.load(preprocessor_path)
    
    # Apply feature engineering (simplified version)
    test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1
    test_df['IsAlone'] = (test_df['FamilySize'] == 1).astype(int)
    
    # Extract title from Name
    import re
    def extract_title(name):
        if pd.isna(name):
            return 'Unknown'
        title_search = re.search(' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return "Unknown"
    
    test_df['Title'] = test_df['Name'].apply(extract_title)
    
    # Keep only features used in training
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                'FamilySize', 'IsAlone', 'Title']
    test_features = test_df[features].copy()
    
    # Fill missing values
    test_features['Age'] = test_features['Age'].fillna(test_features['Age'].median())
    test_features['Fare'] = test_features['Fare'].fillna(test_features['Fare'].median())
    test_features['Embarked'] = test_features['Embarked'].fillna(test_features['Embarked'].mode()[0])
    
    # Transform features
    X_test_processed = preprocessor.transform(test_features)
    
    return X_test_processed, test_df['PassengerId']

def make_predictions(model_path='models/best_model.joblib'):
    """Make predictions on test data"""
    # Load data
    test_df = load_data()
    
    # Preprocess data
    X_test_processed, passenger_ids = preprocess_data(test_df)
    
    # Load model
    model = joblib.load(model_path)
    
    # Make predictions
    predictions = model.predict(X_test_processed)
    
    # Create submission DataFrame
    submission = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': predictions
    })
    
    return submission

def save_submission(submission, output_dir='submissions'):
    """Save submission file with timestamp"""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Add timestamp to filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'submission_{timestamp}.csv'
    filepath = os.path.join(output_dir, filename)
    
    # Save submission
    submission.to_csv(filepath, index=False)
    print(f"Submission saved to {filepath}")
    
    return filepath

def main():
    """Main function to run the prediction pipeline"""
    parser = argparse.ArgumentParser(description='Titanic Survival Prediction')
    parser.add_argument('--model', type=str, default='models/best_model.joblib',
                      help='Path to the trained model')
    parser.add_argument('--output', type=str, default='submissions',
                      help='Output directory for submission file')
    args = parser.parse_args()
    
    print("Starting prediction pipeline...")
    
    try:
        # Make predictions
        submission = make_predictions(args.model)
        
        # Save submission
        save_submission(submission, args.output)
        
        print("Prediction pipeline completed successfully!")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    main()