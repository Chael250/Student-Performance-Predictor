import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier # Removed as moved to predictor
from sklearn.preprocessing import LabelEncoder
# from sklearn.pipeline import Pipeline # Unused
# from sklearn.base import BaseEstimator, TransformerMixin # Removed as moved to predictor
from performance.predictor import StudentPerformancePredictor

def train():
    # Create sample data if CSV doesn't exist
    try:
        df = pd.read_csv('StudentPerformance.csv')
    except FileNotFoundError:
        print("CSV file not found. Creating sample training data...")
        # Generate sample data for training
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'Hours Studied': np.random.randint(1, 12, n_samples),
            'Previous Scores': np.random.randint(30, 95, n_samples),
            'Extracurricular Activities': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
            'Sleep Hours': np.random.randint(0, 12, n_samples),  # Include 0 hours for extreme cases
            'Sample Question Papers Practiced': np.random.randint(0, 8, n_samples)
        }
        
        # Create a realistic performance index with extreme penalties
        performance_index = []
        for i in range(n_samples):
            # Base scoring
            base_score = data['Previous Scores'][i] * 0.4
            study_bonus = min(data['Hours Studied'][i] * 3, 15)
            extra_bonus = 5 if data['Extracurricular Activities'][i] == 'Yes' else 0
            practice_bonus = min(data['Sample Question Papers Practiced'][i] * 2, 10)
            
            # Sleep factor with extreme penalties
            sleep_hours = data['Sleep Hours'][i]
            if sleep_hours <= 1:
                sleep_factor = 0.1  # Extreme penalty for no sleep
            elif sleep_hours <= 3:
                sleep_factor = 0.3  # Severe penalty
            elif sleep_hours <= 4:
                sleep_factor = 0.5  # Moderate penalty
            elif sleep_hours <= 5:
                sleep_factor = 0.7  # Light penalty
            elif sleep_hours >= 6:
                sleep_factor = 1.0  # Normal performance
            else:
                sleep_factor = 0.9  # Too much sleep can also hurt
            
            score = (base_score + study_bonus + practice_bonus + extra_bonus) * sleep_factor
            score += np.random.normal(0, 8)  # Add realistic noise
            
            performance_index.append(max(5, min(100, score)))  # Minimum 5, max 100
        
        data['Performance Index'] = performance_index
        df = pd.DataFrame(data)
    
    # Encode categorical variables
    df['Extracurricular Activities'] = LabelEncoder().fit_transform(
        df['Extracurricular Activities']
    )
    
    X = df.drop('Performance Index', axis=1)
    y = df['Performance Index']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Use our custom classifier-regressor model
    model = StudentPerformancePredictor()
    model.fit(X_train, y_train)
    
    # Test the model
    predictions = model.predict(X_test)
    from sklearn.metrics import mean_squared_error, r2_score
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Model MSE: {mse:.3f}")
    print(f"Model R² score: {r2:.3f}")
    
    joblib.dump(model, 'performance/model.pkl')
    print("Classification-Regression model trained and saved to performance/model.pkl")

if __name__ == "__main__":
    train()