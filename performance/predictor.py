import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

class StudentPerformancePredictor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.regressors = {}
        self.performance_categories = ['Poor', 'Average', 'Good', 'Excellent']
        
    def fit(self, X, y):
        # Create performance categories
        y_categories = []
        for score in y:
            if score < 40:
                y_categories.append('Poor')
            elif score < 60:
                y_categories.append('Average')
            elif score < 80:
                y_categories.append('Good')
            else:
                y_categories.append('Excellent')
        
        # Train classifier
        self.classifier.fit(X, y_categories)
        
        # Train separate regressors for each category
        for category in self.performance_categories:
            mask = [cat == category for cat in y_categories]
            if sum(mask) > 0:  # Only train if we have samples
                X_cat = X[mask]
                y_cat = y[mask]
                regressor = RandomForestRegressor(n_estimators=100, random_state=42)
                regressor.fit(X_cat, y_cat)
                self.regressors[category] = regressor
        
        return self
    
    def predict(self, X):
        # First classify the performance category
        categories = self.classifier.predict(X)
        predictions = []
        
        for i, category in enumerate(categories):
            if category in self.regressors:
                # Use category-specific regressor (handle single row DataFrame vs Series)
                # The input X.iloc[i:i+1] is a DataFrame with 1 row
                pred = self.regressors[category].predict(X.iloc[i:i+1])[0]
            else:
                # Fallback to category midpoint
                if category == 'Poor':
                    pred = 25
                elif category == 'Average':
                    pred = 50
                elif category == 'Good':
                    pred = 70
                else:
                    pred = 90
            
            # Apply extreme penalties for unrealistic inputs
            sleep_hours = X.iloc[i, 3]  # Sleep hours is 4th column (index 3)
            if sleep_hours <= 1:
                pred = min(pred * 0.2, 15)  # Severe penalty for no sleep
            elif sleep_hours <= 3:
                pred = pred * 0.5  # Moderate penalty for very little sleep
            elif sleep_hours <= 4:
                pred = pred * 0.7  # Light penalty for insufficient sleep
                
            predictions.append(max(0, min(100, pred)))
        
        return np.array(predictions)
