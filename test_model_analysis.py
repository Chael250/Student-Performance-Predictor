import pandas as pd
import numpy as np
import joblib
import os

# Load the model
model_path = 'performance/model.pkl'
if not os.path.exists(model_path):
    print("Model not found. Please train the model first.")
    exit()

model = joblib.load(model_path)

print("=" * 80)
print("STUDENT PERFORMANCE MODEL ANALYSIS")
print("=" * 80)

# Test Case 1: Edge Cases
print("\n1. EDGE CASES TESTING")
print("-" * 80)

edge_cases = [
    # [Hours Studied, Previous Scores, Extracurricular, Sleep Hours, Sample Papers]
    ("Perfect student", [10, 90, 1, 8, 5]),
    ("No effort at all", [0, 0, 0, 12, 0]),
    ("High effort, no sleep", [12, 80, 1, 0, 5]),
    ("No study, high previous", [0, 95, 0, 8, 0]),
    ("Moderate everything", [5, 60, 0, 7, 3]),
    ("All sleep, no study", [0, 50, 0, 24, 0]),
    ("Extreme study hours", [20, 70, 1, 4, 6]),
    ("Low sleep, low study", [2, 40, 0, 3, 1]),
]

for name, features in edge_cases:
    df = pd.DataFrame([features], columns=['Hours Studied', 'Previous Scores', 
                                           'Extracurricular Activities', 'Sleep Hours', 
                                           'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"{name:25} -> Prediction: {pred:.2f}")

# Test Case 2: Sleep Impact Analysis
print("\n\n2. SLEEP HOURS IMPACT (Fixed: 6 hrs study, 70 prev score, 3 papers)")
print("-" * 80)

for sleep in [0, 2, 4, 6, 8, 10, 12]:
    df = pd.DataFrame([[6, 70, 0, sleep, 3]], 
                     columns=['Hours Studied', 'Previous Scores', 
                             'Extracurricular Activities', 'Sleep Hours', 
                             'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"Sleep: {sleep:2d} hours -> Prediction: {pred:.2f}")

# Test Case 3: Study Hours Impact
print("\n\n3. STUDY HOURS IMPACT (Fixed: 7 hrs sleep, 60 prev score, 2 papers)")
print("-" * 80)

for study in [0, 2, 4, 6, 8, 10, 12]:
    df = pd.DataFrame([[study, 60, 0, 7, 2]], 
                     columns=['Hours Studied', 'Previous Scores', 
                             'Extracurricular Activities', 'Sleep Hours', 
                             'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"Study: {study:2d} hours -> Prediction: {pred:.2f}")

# Test Case 4: Previous Score Impact
print("\n\n4. PREVIOUS SCORE IMPACT (Fixed: 5 hrs study, 7 hrs sleep, 3 papers)")
print("-" * 80)

for prev_score in [0, 20, 40, 60, 80, 100]:
    df = pd.DataFrame([[5, prev_score, 0, 7, 3]], 
                     columns=['Hours Studied', 'Previous Scores', 
                             'Extracurricular Activities', 'Sleep Hours', 
                             'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"Previous Score: {prev_score:3d} -> Prediction: {pred:.2f}")

# Test Case 5: Sample Papers Impact
print("\n\n5. SAMPLE PAPERS IMPACT (Fixed: 6 hrs study, 7 hrs sleep, 65 prev score)")
print("-" * 80)

for papers in [0, 1, 2, 3, 5, 7, 10]:
    df = pd.DataFrame([[6, 65, 0, 7, papers]], 
                     columns=['Hours Studied', 'Previous Scores', 
                             'Extracurricular Activities', 'Sleep Hours', 
                             'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"Sample Papers: {papers:2d} -> Prediction: {pred:.2f}")

# Test Case 6: Extracurricular Impact
print("\n\n6. EXTRACURRICULAR ACTIVITIES IMPACT (Fixed: 6 hrs study, 7 hrs sleep, 60 prev, 3 papers)")
print("-" * 80)

for extra in [0, 1]:
    df = pd.DataFrame([[6, 60, extra, 7, 3]], 
                     columns=['Hours Studied', 'Previous Scores', 
                             'Extracurricular Activities', 'Sleep Hours', 
                             'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    status = "Yes" if extra else "No"
    print(f"Extracurricular: {status:3} -> Prediction: {pred:.2f}")

# Test Case 7: Realistic Scenarios
print("\n\n7. REALISTIC STUDENT SCENARIOS")
print("-" * 80)

scenarios = [
    ("Struggling student", [2, 35, 0, 6, 1]),
    ("Average student", [5, 60, 0, 7, 3]),
    ("Good student", [7, 75, 1, 7, 4]),
    ("Excellent student", [9, 90, 1, 8, 6]),
    ("Overworked student", [11, 70, 1, 5, 5]),
    ("Lazy but smart", [3, 85, 0, 9, 1]),
]

for name, features in scenarios:
    df = pd.DataFrame([features], columns=['Hours Studied', 'Previous Scores', 
                                           'Extracurricular Activities', 'Sleep Hours', 
                                           'Sample Question Papers Practiced'])
    pred = model.predict(df)[0]
    print(f"{name:25} -> Prediction: {pred:.2f}")

# Test Case 8: Consistency Check
print("\n\n8. CONSISTENCY CHECK (Same input multiple times)")
print("-" * 80)

test_input = [[6, 70, 1, 7, 3]]
df = pd.DataFrame(test_input, columns=['Hours Studied', 'Previous Scores', 
                                       'Extracurricular Activities', 'Sleep Hours', 
                                       'Sample Question Papers Practiced'])

predictions = []
for i in range(5):
    pred = model.predict(df)[0]
    predictions.append(pred)
    print(f"Run {i+1}: {pred:.2f}")

print(f"\nConsistency: {'PASS' if len(set(predictions)) == 1 else 'FAIL - predictions vary!'}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
