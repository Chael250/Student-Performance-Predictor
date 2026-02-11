from django.shortcuts import render

# Create your views here.
import joblib
import numpy as np
import os
from rest_framework.decorators import api_view
from rest_framework.response import Response


# Load model only if it exists
model = None
model_path = 'performance/model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)

@api_view(['POST'])
def predict_performance(request):
    if model is None:
        return Response({
            'error': 'Model not trained yet. Please train the model first.'
        }, status=400)
    
    data = request.data
    
    # Validate input data
    try:
        hours_studied = float(data['hours_studied'])
        sleep_hours = float(data['sleep_hours'])
        previous_scores = float(data['previous_scores'])
        sample_papers = float(data['sample_papers'])
    except (ValueError, KeyError) as e:
        return Response({
            'error': 'Invalid input data. Please provide valid numeric values.'
        }, status=400)
    
    # Check for unrealistic values
    if hours_studied < 0 or hours_studied > 24:
        return Response({
            'error': 'Hours studied must be between 0 and 24 hours per day.'
        }, status=400)
    
    if sleep_hours < 0 or sleep_hours > 24:
        return Response({
            'error': 'Sleep hours must be between 0 and 24 hours per day.'
        }, status=400)
    
    if hours_studied + sleep_hours > 24:
        return Response({
            'error': 'Total hours studied and sleep hours cannot exceed 24 hours in a day.'
        }, status=400)
    
    # Check for impossible scenarios
    if sleep_hours >= 24:
        return Response({
            'error': 'It is not possible to sleep 24 hours and study. You need time to study to get marks!'
        }, status=400)
    
    if hours_studied == 0 and previous_scores == 0 and sample_papers == 0:
        return Response({
            'error': 'It is not possible to get marks without studying, having no previous knowledge, and practicing no papers!'
        }, status=400)
    
    if hours_studied == 0 and previous_scores <= 10:
        return Response({
            'error': 'It is not possible to get good marks without studying when you have very low previous scores!'
        }, status=400)
    
    # Check for unrealistic extreme cases
    if hours_studied >= 20 and sleep_hours <= 2:
        return Response({
            'error': 'This combination is unrealistic. Studying 20+ hours with minimal sleep is not sustainable or healthy.'
        }, status=400)
    
    if sleep_hours == 0 and hours_studied > 16:
        return Response({
            'error': 'This combination is unrealistic. No sleep with extensive study hours is not possible.'
        }, status=400)
    
    if sleep_hours <= 1 and hours_studied >= 18:
        return Response({
            'error': 'Studying 18+ hours with almost no sleep is physically impossible and dangerous!'
        }, status=400)
    
    if previous_scores < 0 or previous_scores > 100:
        return Response({
            'error': 'Previous scores must be between 0 and 100.'
        }, status=400)
    
    if sample_papers < 0:
        return Response({
            'error': 'Sample papers practiced cannot be negative.'
        }, status=400)
    
    import pandas as pd
    features_df = pd.DataFrame([[
        hours_studied,
        previous_scores,
        1 if data['extracurricular'] else 0,
        sleep_hours,
        sample_papers,
    ]], columns=['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 'Sleep Hours', 'Sample Question Papers Practiced'])
    
    prediction = model.predict(features_df)[0]
    return Response({
        'predicted_performance_index': round(float(prediction), 2)
    })