from django.shortcuts import render
import numpy as np
import pandas as pd
import os
from .views import model


def predict_form(request):
    context = {}
    if request.method == 'POST':
        if model is None:
            context['error'] = 'Model not trained yet. Please train the model first.'
            return render(request, 'performance/predict_form.html', context)
            
        try:
            hours_studied = float(request.POST.get('hours_studied', 0))
            previous_scores = float(request.POST.get('previous_scores', 0))
            extracurricular = 1 if request.POST.get('extracurricular') in ['on', 'true', '1', 'yes'] else 0
            sleep_hours = float(request.POST.get('sleep_hours', 0))
            sample_papers = float(request.POST.get('sample_papers', 0))

            # Validate input data
            if hours_studied < 0 or hours_studied > 24:
                context['error'] = 'Hours studied must be between 0 and 24 hours per day.'
                return render(request, 'performance/predict_form.html', context)
            
            if sleep_hours < 0 or sleep_hours > 24:
                context['error'] = 'Sleep hours must be between 0 and 24 hours per day.'
                return render(request, 'performance/predict_form.html', context)
            
            if hours_studied + sleep_hours > 24:
                context['error'] = 'Total hours studied and sleep hours cannot exceed 24 hours in a day.'
                return render(request, 'performance/predict_form.html', context)
            
            # Check for impossible scenarios
            if sleep_hours >= 24:
                context['error'] = 'It is not possible to sleep 24 hours and study. You need time to study to get marks!'
                return render(request, 'performance/predict_form.html', context)
            
            if hours_studied == 0 and previous_scores == 0 and sample_papers == 0:
                context['error'] = 'It is not possible to get marks without studying, having no previous knowledge, and practicing no papers!'
                return render(request, 'performance/predict_form.html', context)
            
            if hours_studied == 0 and previous_scores <= 10:
                context['error'] = 'It is not possible to get good marks without studying when you have very low previous scores!'
                return render(request, 'performance/predict_form.html', context)
            
            # Check for unrealistic extreme cases
            if hours_studied >= 20 and sleep_hours <= 2:
                context['error'] = 'This combination is unrealistic. Studying 20+ hours with minimal sleep is not sustainable or healthy.'
                return render(request, 'performance/predict_form.html', context)
            
            if sleep_hours == 0 and hours_studied > 16:
                context['error'] = 'This combination is unrealistic. No sleep with extensive study hours is not possible.'
                return render(request, 'performance/predict_form.html', context)
            
            if sleep_hours <= 1 and hours_studied >= 18:
                context['error'] = 'Studying 18+ hours with almost no sleep is physically impossible and dangerous!'
                return render(request, 'performance/predict_form.html', context)
            
            if previous_scores < 0 or previous_scores > 100:
                context['error'] = 'Previous scores must be between 0 and 100.'
                return render(request, 'performance/predict_form.html', context)
            
            if sample_papers < 0:
                context['error'] = 'Sample papers practiced cannot be negative.'
                return render(request, 'performance/predict_form.html', context)

            features_df = pd.DataFrame([[hours_studied,
                                       previous_scores,
                                       extracurricular,
                                       sleep_hours,
                                       sample_papers]], 
                                     columns=['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 'Sleep Hours', 'Sample Question Papers Practiced'])

            prediction = model.predict(features_df)[0]
            context['predicted_performance_index'] = round(float(prediction), 2)
            context['form_values'] = {
                'hours_studied': hours_studied,
                'previous_scores': previous_scores,
                'extracurricular': bool(extracurricular),
                'sleep_hours': sleep_hours,
                'sample_papers': sample_papers,
            }
        except ValueError:
            context['error'] = 'Please enter valid numeric values for all fields.'
        except Exception as e:
            context['error'] = f'Unable to compute prediction. Please check your inputs. Error: {str(e)}'
    return render(request, 'performance/predict_form.html', context)
