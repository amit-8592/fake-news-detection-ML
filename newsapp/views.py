from django.shortcuts import render
from django.http import JsonResponse
import pickle

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def index(request):
    return render(request, 'index.html')

def predict(request):
    if request.method == "POST":
        news_text = request.POST.get('news_text', '')

        if news_text.strip() == "":
            return JsonResponse({'error': 'No text provided'}, status=400)

        # Transform input
        input_vector = vectorizer.transform([news_text])
        prediction = model.predict(input_vector)[0]

        return JsonResponse({'prediction': 'Real' if prediction == 'REAL' else 'Fake'})
    
    return JsonResponse({'error': 'Invalid request method'}, status=405)
