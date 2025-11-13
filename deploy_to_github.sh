#!/bin/bash

# Configure git
git config --global user.email "your-email@example.com"
git config --global user.name "Your Name"

# Clone your repository
git clone https://github.com/yourusername/diabetes-prediction-app.git

# Copy files to repository
cp app.py requirements.txt diabetes_model_artifacts.joblib best_model.pkl scaler.pkl feature_names.txt diabetes-prediction-app/

# Commit and push
cd diabetes-prediction-app
git add .
git commit -m "Deploy improved diabetes prediction model"
git push
