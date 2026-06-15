#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

# Suppress NLTK download and runtime warnings
warnings.filterwarnings("ignore")

# --- NLTK Setup ---
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)

ENGLISH_STOP_WORDS = set(stopwords.words('english'))

# --- 1. DATA SETUP & PIPELINE FUNCTIONS ---

def create_mock_data():
    """Generates a DataFrame simulating resume screening data."""
    data = {
        'Resume_ID': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        'Resume_Text': [
           "Senior Python Developer with 5+ years experience in Python, AWS, and SQL. Handled large datasets, familiar with Agile.",
           "Marketing manager focused on social media. No technical skills listed, but familiar with general Python trends.",
           "Experienced in Javascript and React. Familiar with agile methodologies and teamwork, but lacks cloud skills.",
           "A specialist in data science, using Python and advanced statistical analysis techniques, strong SQL.",
           "Database administrator; primary focus is SQL performance tuning and scaling. No cloud experience.",
           "Full Stack Engineer: React, Node.js, and MongoDB. Strong communication skills. Needs training in cloud.",
           "Data Analyst expert in SQL and data visualization using Tableau and Power BI. Excellent communication.",
           "Junior developer, proficient in Java, learning Python on the side. Needs more professional experience.",
           "Chief Technology Officer with extensive experience in AWS infrastructure and team leadership.",
           "Recent graduate with coursework in Python, but no professional experience yet. Loves data science.",
           "Highly skilled in AWS DevOps and infrastructure as code (IaC). Strong Python scripting background.",
           "Project manager with PMP certification. Focused on budgets and timelines, not technical implementation.",
           "Entry-level role, knowledge of SQL basics and beginner Python programming.",
           "Senior engineer focusing on C++ and embedded systems. No modern web or data skills.",
           "Data scientist with expertise in machine learning, PyTorch, and cloud platforms like AWS and Azure.",
           "Software engineer skilled in C#, .NET, and legacy Windows environments.",
           "Cloud architect specialized in Azure and security protocols, proficient in Python scripting.",
           "Recent bootcamp graduate with a focus on data science tools, including Scikit-learn and Pandas.",
           "Sales representative with five years of successful B2B selling history.",
           "Expert Python engineer, focused on high-performance computing and scaling data pipelines on AWS.",
        ],
        'Target_Label': [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1] # 1=Qualified, 0=Not Qualified
       }
    df = pd.DataFrame(data)
    return df

def clean_text(text: str) -> str:
    """Performs lowercasing, punctuation removal, and stop word removal."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    cleaned_tokens = [word for word in tokens if word not in ENGLISH_STOP_WORDS]
    return " ".join(cleaned_tokens)

def vectorize_resumes(df: pd.DataFrame, text_column: str):
    """Applies TF-IDF vectorization and returns features and the fitted vectorizer."""
    tfidf_vectorizer = TfidfVectorizer(max_df=0.8, min_df=2)
    tfidf_matrix = tfidf_vectorizer.fit_transform(df[text_column])
    X_features = tfidf_matrix.toarray()
    return X_features, tfidf_vectorizer

# --- 2. EVALUATION FUNCTION ---

def evaluate_model(model, X_test, y_test):
    """Calculates and prints model performance metrics."""
    y_pred = model.predict(X_test)
    
    print("\n[Model Performance Metrics]")
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:")
    # target_names are useful for clear output
    print(classification_report(y_test, y_pred, target_names=['Not Qualified (0)', 'Qualified (1)']))
    
    print("\nConfusion Matrix:")
    # Confusion Matrix: Rows=True Labels, Columns=Predicted Labels
    print(confusion_matrix(y_test, y_pred))
    print(" (Row 0: True 0s, Row 1: True 1s)")
    print("-" * 60)

# --- 3. MAIN EXECUTION ---

if __name__ == '__main__':
    # Prepare Data
    df = create_mock_data()
    df['Resume_Text_Cleaned'] = df['Resume_Text'].apply(clean_text)
    X_features, vectorizer = vectorize_resumes(df, 'Resume_Text_Cleaned')
    y_labels = df['Target_Label'].values
    
    # Split Data (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
       X_features, y_labels, test_size=0.2, random_state=42
    )
    
    # --- BASELINE MODEL TRAINING ---
    print("--- 1. Training Baseline Logistic Regression Model ---")
    baseline_model = LogisticRegression(solver='liblinear', random_state=42)
    baseline_model.fit(X_train, y_train)
    
    # --- BASELINE MODEL EVALUATION ---
    print("\n--- 2. Baseline Model Evaluation on Test Set ---")
    evaluate_model(baseline_model, X_test, y_test)
    
    # --- MODEL IMPROVEMENT VIA HYPERPARAMETER TUNING ---
    print("--- 3. Improving Model with GridSearchCV ---")
    
    # Define the parameter grid for regularization strength C
    param_grid = {'C': [0.01, 0.1, 1, 10, 100]} # Testing various C values
    
    grid_search = GridSearchCV(
       estimator=LogisticRegression(solver='liblinear', random_state=42),
       param_grid=param_grid,
       scoring='accuracy', # Optimize for general accuracy
       cv=3,               # Use 3-fold cross-validation
       verbose=1
    )
    
    # Fit the grid search on the training data
    grid_search.fit(X_train, y_train)
    
    # Select the best model found by the search
    best_model = grid_search.best_estimator_
    print(f"\nBest Hyperparameters Found: {grid_search.best_params_}")
    print(f"Best CV Score (during tuning): {grid_search.best_score_:.4f}")
    
    # --- FINAL BEST MODEL EVALUATION ---
    print("\n--- 4. Final Best Model Evaluation on Test Set ---")
    evaluate_model(best_model, X_test, y_test)
    
    # --- 5. Prediction Demonstration with Best Model (Same as before) ---
    print("--- 5. Prediction Demonstration with Best Model ---")
    new_resume = "Expert in Python, Machine Learning, and Cloud Platforms. Needs to learn SQL."
    cleaned_new_resume = clean_text(new_resume)
    new_resume_vector = vectorizer.transform([cleaned_new_resume])
    prediction_proba = best_model.predict_proba(new_resume_vector)[0]
    
    classification_result = "Qualified" if np.argmax(prediction_proba) == 1 else "NOT Qualified"
    print(f"New Resume: '{new_resume}'")
    print(f"Probability of Qualified (1): {prediction_proba[1]:.4f}")
    print(f"Final Model Decision: {classification_result}")


# In[7]:


import joblib
joblib.dump(best_model, 'best_logistic_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')


# In[ ]:


import streamlit as st

try: 
    model = joblib.load('best_logistic_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    st.sidebar.success("Model Artifacts Loaded Successfully")
except FileNotFoundError:
    st.sidebar.error("Model artifacts (best_logistic_model.pkl and tfidf_vectorizer.pkl) not found. Please run the previous script first.")
    st.stop()

st.title("AI Resume Screener for HR Teams")
st.markdown("Paste a candidate's resume text below to recieve an automated qualification score.")

resume_text = st.text_area("Paste Resume Text Here:", height=300)

if st.button("Score Resume"):
    if resume_text: 
        cleaned_text = clean_text(resume_text)
        new_resume_vector = vectorizer.transform([cleaned_text])
        prediction_proba = model.predict_proba(new_resume_vector)[0]
        qualified_prob = prediction_proba[1]
        qualification_threshold = 0.50

        if qualified_prob >= qualification_threshold:
            st.success(f"**Verdict: QUALIFIED**")
            st.markdown(f"**Confidence Score:** {qualified_prob * 100:.2f}% (Above {qualification_threshold*100:.0f}% Threshold)")
        else: 
            st.error(f"**Verdict: NOT Qualified**")
            st.markdown(f"**Confidence Score:** {qualified_prob * 100:.2f}% (Below {qualification_threshold*100:.0f}% Threshold)")

        st.info("The screening highlights keywords learned from past data.")
    else: 
        st.warning("Please paste some resume text to begin screening.")

#Instructions to the user
st.sidebar.header("How to Run This App")
st.sidebar.markdown(
    """
    1. **Ensure previous steps are run** to create the .pkl files
    2. **Save this script** with the .py file extension
    3. **Run from terminal:** `streamlit run app.py`
    """
)

