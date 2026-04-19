"""
Resume Screening & Ranking System
Built for Future Interns - ML Task 3 (2026)
Run: python resume_screener.py
"""
import re
import os
import pandas as pd
import spacy
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Setup NLTK
nltk.download('stopwords', quiet=True)
nlp = spacy.load("en_core_web_sm")

# ========================
# CONFIGURATION
# ========================
STOPWORDS_EXTRA = {'email', 'phone', 'experience', 'education', 'skills', 'responsibilities', 'required', 'preferred'}
STOP_WORDS = set(stopwords.words('english')) | STOPWORDS_EXTRA

SKILLS_DB = {
    'python', 'java', 'javascript', 'sql', 'r', 'scala', 'c++', 'c#',
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'xgboost', 'lightgbm',
    'spacy', 'nltk', 'transformers', 'bert', 'huggingface',
    'pandas', 'numpy', 'matplotlib', 'seaborn', 'tableau', 'powerbi',
    'aws', 'gcp', 'azure', 'docker', 'kubernetes', 'git', 'ci/cd', 'jenkins',
    'machine learning', 'deep learning', 'nlp', 'computer vision', 'mlops',
    'statistical analysis', 'a/b testing', 'data visualization', 'rest apis'
}

# ========================
# PREPROCESSING
# ========================
def clean_text(text: str) -> str:
    """Remove noise & normalize text"""
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'\S+@\S+', '', text)               # emails
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)  # phones
    text = re.sub(r'http\S+|www\S+', '', text)        # URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)          # special chars
    return ' '.join(text.split())                     # normalize spaces

# ========================
# SKILL EXTRACTION
# ========================
def extract_skills(text: str) -> list:
    """Match known skills using keyword + phrase logic"""
    cleaned = clean_text(text)
    found = set()
    words = set(re.findall(r'\b[a-z\-/\.]+\b', cleaned))
    found.update(words & SKILLS_DB)
    
    phrases = ['machine learning', 'deep learning', 'computer vision', 
               'statistical analysis', 'data visualization', 'artificial intelligence', 'rest apis']
    for p in phrases:
        if p in cleaned: found.add(p)
    return sorted(list(found))

# ========================
# SCORING ENGINE
# ========================
def score_resume(resume_text: str, job_text: str, skills_w=0.7, text_w=0.3):
    """Calculate composite match score + skill gaps"""
    clean_r, clean_j = clean_text(resume_text), clean_text(job_text)
    r_skills, j_skills = extract_skills(resume_text), extract_skills(job_text)
    
    # Skill overlap (Jaccard)
    skill_score = len(set(r_skills) & set(j_skills)) / max(len(set(j_skills)), 1)
    
    # Text similarity (TF-IDF)
    try:
        vec = TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_features=500)
        tfidf = vec.fit_transform([clean_r, clean_j])
        text_score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except:
        text_score = 0.0
        
    final = skills_w * skill_score + text_w * text_score
    
    return {
        'final_score': round(final, 3),
        'matched_skills': '; '.join(sorted(list(set(r_skills) & set(j_skills)))),
        'missing_skills': '; '.join(sorted(list(set(j_skills) - set(r_skills)))),
        'extra_skills': '; '.join(sorted(list(set(r_skills) - set(j_skills))))
    }

# ========================
# DATA LOADING
# ========================
def load_sample_data():
    """Fallback sample data for instant testing"""
    resumes = pd.DataFrame([
        {"id": "C001", "name": "Alice", "text": "Python, SQL, Machine Learning, Scikit-learn, Pandas. Built ML models for churn prediction. NLP sentiment analysis with spaCy."},
        {"id": "C002", "name": "Bob",   "text": "Java, JavaScript, React, Docker, AWS, Git, REST APIs. Developed microservices, deployed on cloud."},
        {"id": "C003", "name": "Carol", "text": "Python, PyTorch, TensorFlow, Machine Learning, Deep Learning, NLP, MLOps, Docker, SQL, Transformers."},
        {"id": "C004", "name": "David", "text": "SQL, Excel, Tableau, Python, Pandas, Statistics, A/B Testing, PowerBI. Dashboard creation, automated reporting."},
    ])
    job_desc = "Machine Learning Engineer Role. REQUIRED: Python, PyTorch or TensorFlow, Machine Learning, MLOps, Docker, SQL. PREFERRED: NLP, transformer models, CI/CD, cloud deployment."
    return resumes, job_desc

# ========================
# MAIN EXECUTION
# ========================
def main():
    print("🎯 Resume Screening System - Starting...\n")
    
    # 🔁 Set to True if you downloaded the Kaggle CSV into data/Resume.csv
    USE_REAL_DATA = False
    
    if USE_REAL_DATA:
        csv_path = "data/Resume.csv"
        if os.path.exists(csv_path):
            resumes_df = pd.read_csv(csv_path)
            resumes_df = resumes_df.rename(columns={'Resume': 'text', 'Category': 'category'})
            resumes_df['id'] = [f"C{i:03d}" for i in range(1, len(resumes_df)+1)]
            resumes_df['name'] = resumes_df['category']
            job_desc = "Data Scientist/ML Engineer. REQUIRED: Python, Machine Learning, Data Analysis, SQL, NLP. PREFERRED: Deep Learning, MLOps, Cloud."
        else:
            print("⚠️ CSV not found. Falling back to sample data.")
            resumes_df, job_desc = load_sample_data()
    else:
        resumes_df, job_desc = load_sample_data()
        
    print(f"📄 Processing {len(resumes_df)} resumes...\n")
    
    results = []
    for _, row in resumes_df.iterrows():
        score = score_resume(str(row['text']), job_desc)
        results.append({"id": row['id'], "name": str(row.get('name', 'Candidate')), **score})
        
    ranked = pd.DataFrame(results).sort_values('final_score', ascending=False).reset_index(drop=True)
    ranked['rank'] = ranked.index + 1
    
    # Display top 5
    print("="*70)
    print("📋 TOP CANDIDATE RANKINGS")
    print("="*70)
    for _, r in ranked.head(5).iterrows():
        rec = "✅ STRONG MATCH" if r['final_score'] >= 0.6 else "🤔 POTENTIAL" if r['final_score'] >= 0.4 else "❌ WEAK"
        print(f"#{r['rank']} {r['name']} | Score: {r['final_score']:.1%} | {rec}")
        print(f"   ✅ Matched: {r['matched_skills']}")
        if r['missing_skills']:
            print(f"   ⚠️ Missing: {r['missing_skills']}")
        print()
        
    # Export
    os.makedirs("results", exist_ok=True)
    out_path = "results/screening_results.csv"
    ranked.to_csv(out_path, index=False)
    print(f"💾 Full results saved to: {out_path}")
    print("🎉 System complete! Ready for GitHub submission.")

if __name__ == "__main__":
    main()