import pickle
import pandas as pd
import json
import time
import os

# 🎯 Intro animation
print("\n🎯 Welcome to Career Advisor v1.2")
print("🔍 Helping you discover your best career path")
print("------------------------------------------------")
time.sleep(1)

# 📂 Load model + encoders
try:
    model = pickle.load(open('career_model.pkl', 'rb'))
    le_skill = pickle.load(open('le_skill.pkl', 'rb'))
    le_edu = pickle.load(open('le_edu.pkl', 'rb'))
    le_interest = pickle.load(open('le_interest.pkl', 'rb'))
    le_career = pickle.load(open('le_career.pkl', 'rb'))
except FileNotFoundError as e:
    print(f"❌ Missing file: {e.filename}")
    print("💡 Please run 'train.py' first.")
    exit()

# 📜 Load CSV for suggestions
try:
    df = pd.read_csv("career_data.csv")
except FileNotFoundError:
    print("⚠️ career_data.csv not found. Suggestions will be disabled.")
    df = None

# 💡 Suggestions helper
def show_suggestions(column_name):
    if df is not None and column_name in df.columns:
        values = sorted(df[column_name].unique())
        formatted = ", ".join(values)
        print(f"💡 Suggestions for {column_name}: {formatted}")

# 📝 Collect user input with suggestions
if input("Do you need suggestions for skills? (Y/N): ").strip().lower() == "y":
    show_suggestions("skill")
skill_in = input("🛠 Enter your primary skill: ")

if input("Do you need suggestions for education? (Y/N): ").strip().lower() == "y":
    show_suggestions("education")
edu_in = input("🎓 Enter your highest education: ")

if input("Do you need suggestions for interests? (Y/N): ").strip().lower() == "y":
    show_suggestions("interest")
interest_in = input("💡 Enter your main interest: ")

# 🔄 Encode input with graceful fallback
try:
    skill_enc = le_skill.transform([skill_in])[0]
except ValueError:
    print(f"⚠️ '{skill_in}' not found in training data. Using default encoding.")
    skill_enc = 0

try:
    edu_enc = le_edu.transform([edu_in])[0]
except ValueError:
    print(f"⚠️ '{edu_in}' not found in training data. Using default encoding.")
    edu_enc = 0

try:
    interest_enc = le_interest.transform([interest_in])[0]
except ValueError:
    print(f"⚠️ '{interest_in}' not found in training data. Using default encoding.")
    interest_enc = 0

# 🧠 Predict career
prediction = model.predict([[skill_enc, edu_enc, interest_enc]])[0]
career_name = le_career.inverse_transform([prediction])[0]

print(f"\n💼 Suggested Career Path: {career_name}")

# 📚 Fun fact lookup
if os.path.exists("career_facts.json"):
    with open("career_facts.json", "r") as f:
        career_facts = json.load(f)
    if career_name in career_facts:
        import random
        fact = random.choice(career_facts[career_name])
        print(f"📌 Fun Fact: {fact}")