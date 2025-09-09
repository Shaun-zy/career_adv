import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle
import time

# 🎯 Intro animation
print("\n🎯 Career Advisor v1.2")
print("📊 Training the AI model to help you discover your best career path")
print("------------------------------------------------")
time.sleep(1)

# 📂 Load CSV
try:
    df = pd.read_csv("career_data.csv")
except FileNotFoundError:
    print("❌ Error: career_data.csv not found.")
    exit()

# ✅ Ensure required columns
required_cols = {"skill", "education", "interest", "career"}
if not required_cols.issubset(df.columns):
    print(f"❌ Error: CSV must have columns: {', '.join(required_cols)}")
    print(f"   Found columns: {', '.join(df.columns)}")
    exit()

# 🔤 Encode text labels
le_skill = LabelEncoder()
le_edu = LabelEncoder()
le_interest = LabelEncoder()
le_career = LabelEncoder()

df['skill'] = le_skill.fit_transform(df['skill'])
df['education'] = le_edu.fit_transform(df['education'])
df['interest'] = le_interest.fit_transform(df['interest'])
df['career'] = le_career.fit_transform(df['career'])

# 🧠 Train model
X = df[['skill', 'education', 'interest']]
y = df['career']

model = RandomForestClassifier()
model.fit(X, y)

# 💾 Save model and encoders
pickle.dump(model, open('career_model.pkl', 'wb'))
pickle.dump(le_skill, open('le_skill.pkl', 'wb'))
pickle.dump(le_edu, open('le_edu.pkl', 'wb'))
pickle.dump(le_interest, open('le_interest.pkl', 'wb'))
pickle.dump(le_career, open('le_career.pkl', 'wb'))

print("\n✅ Model training complete! Files saved:")
print("   - career_model.pkl")
print("   - le_skill.pkl")
print("   - le_edu.pkl")
print("   - le_interest.pkl")
print("   - le_career.pkl")