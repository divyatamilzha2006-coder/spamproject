
import pandas as pd
import numpy as np
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')
nltk.download('punkt')
from nltk.corpus import stopwords
import re
  
print("Loading dataset...")
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
print(f"Dataset loaded! Total emails: {len(df)}")
print(df['label'].value_counts())


print("\nCleaning text...")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

df['cleaned'] = df['message'].apply(clean_text)
print("Text cleaning done!")


df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
print("\nExtracting features using TF-IDF...")
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['cleaned']).toarray()
y = df['label_num']
print(f"Features extracted! Shape: {X.shape}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

print("\n Training Models...")


nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc  = accuracy_score(y_test, nb_pred)
print(f"Naive Bayes Accuracy     : {nb_acc*100:.2f}%")


lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"Logistic Regression Accuracy: {lr_acc*100:.2f}%")

svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"SVM Accuracy             : {svm_acc*100:.2f}%")


accuracies = {
    'Naive Bayes'        : nb_acc,
    'Logistic Regression': lr_acc,
    'SVM'                : svm_acc
}
best_model_name = max(accuracies, key=accuracies.get)
print(f"\n Best Model: {best_model_name} ({accuracies[best_model_name]*100:.2f}%)")


print("\n Classification Report (Best Model):")
if best_model_name == 'Naive Bayes':
    print(classification_report(y_test, nb_pred, target_names=['Ham', 'Spam']))
elif best_model_name == 'Logistic Regression':
    print(classification_report(y_test, lr_pred, target_names=['Ham', 'Spam']))
else:
    print(classification_report(y_test, svm_pred, target_names=['Ham', 'Spam']))


print("\nGenerating visualizations...")


plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
df['label'].value_counts().plot(kind='bar', color=['#2ECC71', '#E74C3C'])
plt.title('Spam vs Ham Count')
plt.xlabel('Label')
plt.ylabel('Count')
plt.xticks(rotation=0)


plt.subplot(1, 3, 2)
models = list(accuracies.keys())
accs   = [v*100 for v in accuracies.values()]
plt.bar(models, accs, color=['#3498DB', '#F5A623', '#9B59B6'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim([90, 100])
plt.xticks(rotation=15)


plt.subplot(1, 3, 3)
if best_model_name == 'Naive Bayes':
    cm = confusion_matrix(y_test, nb_pred)
elif best_model_name == 'Logistic Regression':
    cm = confusion_matrix(y_test, lr_pred)
else:
    cm = confusion_matrix(y_test, svm_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.tight_layout()
plt.savefig('spam_results.png')
plt.show()
print("Visualization saved as spam_results.png!")


print("\n Testing with sample emails...")

test_emails = [
    "Congratulations! You have won a free iPhone. Click here to claim now!",
    "Hey, are you coming to the meeting tomorrow at 3 PM?",
    "FREE OFFER! Get 50% discount on all products. Limited time only!",
    "Can you please send me the project report by evening?",
    "You have been selected for a cash prize of $1000. Call now!",
]

print("\n" + "="*60)
for email in test_emails:
    cleaned = clean_text(email)
    features = tfidf.transform([cleaned]).toarray()
    if best_model_name == 'Naive Bayes':
        pred = nb_model.predict(features)[0]
    elif best_model_name == 'Logistic Regression':
        pred = lr_model.predict(features)[0]
    else:
        pred = svm_model.predict(features)[0]
    
    result = "🚨 SPAM" if pred == 1 else "✅ HAM (Normal)"
    print(f"{result} | {email[:50]}...")
print("="*60)

print("\n Project Complete! 🎉")