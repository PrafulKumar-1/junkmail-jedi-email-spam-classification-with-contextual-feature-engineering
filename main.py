import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK resources (only needed once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Data Generation (Synthetic)
data = {
    'email_id': range(1, 16),
    'sender': ['A', 'B', 'C', 'A', 'B', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M'],
    'recipient': ['X', 'Y', 'Z', 'Y', 'Z', 'X', 'Y', 'Z', 'X', 'Y', 'Z', 'X', 'Y', 'Z', 'X'],
    'subject': ['Important Info', 'Meeting Reminder', 'Claim Your Prize', 'Urgent Update', 'New Offer',
                'Account Alert', 'Product Launch', 'Weekly Newsletter', 'Special Discount', 'Job Opportunity',
                'Free Gift', 'Limited Time Offer', 'Exclusive Deal', 'Last Chance', 'Congratulations!'],
    'body': [
        'Please find the attached document with important information.',
        'This is a reminder about our upcoming meeting next week.',
        'You have won a prize! Click here to claim it now.',
        'Urgent update regarding your account. Please log in immediately.',
        'Check out our new offer! Limited time only.',
        'Your account has been flagged. Verify your details.',
        'We are excited to announce the launch of our new product.',
        'Read our weekly newsletter for the latest news and updates.',
        'Enjoy a special discount on all our products this week.',
        'We have a job opportunity for you. Apply now!',
        'Claim your free gift today! Limited quantities available.',
        'Limited time offer! Don\'t miss out on this amazing deal.',
        'Get an exclusive deal on our premium services.',
        'Last chance to get this offer! Hurry before it\'s gone.',
        'Congratulations! You have been selected for a special reward.'
    ],
    'is_spam': [0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1]  # 0: Not Spam, 1: Spam
}

df = pd.DataFrame(data)

# 2. Feature Engineering
# Combine subject and body for text analysis
df['text'] = df['subject'] + ' ' + df['body']

# Sender-Recipient Interaction (Simple example: count occurrences)
sender_recipient_counts = df.groupby(['sender', 'recipient']).size().reset_index(name='interaction_count')
df = pd.merge(df, sender_recipient_counts, on=['sender', 'recipient'], how='left')
df['interaction_count'] = df['interaction_count'].fillna(0) #Handle cases where interactions are not found

# 3. Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if isinstance(text, str):
        word_tokens = word_tokenize(text)
        filtered_text = [w for w in word_tokens if not w in stop_words]
        return " ".join(filtered_text)
    else:
        return ""

df['processed_text'] = df['text'].apply(preprocess_text)

# 4. Feature Extraction (TF-IDF)
tfidf_vectorizer = TfidfVectorizer(max_features=500)  # Limit features for simplicity
tfidf_matrix = tfidf_vectorizer.fit_transform(df['processed_text'])
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_vectorizer.get_feature_names_out())

# Combine TF-IDF features with other features
X = pd.concat([df[['interaction_count']], tfidf_df], axis=1)
y = df['is_spam']

# 5. Model Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print(classification_report(y_test, y_pred))