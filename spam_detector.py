import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. BALANCED DATASET
data = {
    'text': [
        'Win a $1000 Walmart gift card! Click here now.', 'Urgent: Your bank account is locked. Verify here.',
        'Get cheap luxury watches for 90% off!', 'Congratulations! You are our lucky winner.',
        'Free entry into the prize draw. Text WON to 12345.', 'Your package is waiting. Pay $2 to claim.',
        'Act now! Limited time offer for free Bitcoin.', 'You have a new private message from a secret admirer.',
        'Work from home and earn $5000 a week!', 'Double your money in just 24 hours. Guaranteed.',
        'Meeting at 10 AM in the conference room.', 'Can you send me the project report by Friday?',
        'Hey, are we still going to the gym today?', 'The lecture notes have been uploaded to the portal.',
        'Thanks for the help with my assignment!', 'Your appointment is confirmed for Tuesday.',
        'Let me know if you want to grab lunch later.', 'The weather is great for a hike this weekend.',
        'I have attached the invoice for your review.', 'Please find the document you requested.',
        'Final reminder: Your bill is due today.', 'Your subscription has been renewed successfully.',
        'Welcome to the team! We are glad to have you.', 'Can we reschedule our call to 3 PM?',
        'Don\'t forget to bring your laptop tomorrow.', 'The library is closed for renovation.',
        'I will be out of the office next week.', 'Your order has been shipped and is on the way.',
        'Happy Birthday! Hope you have a great day.', 'The movie starts at 7 PM, see you there!'
    ],
    'label': ['spam']*10 + ['ham']*20
}
df = pd.DataFrame(data)

# 2. FEATURE EXTRACTION
tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(df['text'])
y = df['label']

# 3. MODEL TRAINING & PREDICTION (Defining y_pred here fixes the error!)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)
y_pred = model.predict(X_test) # <--- This defines y_pred!

# 4. STREAMLIT UI
st.title("🛡️ AI Spam Email Detector")
st.write("This AI uses **SVM** to identify malicious emails.")

user_input = st.text_area("Paste the email text here:")

if st.button("Check for Spam"):
    if user_input:
        vec = tfidf.transform([user_input])
        prediction = model.predict(vec)[0]
        if prediction == 'spam':
            st.error("🚨 **SPAM DETECTED**")
        else:
            st.success("✅ **THIS EMAIL IS SAFE**")

st.divider()
acc = accuracy_score(y_test, y_pred) * 100
st.caption(f"Model Accuracy: {acc:.2f}%")