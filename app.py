import streamlit as st
import string

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="StudyBuddy AI",
    page_icon="🤖",
    layout="centered"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to bottom right, #0f172a, #1e293b);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #38bdf8;
}

.sub-title {
    text-align: center;
    color: #cbd5e1;
    margin-bottom: 30px;
}

.user-message {
    background-color: #2563eb;
    padding: 14px;
    border-radius: 12px;
    margin: 10px 0;
    text-align: right;
}

.bot-message {
    background-color: #334155;
    padding: 14px;
    border-radius: 12px;
    margin: 10px 0;
    text-align: left;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------
# TITLE
# ---------------------------------

st.markdown(
    '<div class="main-title">🤖 StudyBuddy AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">NLP Based AI Chatbot for Students</div>',
    unsafe_allow_html=True
)

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("📚 Features")

st.sidebar.write("✅ NLP Preprocessing")
st.sidebar.write("✅ Tokenization")
st.sidebar.write("✅ Lemmatization")
st.sidebar.write("✅ TF-IDF Vectorization")
st.sidebar.write("✅ Cosine Similarity")
st.sidebar.write("✅ Streamlit Frontend")

# ---------------------------------
# DATASET
# ---------------------------------

questions = [
    "hello",
    "hi",
    "hey",
    "how are you",
    "what is python",
    "tell me about python",
    "what is html",
    "what is css",
    "what is javascript",
    "what is machine learning",
    "what is artificial intelligence",
    "help me study",
    "who are you",
    "what can you do",
    "bye",
    "goodbye",
    "thank you",
    "what is react",
    "what is java",
    "what is c language",
    "what is frontend development",
    "what is backend development",
    "what is full stack development",
    "what is data science",
    "what is cloud computing",
    "what is github",
    "what is sql",
    "what is dbms",
    "what is operating system",
    "what is dsa"
]

answers = [
    "Hello 👋 How can I help you today?",
    "Hi 😊 Nice to meet you!",
    "Hey there 🚀",
    "I am doing great and ready to help you study 😊",
    "Python is a powerful programming language used in AI, web development, automation, and data science.",
    "Python is beginner-friendly and widely used across industries.",
    "HTML is used to structure webpages 🌐",
    "CSS is used to style webpages 🎨",
    "JavaScript adds interactivity to websites ⚡",
    "Machine Learning is a branch of AI that enables systems to learn from data.",
    "Artificial Intelligence is the simulation of human intelligence by machines 🤖",
    "Sure 😊 I can help you with programming and study-related questions.",
    "I am StudyBuddy AI, your smart study assistant 🤖",
    "I can answer programming and technology-related questions.",
    "Goodbye 👋 Happy Learning!",
    "See you later 🚀",
    "You're welcome 😊",
    "React is a JavaScript library used for building user interfaces.",
    "Java is a popular object-oriented programming language.",
    "C is a foundational programming language used for system programming.",
    "Frontend development focuses on designing user interfaces.",
    "Backend development handles server-side logic and databases.",
    "Full stack development combines frontend and backend technologies.",
    "Data Science involves analyzing data for insights.",
    "Cloud Computing delivers computing services over the internet.",
    "GitHub is a platform used to host and manage code repositories.",
    "SQL is used to manage relational databases.",
    "DBMS stands for Database Management System.",
    "An Operating System manages hardware and software resources.",
    "DSA stands for Data Structures and Algorithms."
]

# ---------------------------------
# NLP PREPROCESSING
# ---------------------------------

lemmatizer = WordNetLemmatizer()

def preprocess(text):

    text = text.lower()

    tokens = word_tokenize(text)

    clean_tokens = []

    for token in tokens:

        if token not in string.punctuation:

            lemma = lemmatizer.lemmatize(token)

            clean_tokens.append(lemma)

    return " ".join(clean_tokens)

# Preprocess all questions
processed_questions = [preprocess(q) for q in questions]

# ---------------------------------
# TF-IDF MODEL
# ---------------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(processed_questions)

# ---------------------------------
# CHAT HISTORY
# ---------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------
# RESPONSE FUNCTION
# ---------------------------------

def get_response(user_text):

    processed_input = preprocess(user_text)

    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, X)

    best_match = similarity.argmax()

    score = similarity[0][best_match]

    if score > 0.25:
        return answers[best_match]

    return "Sorry 😅 I am still learning. Please ask study or programming related questions."

# ---------------------------------
# USER INPUT
# ---------------------------------
if st.button("🗑 Clear Chat"):
    st.session_state.messages = []

user_input = st.chat_input("Ask me anything...")

# ---------------------------------
# PROCESS INPUT
# ---------------------------------

if user_input:

    st.session_state.messages.append(("user", user_input))

    bot_reply = get_response(user_input)

    st.session_state.messages.append(("bot", bot_reply))

# ---------------------------------
# DISPLAY CHAT
# ---------------------------------

for sender, message in st.session_state.messages:

    if sender == "user":

        st.markdown(
            f'<div class="user-message">{message}</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f'<div class="bot-message">{message}</div>',
            unsafe_allow_html=True
        )