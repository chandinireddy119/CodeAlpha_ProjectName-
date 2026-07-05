import tkinter as tk
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

FAQS = [
    ("What is the CodeAlpha internship?",
     "CodeAlpha's internship gives students hands-on experience in AI, Web Development, and Data Science through project-based tasks."),
    ("How many tasks do I need to complete?",
     "You need to complete a minimum of two or three tasks to be eligible for the completion certificate."),
    ("Where do I submit my completed project?",
     "You submit your completed task through the submission form shared in your WhatsApp group."),
    ("Do I get a certificate after the internship?",
     "Yes, you get a QR-verified Completion Certificate along with a Unique ID Certificate."),
    ("Is there a Letter of Recommendation?",
     "A Letter of Recommendation is provided based on your performance."),
    ("What should I upload to GitHub?",
     "Upload your complete source code to a GitHub repository named CodeAlpha_ProjectName."),
    ("Do I need to post about the internship on LinkedIn?",
     "Yes, share your internship status on LinkedIn tagging @CodeAlpha with a project video and GitHub link."),
    ("What happens if I only submit one task?",
     "Submitting only one task is incomplete, and no certificate will be issued."),
    ("How can I contact CodeAlpha for help?",
     "You can reach CodeAlpha via WhatsApp at +91 9336576683 or email services@codealpha.tech."),
]

questions = [q for q, a in FAQS]
answers = [a for q, a in FAQS]


def preprocess(text):
    tokens = word_tokenize(text.lower())
    cleaned = [lemmatizer.lemmatize(t) for t in tokens if t.isalpha() and t not in stop_words]
    return " ".join(cleaned)


processed_questions = [preprocess(q) for q in questions]
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)


def get_response(user_input):
    cleaned = preprocess(user_input)
    if not cleaned.strip():
        return "Please ask a valid question."
    user_vector = vectorizer.transform([cleaned])
    similarities = cosine_similarity(user_vector, question_vectors)[0]
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    if best_score < 0.25:
        return "Sorry, I don't have an answer for that. Try asking about tasks, certificates, or submission."
    return answers[best_idx]


class ChatbotApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FAQ Chatbot")
        self.geometry("450x550")

        self.chat_area = tk.Text(self, state="disabled", wrap="word", bg="#f0f0f0")
        self.chat_area.pack(fill="both", expand=True, padx=10, pady=10)

        bottom = tk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=10)

        self.entry = tk.Entry(bottom)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.send_message())

        tk.Button(bottom, text="Send", command=self.send_message).pack(side="right", padx=5)

        self.display_message("Bot: Hi! Ask me anything about the internship.")

    def display_message(self, message):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", message + "\n\n")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def send_message(self):
        user_text = self.entry.get().strip()
        if not user_text:
            return
        self.display_message("You: " + user_text)
        self.entry.delete(0, "end")
        response = get_response(user_text)
        self.display_message("Bot: " + response)


if __name__ == "__main__":
    ChatbotApp().mainloop()