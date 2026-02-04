import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import os

# ======= مسیر فایل CSV =======
# این خط مسیر فایل spam.csv رو پیدا می‌کنه حتی اگر VS Code در مسیر دیگری باشه
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "spam.csv")

# ======= باز کردن دیتاست =======
df = pd.read_csv(CSV_PATH)
print("دیتاست:")
print(df)

# ======= آماده‌سازی دیتا =======
X = df["text"]
y = df["label"]

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ======= ساخت مدل =======
model = MultinomialNB()
model.fit(X_train, y_train)

# ======= پیش‌بینی و دقت =======
y_pred = model.predict(X_test)
print("دقت مدل:", accuracy_score(y_test, y_pred))

# ======= تست با پیام خودت =======
new_messages = ["این لینک رو حتما باز کن!", "سلام، خوبی؟"]
new_vec = vectorizer.transform(new_messages)
predictions = model.predict(new_vec)
print("پیش‌بینی پیام‌های جدید:", predictions)