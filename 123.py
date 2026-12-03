import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# Step 1: Sample feedback comments
feedback = [
    "The practical sessions need more time.",
    "We need more time for laboratory experiments.",
    "Practical classes are too short.",
    "The lab sessions should be longer.",
    "More hands-on practice is needed.",
    "The practical work is rushed.",
    "We need more practical assignments.",
    "The teacher explains topics clearly.",
    "The lectures are very interesting.",
    "More examples should be given.",
    "The study materials are useful.",
    "The classroom projector is not working.",
    "Assignments help us understand topics.",
    "The timetable should be improved.",
    "We need more practice problems.",
    "Laboratory equipment should be updated.",
    "More demonstration sessions are needed.",
    "The lectures are sometimes too fast.",
    "More time should be given for questions.",
    "Practical instructions are not clear.",
    "We need extra sessions for difficult topics.",
    "Online learning materials are useful.",
    "Group activities improve learning.",
    "The assessment schedule should be announced.",
    "The lab computers are slow.",
    "More exercises should be provided.",
    "Practical sessions should happen frequently.",
    "We need better laboratory guidance.",
    "The course should include more projects.",
    "More time is needed for practical tasks."
]

# Step 2: Clean comments
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

feedback = [clean(comment) for comment in feedback]

# Step 3: Convert comments into TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform(feedback)

# Step 4: Enter a query
query = input("Enter your feedback theme: ")
query = clean(query)

# Step 5: Calculate similarity
query_vector = vectorizer.transform([query])
similarity = cosine_similarity(query_vector, vectors)[0]

# Step 6: Find top 5 similar comments
top5 = similarity.argsort()[::-1][:5]

print("\nTop 5 Similar Comments:")

for i in top5:
    print(feedback[i])
    print("Similarity:", round(similarity[i], 2))

# Step 7: Find frequent words
words = " ".join(feedback[i] for i in top5).split()
common_words = Counter(words).most_common(10)

print("\nFrequently Occurring Words:")

for word, count in common_words:
    print(word, ":", count)
    