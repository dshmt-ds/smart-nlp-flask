from flask import Flask, render_template, request
import pandas as pd
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation

nltk.download('stopwords')

app = Flask(__name__)

df = pd.read_csv('dataset/bbc_news.csv')
df = df.head(500)

df['title'] = df['title'].fillna('')
df['description'] = df['description'].fillna('')

def preprocess_text(text):
    text = text.lower()
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
        and word.isalnum()

    ]

    stemmer = PorterStemmer()
    stemmed_tokens = [
        stemmer.stem(word)
        for word in filtered_tokens
    ]

    return " ".join(stemmed_tokens)

df['full_text'] = (
    df['title'] + " " +
    df['description']
)

df['clean_text'] = df['full_text'].apply(
    preprocess_text
)

vectorizer = TfidfVectorizer()

X_tfidf = vectorizer.fit_transform(
    df['clean_text']
)

lda = LatentDirichletAllocation(
    n_components=5,
    random_state=42
)

lda.fit(X_tfidf)

@app.route('/')
def home():
    sample_data = df.head(10).to_dict('records')
    return render_template(
        'index.html',
        data=sample_data
    )

@app.route('/preprocess', methods=['POST'])
def preprocess():
    text = request.form['text']
    clean_text = preprocess_text(text)
    return render_template(
        'preprocess.html',
        original=text,
        clean=clean_text
    )

@app.route('/search', methods=['POST'])
def search():
    query = request.form['query']
    query_clean = preprocess_text(query)
    query_vector = vectorizer.transform(
        [query_clean]
    )
    similarity = cosine_similarity(
        query_vector,
        X_tfidf
    )
    similarity_scores = similarity.flatten()
    top_indices = similarity_scores.argsort()[::-1][:5]
    results = []

    for idx in top_indices:
        results.append({
            'title': df.iloc[idx]['title'],
            'description': df.iloc[idx]['description'],
            'score': round(
                similarity_scores[idx],
                4
            )
        })

    return render_template(
        'search.html',
        query=query,
        results=results
    )

@app.route('/topics')
def topics():
    topics_data = []
    feature_names = (
        vectorizer.get_feature_names_out()
    )

    for topic_idx, topic in enumerate(
        lda.components_
    ):
        top_words = [
            feature_names[i]
            for i in topic.argsort()[:-11:-1]
        ]

        topics_data.append({
            'topic': topic_idx + 1,
            'words': ", ".join(top_words)
        })

    return render_template(
        'topics.html',
        topics=topics_data
    )

if __name__ == '__main__':

    app.run(debug=True)