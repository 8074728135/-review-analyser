import pandas as pd
from textblob import TextBlob
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

class ConsultationProcessor:
    @staticmethod
    def analyze_sentiment(text):
        analysis = TextBlob(str(text))
        if analysis.sentiment.polarity > 0.1:
            return 'Positive'
        elif analysis.sentiment.polarity < -0.1:
            return 'Negative'
        else:
            return 'Neutral'

    @staticmethod
    def get_topics(docs, n_topics=3):
        # Vectorize text for Topic Modeling
        vectorizer = CountVectorizer(stop_words='english', max_features=500)
        doc_term_matrix = vectorizer.fit_transform(docs)
        
        # Apply LDA
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(doc_term_matrix)
        
        words = vectorizer.get_feature_names_out()
        topics = []
        for topic_idx, topic in enumerate(lda.components_):
            top_words = [words[i] for i in topic.argsort()[:-6:-1]]
            topics.append(f"Topic {topic_idx+1}: " + ", ".join(top_words))
        return topics