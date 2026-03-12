import streamlit as st
import pandas as pd
import plotly.express as px
from processor import ConsultationProcessor
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title="Gov Insights AI", layout="wide")

st.title("🏛️ E-Consultation Sentiment & Topic Analysis")
st.sidebar.header("Control Panel")

uploaded_file = st.sidebar.file_uploader("Upload Citizen Comments (CSV)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    # Assume CSV has a column 'comment_text'
    if 'comment_text' in df.columns:
        
        # 1. Process Sentiment
        with st.spinner('Analyzing Sentiments...'):
            df['Sentiment'] = df['comment_text'].apply(ConsultationProcessor.analyze_sentiment)

        # 2. Top Level Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Comments", len(df))
        col2.metric("Positive %", f"{round((df['Sentiment']=='Positive').mean()*100)}%")
        col3.metric("Negative %", f"{round((df['Sentiment']=='Negative').mean()*100)}%")

        st.divider()

        # 3. Visualizations
        row1_col1, row1_col2 = st.columns(2)
        
        with row1_col1:
            st.subheader("Sentiment Distribution")
            fig = px.bar(df['Sentiment'].value_counts(), color=df['Sentiment'].value_counts().index, 
                         color_discrete_map={'Positive':'#2ecc71','Neutral':'#f1c40f','Negative':'#e74c3c'})
            st.plotly_chart(fig, use_container_width=True)

        with row1_col2:
            st.subheader("Thematic Word Cloud")
            text = " ".join(df['comment_text'].astype(str))
            wc = WordCloud(background_color="white", colormap="viridis").generate(text)
            fig_wc, ax = plt.subplots()
            ax.imshow(wc, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig_wc)

        # 4. Topic Clustering
        st.subheader("📂 Automated Topic Clustering (Policy Themes)")
        topics = ConsultationProcessor.get_topics(df['comment_text'])
        for t in topics:
            st.info(t)

        # 5. Export Data
        st.download_button("Export Policy Insights", df.to_csv(index=False), "policy_report.csv", "text/csv")
    else:
        st.error("Error: Please ensure your CSV has a column named 'comment_text'.")
else:
    st.info("👋 Welcome! Please upload a CSV file in the sidebar to begin the analysis.")