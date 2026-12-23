import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from database import create_table, insert_review, fetch_all_reviews

model = joblib.load("spam_classifier_model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

create_table()

st.title("📬 Spam Detector")
st.caption("Naive Bayes classifier trained on the SMS Spam Collection. "
           "Messages you enter are stored locally in emails.db for the history tab.")

st.subheader("Enter a message ✉️")
message = st.text_area("Message:")

if st.button("Detect 🔍"):
    if message.strip() == "":
        st.warning("Please enter a message first ⚠️")
    else:
        vect_msg = vectorizer.transform([message])
        if vect_msg.nnz == 0:
            st.warning("No known words in this message, so no prediction was made ⚠️")
        else:
            prediction = model.predict(vect_msg)[0]
            insert_review(message, prediction)

            st.subheader("Result 🔎")
            if prediction == "spam":
                st.error("Spam message ❌")
            else:
                st.success("Not spam ✅")

if st.checkbox("History 📄"):
    reviews = fetch_all_reviews()

    if reviews:
        df = pd.DataFrame(reviews, columns=["ID", "Message", "Prediction"])

        st.subheader("All history 🗂️")
        st.dataframe(df)

        st.subheader("Statistics 📊")
        counts = df["Prediction"].value_counts()
        st.write(counts)

        # colour by label (not by position) so spam is always red and ham green
        colors = [{"spam": "red", "ham": "green"}[label] for label in counts.index]
        fig, ax = plt.subplots()
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90, colors=colors)
        ax.axis("equal")
        st.pyplot(fig)
    else:
        st.info("There is no history 📭")
