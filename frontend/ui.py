import streamlit as st
import pickle
import pandas as pd

# Page settings
st.set_page_config(
    page_title="AI Toxic Text Evaluator",
    page_icon="🤖",
    layout="centered"
)

# Load saved AI model
model = pickle.load(open("models/model.pkl", "rb"))

# Load saved vectorizer
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

# Title
st.title("🤖 AI Toxic Messages Evaluator")

st.markdown(
    "### Detect toxic comments using Machine Learning and NLP"
)

# User input box
text = st.text_area("💬 Enter Comment")

# Button
if st.button("🚀 Analyze Comment"):

    # Empty input check
    if text.strip() == "":
        st.warning("⚠️ Please enter a comment")

    else:

        # Convert text into numbers
        text_vector = vectorizer.transform([text])

        # Predict
        prediction = model.predict(text_vector)

        # Confidence score
        probability = model.predict_proba(text_vector)

        confidence = max(probability[0]) * 100

        # Show result
        if prediction[0] == 1:

            result = "Toxic"

            st.error("⚠️ Toxic Comment Detected")

        else:

            result = "Safe"

            st.success("✅ Safe Comment")

        # Show confidence
        st.write(f"### Confidence: {confidence:.2f}%")

        # Save history
        history = pd.DataFrame({
            "Comment": [text],
            "Prediction": [result],
            "Confidence": [f"{confidence:.2f}%"]
        })

        history.to_csv(
            "history.csv",
            mode='a',
            header=False,
            index=False
        )

        st.info("📝 Comment saved to history")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Python, NLP, FastAPI, and Streamlit")
