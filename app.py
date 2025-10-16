import streamlit as st
from transformers import pipeline

# -------------------- MODEL LOADERS --------------------

@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis")

@st.cache_resource
def load_gpt2_model():
    return pipeline("text-generation", model="gpt2")

@st.cache_resource
def load_falcon_model():
    # Falcon-7B-Instruct (requires GPU or Hugging Face Inference API)
    return pipeline(
        "text-generation",
        model="tiiuae/falcon-7b-instruct",
        torch_dtype="auto",
        device_map="auto"
    )

# Initialize models
sentiment_analyzer = load_sentiment_model()
text_generator_gpt2 = load_gpt2_model()

# App layout
st.title("🤖 AI Text Tool")
st.write("Select a feature below:")

# Sidebar selection
option = st.sidebar.radio(
    "Choose a mode:",
    ["Negative Word Detector", "Text Generation (GPT-2)", "Text Generation (Falcon-7B)"]
)

# -------------------- NEGATIVE WORD DETECTOR --------------------
if option == "Negative Word Detector":
    st.subheader("💬 Negative Word Detector")
    st.write("Paste a paragraph below to see which words are negative:")

    text = st.text_area("Enter a paragraph:")
    if st.button("Analyze"):
        if text.strip():
            words = text.split()
            negative_words = []

            for word in words:
                result = sentiment_analyzer(word)[0]
                if result["label"] == "NEGATIVE" and result["score"] > 0.7:
                    negative_words.append(word)

            if negative_words:
                st.error(f"🚨 Negative words found: {', '.join(negative_words)}")
            else:
                st.success("✅ No negative words detected!")
        else:
            st.warning("Please enter a paragraph first.")

# -------------------- TEXT GENERATION (GPT-2) --------------------
elif option == "Text Generation (GPT-2)":
    st.subheader("🪄 Text Generation (GPT-2)")
    st.write("Type a prompt and let AI complete your thought:")

    prompt = st.text_area("Enter a prompt:")
    max_len = st.slider("Max output length", 50, 300, 100)

    if st.button("Generate with GPT-2"):
        if prompt.strip():
            with st.spinner("Generating with GPT-2..."):
                output = text_generator_gpt2(prompt, max_length=max_len, num_return_sequences=1)
                st.write("### ✨ Generated Text:")
                st.write(output[0]["generated_text"])
        else:
            st.warning("Please enter a prompt first.")

# -------------------- TEXT GENERATION (FALCON-7B) --------------------
elif option == "Text Generation (Falcon-7B)":
    st.subheader("🦅 Falcon 7B Text Generation")
    st.write("Enter a prompt and Falcon-7B will generate intelligent, instruction-following text.")

    prompt = st.text_area("Enter your prompt:")
    max_len = st.slider("Max output length", 50, 500, 200)
    temp = st.slider("Creativity (temperature)", 0.1, 1.0, 0.7)

    if st.button("Generate with Falcon 7B"):
        if prompt.strip():
            with st.spinner("Generating with Falcon 7B..."):
                falcon = load_falcon_model()
                output = falcon(
                    prompt,
                    max_length=max_len,
                    temperature=temp,
                    top_p=0.9,
                    do_sample=True,
                    num_return_sequences=1
                )
                st.write("### 🧠 Falcon Output:")
                st.write(output[0]["generated_text"])
        else:
            st.warning("Please enter a prompt first.")
