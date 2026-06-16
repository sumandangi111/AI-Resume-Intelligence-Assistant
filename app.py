import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# -------------------- CONFIG --------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(
    page_title="AI Resume Intelligence Assistant",
    page_icon="🤖",
    layout="wide"
)

# -------------------- STYLES --------------------
st.markdown("""
<style>
.block-container {
    max-width: 1200px;
    padding-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:

    st.title("🤖 AI Resume Intelligence Assistant")

    st.markdown("""
Transform resumes into actionable insights using
Retrieval-Augmented Generation (RAG).
""")

    st.markdown("---")

    st.subheader("✨ Features")

    st.write("📄 Upload Resume")
    st.write("🔍 Semantic Search")
    st.write("🛠 Skill Extraction")
    st.write("💼 Experience Analysis")
    st.write("📂 Project Summarization")
    st.write("🎯 Interview Questions")
    st.write("🤖 Gemini AI Answers")

    st.markdown("---")



# -------------------- HEADER --------------------
st.title("🤖 AI Resume Intelligence Assistant")


# -------------------- CHAT MEMORY --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------- FILE UPLOAD --------------------
uploaded_file = st.file_uploader(
    "📄 Upload Resume PDF",
    type=["pdf"]
)

if uploaded_file:

    os.makedirs("uploads", exist_ok=True)

    file_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"Uploaded: {uploaded_file.name}")

    # Load PDF
    with st.spinner("Loading resume..."):
        loader = PyPDFLoader(file_path)
        docs = loader.load()

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector Store
    with st.spinner("Creating vector database..."):
        db = FAISS.from_documents(
            chunks,
            embeddings
        )

    st.success(f"✅ Resume Loaded Successfully ({len(docs)} Page(s))")
    st.divider()

    # Quick Actions
    st.subheader("⚡ Quick Actions")

    c1, c2, c3, c4 = st.columns(4)

    selected_question = None

    with c1:
        if st.button("🛠 Skills"):
            selected_question = "Extract all technical and soft skills from the resume."

    with c2:
        if st.button("💼 Experience"):
            selected_question = "Summarize the candidate experience."

    with c3:
        if st.button("📂 Projects"):
            selected_question = "Summarize all projects mentioned in the resume."

    with c4:
        if st.button("🎯 Interview Qs"):
            selected_question = "Generate 10 interview questions based on this resume."

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_question = st.chat_input(
        "Ask anything about the resume..."
    )

    if selected_question:
        user_question = selected_question

    if user_question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):
            st.write(user_question)

        # Retrieve Docs
        retrieved_docs = db.similarity_search(
            user_question,
            k=8
        )

       
        st.write("------------------")

        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3
        )

        prompt = f"""
You are an expert Resume Analysis Assistant.

Analyze the resume context carefully.

Instructions:

- Use the resume context to answer.
- Training, internships, academic projects, certifications,
  and practical experience should be considered experience.
- Summarize information whenever possible.
- Do NOT reply with "Information not found in resume"
  unless there is absolutely no relevant information.

Resume Context:
{context}

Question:
{user_question}

Provide a professional answer.
"""

        with st.spinner("Generating answer..."):
            response = llm.invoke(prompt)

        with st.chat_message("assistant"):
            st.write(response.content)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.content
            }
        )


else:
    st.info("Upload a resume PDF to start analysis.")
