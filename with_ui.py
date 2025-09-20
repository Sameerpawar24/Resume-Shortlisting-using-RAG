import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
import tempfile
import os
from dotenv import load_dotenv

load_dotenv()

# Load JD once at the start
@st.cache_resource
def load_jd():
    loader = PyPDFLoader("JD.pdf")  # Make sure JD.pdf is in the same directory
    jd_docs = loader.load()
    jd_text = " ".join([doc.page_content for doc in jd_docs])
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.create_documents([jd_text])
    return jd_text, chunks

jd_text, chunk_JD = load_jd()

# Embeddings and model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model="compound-beta-mini")

# Title
st.title("📄 Resume Matcher (Fixed Job Description)")

# Resume upload
resume_file = st.file_uploader("📤 Upload Resume (PDF)", type="pdf")

if resume_file:
    with st.spinner("Processing Resume..."):

        # Save uploaded resume to temp file
        def save_temp_pdf(uploaded_file):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                return tmp_file.name

        resume_path = save_temp_pdf(resume_file)

        # Load resume
        loader_resume = PyPDFLoader(resume_path)
        resume_docs = loader_resume.load()
        resume_text = " ".join([doc.page_content for doc in resume_docs])

        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        chunk_Resume = splitter.create_documents([resume_text])

        # Vector stores
        jd_vectorstore = Chroma.from_documents(chunk_JD, embedding)
        resume_vectorstore = Chroma.from_documents(chunk_Resume, embedding)

        # Similarity search
        top_jd_chunks = jd_vectorstore.similarity_search(resume_text, k=3)
        top_resume_chunks = resume_vectorstore.similarity_search(jd_text, k=3)

        # Prompt
        prompt = f"""
You are an expert hiring assistant.

Job Description (key parts):
{'\n'.join([chunk.page_content for chunk in top_jd_chunks])}

Candidate Resume (key parts):
{'\n'.join([chunk.page_content for chunk in top_resume_chunks])}

Please:
1. Rate the fit from 1–10.
2. Explain your reasoning.
3. Mention any major strengths or gaps.
4.Select Or Not
And Provide this above 3 Topics Pointwise.
        """

        # LLM call
        with st.spinner("Analyzing Resume..."):
            response = llm.invoke(prompt)

        # Output
        st.subheader("📊 Evaluation Result")
        st.markdown(response.content)

        # Clean up
        os.remove(resume_path)

else:
    st.info("Please upload a Resume PDF.")
