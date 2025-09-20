import os
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from tempfile import NamedTemporaryFile

load_dotenv()

st.title("Resume Screening Assistant with RAG JD Retrieval")

jd_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])
resume_files = st.file_uploader("Upload Resume(s) (PDF)", type=["pdf"], accept_multiple_files=True)

if jd_file and resume_files:
    with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_jd:
        tmp_jd.write(jd_file.read())
        tmp_jd_path = tmp_jd.name

    jd_loader = PyPDFLoader(tmp_jd_path)
    jd_pages = jd_loader.load()
    jd_text = " ".join(p.page_content for p in jd_pages)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    jd_chunks = splitter.create_documents([jd_text])

    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    jd_vectorstore = Chroma.from_documents(jd_chunks, embedding_model)

    llm = ChatGroq(model="deepseek-r1-distill-llama-70b")

    all_resume_chunks = []

    for uploaded_file in resume_files:
        with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_resume:
            tmp_resume.write(uploaded_file.read())
            resume_path = tmp_resume.name

        resume_loader = PyPDFLoader(resume_path)
        resume_pages = resume_loader.load()
        resume_text = " ".join(p.page_content for p in resume_pages)
        resume_chunks = splitter.create_documents([resume_text])

        for chunk in resume_chunks:
            chunk.metadata["source"] = uploaded_file.name
        
        all_resume_chunks.extend(resume_chunks)

    st.header("Evaluation Results")

    processed_files = set()
    selected_resumes = []

    for doc in all_resume_chunks:
        resume_file = doc.metadata["source"]

        if resume_file in processed_files:
            continue
        processed_files.add(resume_file)

        # Get all chunks for this resume
        this_resume_chunks = [d for d in all_resume_chunks if d.metadata["source"] == resume_file]
        temp_resume_vectorstore = Chroma.from_documents(this_resume_chunks, embedding_model)

        # RAG retrieval: Use resume chunks content to query the JD vectorstore to get relevant JD parts
        resume_text_combined = " ".join([d.page_content for d in this_resume_chunks])
        top_jd_chunks = jd_vectorstore.similarity_search(resume_text_combined, k=5)  # retrieve top 5 relevant JD chunks

        # Similarly, get top resume chunks relevant to the full JD text (optional, you can tweak)
        top_resume_chunks = temp_resume_vectorstore.similarity_search(jd_text, k=5)

        prompt = f"""
You are an expert hiring assistant.

Job Description (key relevant parts):
{'\n'.join([chunk.page_content for chunk in top_jd_chunks])}

Candidate Resume (key relevant parts):
{'\n'.join([chunk.page_content for chunk in top_resume_chunks])}

Please:
1. Rate the fit from 1 to 10.
2. Explain your reasoning.
3. Mention any major strengths or gaps.
4. Select or Not with short explanation.

Respond in a clear and pointwise format.
"""

        with st.spinner(f"Evaluating {resume_file}..."):
            response = llm.invoke(prompt)
            result = response.content

        st.subheader(f"Resume: {resume_file}")
        st.text(result)
        st.markdown("---")

        if "SELECT" in result.upper() and "NOT SELECT" not in result.upper():
            selected_resumes.append((resume_file, result))

    st.header("Final Selected Resumes")
    if selected_resumes:
        for filename, summary in selected_resumes:
            st.subheader(f"📄 {filename}")
            st.text(summary)
            st.markdown("---")
    else:
        st.info("No resumes were selected based on the evaluation.")

    # Clean up temp files (optional)
    os.remove(tmp_jd_path)
    for uploaded_file in resume_files:
        try:
            os.remove(f"./{uploaded_file.name}")
        except FileNotFoundError:
            pass

else:
    st.info("Please upload both Job Description and at least one Resume PDF to start.")
