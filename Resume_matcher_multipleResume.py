import os 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

RESUME_FOLDER = "Resume"
JD_FILE = "JD.pdf"
 
jd_loader = PyPDFLoader(JD_FILE)
jd_pages = jd_loader.load()
jd_text = " ".join(p.page_content for p in jd_pages)

splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
jd_chunks = splitter.create_documents([jd_text])

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
jd_vectorstore = Chroma.from_documents(jd_chunks, embedding_model)

llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

all_resume_chunks = []
resume_metadata = {}

for resume_file in os.listdir(RESUME_FOLDER):
    if not resume_file.endswith(".pdf"):
        continue

    resume_path = os.path.join(RESUME_FOLDER, resume_file)
    resume_loader = PyPDFLoader(resume_path)
    resume_pages = resume_loader.load()
    resume_text = " ".join(p.page_content for p in resume_pages)

    resume_chunks = splitter.create_documents([resume_text])
    
    for chunk in resume_chunks:
        chunk.metadata["source"] = resume_file
    
    all_resume_chunks.extend(resume_chunks)

resume_vectorstore = Chroma.from_documents(all_resume_chunks, embedding_model)

selected_resumes = []
processed_files = set()

for doc in all_resume_chunks:
    resume_file = doc.metadata["source"]
    
    if resume_file in processed_files:
        continue
    
    processed_files.add(resume_file)

    this_resume_chunks = [d for d in all_resume_chunks if d.metadata["source"] == resume_file]

    temp_resume_vectorstore = Chroma.from_documents(this_resume_chunks, embedding_model)

    top_jd_chunks = jd_vectorstore.similarity_search(" ".join([d.page_content for d in this_resume_chunks]))
    top_resume_chunks = temp_resume_vectorstore.similarity_search(jd_text)

    prompt = f"""
You are an expert hiring assistant.

Job Description (key parts):
{'\n'.join([chunk.page_content for chunk in top_jd_chunks])}

Candidate Resume (key parts):
{'\n'.join([chunk.page_content for chunk in top_resume_chunks])}

Please:
Provide Candidate Name of from given resumes do not make mistake in that
1. Rate the fit from 1 to 10.
2. Explain your reasoning.
3. Mention any major strengths or gaps.
4.Select or Not with short Explaination
Respond in a clear and pointwise format. 
and provide selected resume file names in last
"""

    print(f" Evaluating {resume_file}...")
    response = llm.invoke(prompt)
    result = response.content

    print(result)
    print("=" * 100)

    if "SELECT" in result.upper() and "NOT SELECT" not in result.upper():
        selected_resumes.append((resume_file, result))

print("Final Selected Resumes:")
for filename, summary in selected_resumes:
    print(f"\n {filename}")
    print(summary)
    print("-" * 80)

