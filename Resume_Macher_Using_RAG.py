from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

#JOB DESCRIPTION
loader1=PyPDFLoader('JD.pdf')
job_description=loader1.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
transcript1 = " ".join(chunk.page_content for chunk in job_description)
chunk_JD=splitter.create_documents([transcript1])

#RESUME 
loader2=PyPDFLoader('resume_3.pdf')
resume_text=loader2.load()
transcript2 = " ".join(chunk.page_content for chunk in resume_text)
chunk_Resume=splitter.create_documents([transcript2])


#EMBEDDING
embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


#VECTOR STORE AND VECTORE DATABASE
jd_vectorstore = Chroma.from_documents(chunk_JD, embedding)
resume_vectorstore = Chroma.from_documents(chunk_Resume, embedding)

#RETRIEVAL
resume_query = transcript1 
top_jd_chunks = jd_vectorstore.similarity_search(resume_query)

jd_query = transcript2
top_resume_chunks = resume_vectorstore.similarity_search(jd_query)

#PROMPT
prompt = f"""
You are an expert hiring assistant.

Job Description (key parts):
{'\n'.join([chunk.page_content for chunk in top_jd_chunks])}

Candidate Resume (key parts):
{'\n'.join([chunk.page_content for chunk in top_resume_chunks])}

Please:
1. Rate the fit from 1 to 10.
2. Explain your reasoning.
3. Mention any major strengths or gaps.
4.Select or Not with short Explaination
And Provide this above 3 Topics Pointwise
"""


#LLM
model=ChatGroq(model='compound-beta-mini')
res=model.invoke(prompt)
print(res.content)