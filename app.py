import streamlit as st
import time
from  langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv
load_dotenv()

st.title("📚 Google Generative AI with LangChain and Streamlit")

loader = PyPDFLoader("katiba.pdf")
data = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(data)

vectorstore = Chroma.from_documents(documents=docs, embedding= GoogleGenerativeAIEmbeddings(model="models/embedding-001"))

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":10})

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, max_tokens=1024, timeout=None)

query = st.chat_input("Ask a question about the Kenyan constitution:")

prompt = query

system_prompt = (
    "You are a helpful assistant that answers questions about the Kenyan constitution."
    "If you don't know the answer, just say that you don't know."
    "Use the following context to provide accurate answers."
    "\n\n"
    "{context}" 
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

if query:
    question_answer_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    response = rag_chain.invoke( {"input": query})
    st.write(response["answer"])