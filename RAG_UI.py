import streamlit as st
import tempfile
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langchain.chains import RetrievalQA


def build_rag(pdf_path):
    
    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()

    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    
    vectordb = Chroma.from_documents(chunks, embeddings)

    
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    
    generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",    
    tokenizer="google/flan-t5-base",
    max_length=256,
    #temperature=0,                   
    trust_remote_code=True
)

    llm = HuggingFacePipeline(pipeline=generator)
    

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
    return qa_chain



st.set_page_config(page_title="RAG PDF App", page_icon="📄")
st.title("📄 RAG PDF QA App")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
query = st.text_input("Ask a question about the document")

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    qa_chain = build_rag(pdf_path)

    if query:
        with st.spinner("Searching..."):
            result = qa_chain({"query": query})
            st.subheader("Answer")
            st.write(result["result"])

            with st.expander("See retrieved context"):
                for doc in result["source_documents"]:
                    st.write(doc.page_content[:500])
                    st.write("---")
