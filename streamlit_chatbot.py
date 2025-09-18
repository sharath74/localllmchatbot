import streamlit as st
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter

# Page config
st.set_page_config(page_title="🎬 Tollywood Chatbot", page_icon="🎥", layout="centered")

# Custom CSS for UI enhancement
st.markdown("""
    <style>
    .main {
        background-color: #1f1f2e;
        color: #ffffff;
    }
    .stTextInput input {
        background-color: #33334d;
        color: white;
    }
    .stMarkdown h1, .stMarkdown h3 {
        color: gold;
    }
    .stButton>button {
        background-color: gold;
        color: black;
    }
    </style>
""", unsafe_allow_html=True)

# Title and subtitle
st.markdown("<h1>🌟 Ask Anything About Telugu Stars</h1>", unsafe_allow_html=True)
st.markdown("##### Powered by Phi-2, Offline & Fast 🇮🇳")

# Load enhanced CSV data
csv_path = "C:/Users/sharu/OneDrive/Desktop/local llm chatbot/hero_extended.csv"
df = pd.read_csv(csv_path)

# Convert DataFrame to documents using 'content' column
loader = DataFrameLoader(df, page_content_column="content")
documents = loader.load()

# Split text into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Load embeddings and vector store
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embedding)
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Load Ollama LLM
llm = Ollama(model="phi")

# Create retrieval QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=False
)

# Streamlit input UI
with st.form("chat_form", clear_on_submit=True):
    user_query = st.text_input("📝 Ask a question about Tollywood heroes...")
    submitted = st.form_submit_button("🎤 Get Answer")

if submitted and user_query:
    try:
        with st.spinner("🎬 Thinking like a star..."):
            answer = qa_chain.run(user_query)
        st.markdown(f"### 🎤 Answer:\n{answer}")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
