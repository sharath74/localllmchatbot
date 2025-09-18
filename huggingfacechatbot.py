import os
import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# ✅ Step 1: Load CSV
csv_path = "tollywood_heroes_extended.csv"
df = pd.read_csv(csv_path)
print("\n📄 Extended data loaded successfully:\n")
print(df.head())

# ✅ Step 2: Convert CSV to text
data_text = df.to_string(index=False)
docs = [Document(page_content=data_text)]

# ✅ Step 3: Split text efficiently
splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# ✅ Step 4: Use lightweight HuggingFace embeddings
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embedding)
retriever = vectorstore.as_retriever()

# ✅ Step 5: Load lightweight LLM from Ollama (Phi-2 with streaming)
llm = OllamaLLM(model="phi", temperature=0.3)

# ✅ Step 6: Build QA chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# ✅ Step 7: Start Chat
print("\n🤖 Tollywood Chatbot (Phi-2, Fast, Offline) is ready!\nType 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        print("👋 Goodbye!")
        break
    answer = qa_chain.invoke({"query": query})
    print("Bot:", answer)
