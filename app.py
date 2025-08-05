import os
import tempfile
import streamlit as st
import pdfplumber
import psutil
import numpy as np
import faiss

from langchain_community.document_loaders import PyPDFLoader
from langchain.vectorstores import FAISS
from langchain.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document
from transformers import CLIPProcessor, CLIPModel
from groq import Groq

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# === Groq API Key ===
groq_client = Groq(api_key="YOUR_GROQ_API_KEY")  # Replace with your key

# === Page Settings ===
st.set_page_config(page_title="📄 PDF Q&A Assistant", layout="wide")

# === Custom CSS ===
st.markdown(
    """
    <style>
        html, body {
            font-family: 'Segoe UI', sans-serif;
        }
        .big-title {
            background: linear-gradient(to right, #1f3c88, #2e86de);
            -webkit-background-clip: text;
            color: transparent;
            font-size: 44px;
            text-align: center;
            font-weight: bold;
            margin-top: 20px;
        }
        .sub-title {
            text-align: center;
            color: #555;
            font-size: 18px;
            margin-bottom: 30px;
        }
        .card-box {
            background-color: #ffffff;
            border-left: 5px solid #2e86de;
            padding: 20px;
            border-radius: 8px;
            color: #111;
            font-size: 16px;
            line-height: 1.7;
            margin-top: 15px;
        }
        .flash {
            animation: flash 1s ease-in-out 3;
        }
        @keyframes flash {
            0% { background-color: #dff0ff; }
            100% { background-color: #ffffff; }
        }
    </style>
    <div class='big-title'>PDF Question-Answer Assistant</div>
    <div class='sub-title'>Summarize and chat with your documents using Groq-powered RAG ✨</div>
    """, unsafe_allow_html=True
)

# === Inputs ===
st.markdown("### 📤 Upload Your PDF Files")
uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

st.markdown("### 💬 Ask a Question from Your Documents")
query = st.text_input("Enter your question:")

# === Chat History ===
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# === Buttons ===
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    answer_clicked = st.button("🤖 Get Answer", use_container_width=True)
with col2:
    summarize_clicked = st.button("📝 Summarize PDF", use_container_width=True)
with col3:
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.success("Chat history cleared.")

# === Load CLIP ===
@st.cache_resource
def load_clip():
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    return processor, model

clip_processor, clip_model = load_clip()

class CLIPTextEmbedder:
    def __init__(self, processor, model):
        self.processor = processor
        self.model = model

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77
        )
        outputs = self.model.get_text_features(**inputs)
        return outputs[0].detach().numpy()

text_embedder = CLIPTextEmbedder(clip_processor, clip_model)

# === Groq LLMs ===
def ask_groq_llm(question, context):
    prompt = f"""Use the following context to answer the question.

Context:
{context}

Question: {question}

Answer:"""
    response = groq_client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()

def summarize_text_with_groq(text):
    prompt = f"""
You are a document summarizer. Summarize the following content into a concise summary that captures the key points:

{text}

Summary:"""
    response = groq_client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "system", "content": "You summarize long PDFs into short summaries."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
    )
    return response.choices[0].message.content.strip()

# === Helpers ===
def log_memory():
    mem = psutil.virtual_memory()
    st.caption(f"Memory usage: {mem.percent}% ({mem.used / 1e9:.2f} GB used)")

def extract_tables_from_pdf(pdf_path):
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[:3]:
            table = page.extract_table()
            if table:
                flat = "\n".join([" | ".join(row) for row in table if row])
                tables.append(flat)
    return tables

# === Summarize PDFs ===
if summarize_clicked:
    if uploaded_files:
        st.info("Summarizing PDFs... Please wait.")
        for uploaded_file in uploaded_files:
            st.markdown("---")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.read())
                temp_pdf_path = temp_file.name

            loader = PyPDFLoader(temp_pdf_path)
            pdf_docs = loader.load()

            page_texts = [doc.page_content.strip().replace("\x00", "") for doc in pdf_docs if doc.page_content.strip()]
            full_text = "\n".join(page_texts)

            if not full_text:
                st.warning(f"No valid content found in file: {uploaded_file.name}")
                continue

            if len(full_text) > 10000:
                trimmed_text = full_text[:10000]
                last_period = trimmed_text.rfind(". ")
                full_text = trimmed_text[:last_period+1] if last_period != -1 else trimmed_text

            try:
                summary = summarize_text_with_groq(full_text)
                st.markdown(f"### 📄 Summary for: `{uploaded_file.name}`")
                st.markdown(f"<div class='card-box'>{summary}</div>", unsafe_allow_html=True)
                st.download_button("📥 Download Summary", summary, file_name=f"{uploaded_file.name}_summary.txt")

            except Exception as e:
                st.error(f"Error summarizing {uploaded_file.name}: {str(e)}")
    else:
        st.warning("Please upload at least one PDF file.")

# === Q&A Logic ===
if answer_clicked:
    if uploaded_files and query:
        all_chunks = []

        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.read())
                temp_pdf_path = temp_file.name

            loader = PyPDFLoader(temp_pdf_path)
            pdf_docs = loader.load()
            all_chunks.extend([doc.page_content for doc in pdf_docs])

            table_chunks = extract_tables_from_pdf(temp_pdf_path)
            all_chunks.extend(table_chunks)

        log_memory()

        text_embeddings = np.array(text_embedder.embed_documents(all_chunks))
        index = faiss.IndexFlatL2(text_embeddings.shape[1])
        index.add(text_embeddings.astype(np.float32))

        docstore_entries = {i: Document(page_content=text) for i, text in enumerate(all_chunks)}
        docstore = InMemoryDocstore(docstore_entries)

        vector_store = FAISS(
            embedding_function=text_embedder.embed_query,
            index=index,
            docstore=docstore,
            index_to_docstore_id={i: i for i in range(len(docstore_entries))}
        )

        retriever = vector_store.as_retriever()
        top_docs = retriever.invoke(query)[:3]
        context_texts = [doc.page_content for doc in top_docs]
        groq_answer = ask_groq_llm(query, "\n\n".join(context_texts))

        st.markdown("### 💡 Answer")
        st.markdown(f"<div class='card-box flash'>{groq_answer}</div>", unsafe_allow_html=True)

        st.session_state.chat_history.append({
            "question": query,
            "answer": groq_answer
        })

        st.markdown("### 📚 Previous Q&A")
        with st.expander("Show Chat History"):
            for i, qa in enumerate(st.session_state.chat_history[::-1], 1):
                st.markdown(f"**Q{i}:** {qa['question']}")
                st.markdown(f"**A{i}:** {qa['answer']}")
    else:
        st.warning("Please upload PDFs and enter a question.")
