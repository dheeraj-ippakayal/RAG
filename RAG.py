import os
from dotenv import load_dotenv
load_dotenv()  # must come first

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI  # still using Gemini for the LLM

os.environ.setdefault("LANGCHAIN_PROJECT", "RAG Application")

# --- Embeddings: local, free, no API key needed ---
emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

PDF_PATH = "islr.pdf"
reader = PdfReader(PDF_PATH)
docs = [Document(page_content=p.extract_text(), metadata={"page": i + 1})
        for i, p in enumerate(reader.pages) if p.extract_text().strip()]

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)

vs = FAISS.from_documents(splits, emb)
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

chain = (RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }) | prompt | llm | StrOutputParser())

print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
while True:
    q = input("\nQ: ").strip()
    if not q:
        continue
    print("\nA:", chain.invoke(q))