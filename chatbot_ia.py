import os 
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings 


#-----> API 100% Local, pensar no Genai futuramente:

os.environ["OLLAMA_API_BASE"] = "http://localhost:11434"
os.environ["OLLAMA_MODEL"] = "llama3.2"

#----> Modelo Ollama: 

llm = Ollama(model="llama3.2")
Settings.llm = llm


#-----> Carrega meu documento em documento_curso e retorna quantas páginas existem:

loader = PyPDFDirectoryLoader("documento_curso/")
docs = loader.load()

print(len(docs))

#----> Transforma documentos em partes menores chamadas de chunks:

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ".", ",", ""]
)

chunks = text_splitter.split_documents(docs)

print(f"Total de chunks criados: {len(chunks)}")

#----> Cria os modelos de embeddings:

embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#----> Cria banco de dados vetorial anexando as chunks:

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory="./chroma_db"
)


if __name__ == "__main__":
    print("Banco de dados criado com sucesso!")
