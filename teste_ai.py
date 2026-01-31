from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import ChatOllama
from chatbot_ia import chunks, vectorstore


bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 20
vector_retriever = vectorstore.as_retriever(search_kwargs={"k":20})

def ensemble_retriever(query):
    bm25_docs = bm25_retriever.invoke(query)[:2]           
    vector_docs = vector_retriever.invoke(query)[:2]        
    return vector_docs + bm25_docs 

chat = ChatOllama(model="llama3.2:1b", base_url="http://localhost:11434")


chat_history = ChatMessageHistory()

def create_prompt(query: str, docs, history=""):
    context = "\n\n".join([getattr(doc, 'page_content', str(doc)) for doc in docs])
    return f"""Você é especialista em "O Alienista" de Machado de Assis.

CONVERSA ANTERIOR (últimas 5 trocas): {history}

CONSIDERE APENAS ESSE TRECHO DO LIVRO:
{context}

PERGUNTA: {query}

Responda COM EXATIDÃO ao livro, considerando conversa anterior:"""

def question(question: str):
    if question.lower() in ['sair', 'exit', 'quit']:
        return "SAIR"  
    
# -----> Add pergunta do usuário no histórico
    chat_history.add_user_message(question)
    
# ------> 5 mensagens de cada (10)
    history_str = ""
    messages = chat_history.messages[-10:]  
    for i in range(0, len(messages), 2):
        if i+1 < len(messages):
            history_str += f"Usuário: {messages[i].content}\nAI: {messages[i+1].content}\n"
    
# -----> RAG com history prompt
    docs = ensemble_retriever(question)
    prompt = create_prompt(question, docs, history_str)
    resposta = chat.invoke(prompt)
    
# ----> Deixa a resposta no histórico
    chat_history.add_ai_message(resposta.content)
    print("🤖", resposta.content)
    return "OK"

#-----> Loop conversacional 

def loop_question():
    print("Digite 'sair' para encerrar\n")
    while True:
        user_question = input("Você: ")
        result = question(user_question)
        if result == "SAIR":
            print("Tchau!")
            break
    print("Chat encerrado!")

print(f"[RAG + Memory Manual (k=5) Configurado]")
loop_question()

