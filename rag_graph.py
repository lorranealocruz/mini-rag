import os
from pathlib import Path
from typing import TypedDict, List

from dotenv import load_dotenv

from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph

# carregar .env
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("OPENROUTER_API_KEY")

BASE_URL = "https://openrouter.ai/api/v1"

# LLM
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=api_key,
    openai_api_base=BASE_URL,
)

# embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=api_key,
    openai_api_base=BASE_URL
)

# carregar dados da Wikipedia (aves)
loader = WikipediaLoader(
    query="Aves",
    lang="pt",
    load_max_docs=5
)

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

splits = splitter.split_documents(docs)

# vectorstore persistente
if os.path.exists("./chroma_db"):
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
else:
    vectorstore = Chroma.from_documents(
        splits,
        embeddings,
        persist_directory="./chroma_db"
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# estado tipado
class State(TypedDict):
    query: str
    context: str
    response: str
    history: List

# nó: retrieve
def retrieve(state: State):
    query = state.get("query", "")

    if not query:
        return {
            **state,
            "query": "",
            "context": ""
        }

    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])

    return {
        **state,
        "query": query,
        "context": context
    }

# nó: generate
def generate(state: State):
    query = state.get("query", "")
    context = state.get("context", "")
    history = state.get("history", [])

    if not query:
        return {
            **state,
            "response": "Por favor, faça uma pergunta válida."
        }

    history_text = ""
    for msg in history:
        if isinstance(msg, HumanMessage):
            history_text += f"Usuário: {msg.content}\n"
        else:
            history_text += f"Assistente: {msg.content}\n"

    prompt = f"""
Você é um especialista em aves do mundo (ornitologia).

Responda de forma:
- Clara e didática
- Baseada no contexto fornecido
- Não invente informações

Se possível, inclua:
- Nome científico
- Habitat
- Curiosidades

Histórico:
{history_text}

Contexto:
{context}

Pergunta:
{query}
"""

    response = llm.invoke(prompt)

    # memória
    history.append(HumanMessage(content=query))
    history.append(AIMessage(content=response.content))

    # limitar memória
    history = history[-10:]

    return {
        **state,
        "query": query,
        "response": response.content,
        "history": history
    }

# montar graph
builder = StateGraph(State)

builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)

builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "generate")

graph = builder.compile()