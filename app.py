import streamlit as st
from rag_graph import graph

st.set_page_config(page_title="🦜Assistente de Aves", layout="wide")

st.title("🦜Assistente Especialista em Aves do Mundo🌎")

if st.button("🧹 Limpar conversa"):
    st.session_state.history = []
    st.rerun()

# memória do chat
if "history" not in st.session_state:
    st.session_state.history = []

# input do usuário
query = st.chat_input("Pergunte sobre aves...")

# execução do graph
if query and query.strip():
    state = {
        "query": query,
        "history": st.session_state.history,
        "context": "",
        "response": ""
    }

    result = graph.invoke(state)

    # atualizar memória
    st.session_state.history = result.get("history", [])

# exibir histórico
for msg in st.session_state.history:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    elif msg.type == "ai":
        with st.chat_message("assistant"):
            st.write(msg.content)