# 🦜 Assistente de Aves com RAG

Projeto de Inteligência Artificial utilizando **RAG (Retrieval-Augmented Generation)** para responder perguntas sobre aves com base em dados da Wikipedia.

---

## 🚀 Demonstração

O usuário pode fazer perguntas como:

- "Qual é o habitat do tucano?"
- "Me fale sobre a águia-careca"
- "Quais são as características das aves?"

E o sistema responde com base em contexto real, evitando alucinações.

---

## 🧠 Como funciona

O projeto utiliza o padrão **RAG**, que combina:

1. **Busca semântica** (embeddings)
2. **Recuperação de contexto relevante**
3. **Geração de resposta com LLM**

### 🔄 Fluxo:

- Pergunta do usuário
- Busca no banco vetorial (ChromaDB)
- Recupera trechos da Wikipedia
- Envia contexto + pergunta para o modelo
- Gera resposta contextualizada

---

## 🛠️ Tecnologias utilizadas

- **Python**
- **LangChain**
- **LangGraph**
- **OpenAI / OpenRouter**
- **ChromaDB (Vector Store)**
- **Streamlit (Interface)**

---

## 📂 Estrutura do projeto
- app.py (Interface com Streamlit)
- rag_graph.py (Pipeline RAG com LangGraph)
- chroma_db/ (Banco vetorial - ignorado com o git)
- .env (Variáveis de ambiente - ignorado com o git)
- README.md

---
## ⚙️ Como rodar o projeto

### 1. Clone o repositório

```bash
git clone https://github.com/lorranealocruz/mini-rag.git
cd mini-rag
```
### 2. Crie o ambiente virtual
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```
### 3. Instale as dependências
```bash
pip install -r requirements.txt
```
### 4. Configure o .env
Crie um arquivo .env na raiz:
```bash
OPENROUTER_API_KEY=suachaveaqui
```
### 5. Execute a aplicação
```bash
streamlit run app.py
```
---
## 💡 Diferenciais do projeto

- Uso de RAG para evitar alucinações
- Integração com LangGraph (arquitetura moderna)
- Memória de conversa
- Dados reais da Wikipedia
- Separação clara entre UI e pipeline de IA
---
## 👩‍💻 Autora

Projeto desenvolvido por **Lorrane Aló Cruz**, como parte do aprendizado em IA e RAG para respostas inteligentes.

