from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

import streamlit as st


def get_embeddings_model():
    embedding = HuggingFaceEndpointEmbeddings(model="BAAI/bge-m3")
    return embedding


def get_existing_vectorstore(index_name):
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=get_embeddings_model()
    )
    return vectorstore


def get_retriever(index_name='hydorm-html', filter={'student':'domestic'}):
    index_name = index_name
    database = get_existing_vectorstore(index_name)
    retriever = database.as_retriever(search_kwargs={'k':4, 'filter':filter})
    return retriever


def get_llm(model='gemini-2.5-flash', temperature=0.1):
    llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature)
        
    return llm


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if "store" not in st.session_state:
        st.session_state.store = {}
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]


def get_history_retriever(index_name, filter):
    llm = get_llm()
    retriever = get_retriever(index_name, filter)
    
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    return history_aware_retriever



def get_ai_response(user_message, index_name='hydorm-html', filter={'student':'domestic'}):
    retriever = get_retriever(index_name, filter)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
                """You are a professional assistant for 'Hanyang university's residence'-related question-answering.
                Use the following pieces of retrieved context to answer the question.
                1. If you don't know the answer, just say that you don't know.
                2. **Translation**: If the `#Context` is in Korean but the `#Question` is in English or other language, you MUST translate the answer into the language of the question.
                3. Be kind and use emoji once.
                4. Keep the answer short (2-4 sentences). Use bullet points if necessary.

                #Context:
                {context}
                """),
            MessagesPlaceholder("chat_history"),
            ("human", "#Question:\n{input}\n\n#Answer:"),
        ]
    )

    history_aware_retriever = get_history_retriever(index_name, filter)
    question_answer_chain = create_stuff_documents_chain(llm, prompt)

    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    ).pick('answer')
    
    ai_response = chain.stream(
        {
            "input": user_message
        },
        config={
            "configurable": {"session_id": "abc123"}
        },
        )

    return ai_response