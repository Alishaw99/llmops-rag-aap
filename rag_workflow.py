"""Answer questions using the transcript index built by rag-app.ipynb.

Invoke graph with {"query": "..."} and read "response" from the result.
Set LANGFUSE_PROMPT_LABEL to load rag_app_system_prompt from Langfuse.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langfuse import get_client
from langgraph.graph import END, START, StateGraph

ROOT_PATH = Path(__file__).resolve().parent
INDEX_PATH = ROOT_PATH / "saved-embeddings"
DEFAULT_SYSTEM_PROMPT = (
    "Answer the user's question using only the supplied context. "
    "If the answer is missing from the context, say you don't know. "
    "Answer without a preamble."
)


class RAGState(TypedDict):
    query: str
    retrieved_docs: NotRequired[list[Document]]
    context: NotRequired[str]
    messages: NotRequired[list[BaseMessage]]
    response: NotRequired[str]


@lru_cache(maxsize=1)
def get_retriever() -> VectorStoreRetriever:
    """Open the existing Chroma index with the notebook's embedding settings."""
    if not (INDEX_PATH / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"Chroma index missing at {INDEX_PATH}. Build it in rag-app.ipynb first."
        )

    load_dotenv(ROOT_PATH / ".env")
    vector_store = Chroma(
        collection_name="rag_demo",
        embedding_function=OpenAIEmbeddings(
            model="text-embedding-3-small", dimensions=1024
        ),
        persist_directory=str(INDEX_PATH),
        create_collection_if_not_exists=False,
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    load_dotenv(ROOT_PATH / ".env")
    return ChatOpenAI(model="gpt-5-mini")


def get_system_prompt() -> str:
    load_dotenv(ROOT_PATH / ".env")
    label = os.getenv("LANGFUSE_PROMPT_LABEL")
    if label:
        return get_client().get_prompt(
            name="rag_app_system_prompt", type="text", label=label
        ).prompt
    return DEFAULT_SYSTEM_PROMPT


def retrieve(state: RAGState) -> dict:
    """Retrieve documents and combine their text into model context."""
    query = state["query"].strip()
    if not query:
        raise ValueError("The query must contain text.")

    retrieved_docs = get_retriever().invoke(query)
    return {
        "retrieved_docs": retrieved_docs,
        "context": "\n\n".join(doc.page_content for doc in retrieved_docs),
    }


def augmentation(state: RAGState) -> dict:
    """Combine the system instructions, context, and question into messages."""
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=get_system_prompt()),
            ("human", "Context:\n{context}\n\nQuestion:\n{query}"),
        ]
    )
    return {
        "messages": prompt.format_messages(context=state["context"], query=state["query"])
    }


def generation(state: RAGState) -> dict:
    """Return the model's answer as text."""
    if not state["context"].strip():
        return {"response": "I don't know."}

    chain = get_llm() | StrOutputParser()
    return {"response": chain.invoke(state["messages"])}


graph_builder = StateGraph(RAGState)
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)
graph_builder.add_edge(START, "retrieve")
graph_builder.add_edge("retrieve", "augmentation")
graph_builder.add_edge("augmentation", "generation")
graph_builder.add_edge("generation", END)
graph = graph_builder.compile()
