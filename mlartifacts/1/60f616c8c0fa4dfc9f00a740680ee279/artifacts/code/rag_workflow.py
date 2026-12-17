"""Answer questions using the transcript index in saved-embeddings.

Invoke graph with {"query": "..."} and read "response" from the result.
Set LANGFUSE_PROMPT_LABEL to load rag_app_system_prompt from Langfuse.
"""

import os
import sys
from hashlib import sha256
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
from langchain_text_splitters import TokenTextSplitter
from langfuse import get_client
from langgraph.graph import END, START, StateGraph
from langfuse import get_client


# load the api keys
load_dotenv()

langfuse = get_client()

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label="latest"
)

ROOT_PATH = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and not __package__:
    # Support the IDE's Run Python File command as well as module execution.
    sys.path.insert(0, str(ROOT_PATH))

from src.chunking import CHUNK_SIZE, CHUNK_OVERLAP
from src.paths import INDEX_PATH, PROCESSED_DIR as DOCS_PATH

load_dotenv(ROOT_PATH / ".env")
COLLECTION = f"rag_demo_tokens_{CHUNK_SIZE}_{CHUNK_OVERLAP}"
DEFAULT_SYSTEM_PROMPT = (
    "Answer the user's question using only the supplied context. "
    "If the answer is missing from the context, say you don't know. "
    "Answer without a preamble."
)


class RAGState(TypedDict):
    # Callers supply only the query. LangGraph merges each node's returned
    # fields into this state, keeping intermediate results available for evaluation.
    query: str
    retrieved_docs: NotRequired[list[Document]]
    context: NotRequired[str]
    messages: NotRequired[list[BaseMessage]]
    response: NotRequired[str]


def _store(*, create: bool) -> Chroma:
    # Use the same model and dimensions for documents and queries.
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(
            model="text-embedding-3-small", dimensions=1024
        ),
        persist_directory=str(INDEX_PATH),
        create_collection_if_not_exists=create,
    )


def build_vector_store() -> Chroma:
    """Persist new and edited chunks, reusing embeddings for unchanged text."""
    paths = sorted(DOCS_PATH.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No transcripts in {DOCS_PATH}")
    # Match DeepEval's splitter and default encoding.
    splitter = TokenTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    store = _store(create=True)
    existing = set(store.get(include=[])["ids"])
    current = set()
    for path in paths:
        chunks = splitter.create_documents(
            [path.read_text(encoding="utf-8")], [{"source": str(path)}]
        )
        pending = {}
        for i, chunk in enumerate(chunks):
            digest = sha256(chunk.page_content.encode()).hexdigest()
            key = f"{path.name}:{i}:{digest}"
            current.add(key)
            if key not in existing:
                pending[key] = chunk
        if pending:
            store.add_documents(list(pending.values()), ids=list(pending))
    if not current:
        raise ValueError("No chunks found in the processed transcripts.")
    # Only remove obsolete chunks after all new embeddings have been saved.
    if existing - current:
        store.delete(ids=list(existing - current))
    return store


def load_vector_store() -> Chroma:
    """Open the saved collection without embedding any transcripts."""
    if not (INDEX_PATH / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"No index at {INDEX_PATH}. Run python -m src.app.rag_workflow")
    return _store(create=False)


@lru_cache(maxsize=1)
def get_retriever() -> VectorStoreRetriever:
    """Reuse the saved collection for each new query."""
    vector_store = load_vector_store()
    # Limit context to the three closest chunks. Similarity alone does
    # not guarantee that any of them contains the answer.
    return vector_store.as_retriever(search_kwargs={"k": 3})


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    load_dotenv(ROOT_PATH / ".env")
    return ChatOpenAI(model=os.getenv("RAG_GENERATION_MODEL") or "gpt-5.4-mini")


def get_system_prompt() -> str:
    load_dotenv(ROOT_PATH / ".env")
    label = os.getenv("LANGFUSE_PROMPT_LABEL")
    # An unset or empty label selects the local prompt. Errors fetching a
    # labeled prompt propagate so a failed lookup is visible during evaluation.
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
    # Keep source metadata in retrieved_docs for inspection. Only the chunk
    # text goes into the context sent to the model.
    return {
        "retrieved_docs": retrieved_docs,
        "context": "\n\n".join(doc.page_content for doc in retrieved_docs),
    }


def augmentation(state: RAGState) -> dict:
    """Combine the system instructions, context, and question into messages."""
    # A concrete SystemMessage keeps braces in the instructions literal.
    # Only the human message has placeholders for the context and question.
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
    # Skip the model call when retrieval yields no usable text.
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

if __name__ == "__main__":
    print(f"Checking {COLLECTION} at {INDEX_PATH} ...", flush=True)
    store = build_vector_store()
    print(f"Ready. {len(store.get(include=[])['ids'])} chunks in {COLLECTION}.")
