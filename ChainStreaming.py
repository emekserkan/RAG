# Create Chain Streaming

import os
from dotenv import load_dotenv
from langchain import hub
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Formating the document
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("MODEL_NAME"),
    temperature=float(os.getenv("TEMPERATURE")),
)

# Always set a user agent to avoid errors
headers = {
    "User-Agent": "Mozilla/5.0 (ChatGPT Web Scraper Example)"
}

# Give a valid URL list
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/"
]

loader = WebBaseLoader(
    web_paths=urls,
    header_template=headers
)

docs = loader.load()

# Split the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits=text_splitter.split_documents(docs)

# Embed the Vector Store
vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

# Retrieve from Vector Store
retriever = vectorstore.as_retriever()

# RAG Prompt
# prompt = hub.pull("rlm/rag-prompt")
prompt = ChatPromptTemplate.from_template (
    """ You are an assistant for question-answering tasks.
        Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know.
        Use five sentences maximum and keep the answer concise.)
        Question: {question}
        Context: {context}
        Answer:
    """
)

#Chain Creation
rag_chain =  (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


if __name__ == "__main__":
    for chunk in rag_chain.stream("What is task decomposition?"):
        print(chunk, end="", flush=True)

