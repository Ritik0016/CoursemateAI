#load document
#split document
#create document embeddings 
#stores in vector db

# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import PyPDFLoader
# pyrefly: ignore [missing-import
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEndpointEmbeddings
# pyrefly: ignore [missing-import]
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

#Document Loader
data = PyPDFLoader("deeplearning.pdf")
docs = data.load()


#Split Document
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=200,
    separators = ["\n\n", "\n", ".", " "]
)

splitted_docs = splitter.split_documents(docs)


#embeddings
embedding_model = HuggingFaceEndpointEmbeddings(repo_id="sentence-transformers/all-MiniLM-L6-v2")

#Vector Store(creating embeddings of splitted_docs using Embeddings and save it in ./dbChroma)
vector_store = Chroma.from_documents(
    documents = splitted_docs,
    embedding = embedding_model,
    collection_name="coursemate",
    persist_directory = "./dbChroma"
    )