from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


#reading the text file that i have provided
print("Reading rules....")
loader=TextLoader(r"/Users/kaseesgurung/Nepal_Trek_Assistant/data/trekking_rules.txt")
documents=loader.load()

#Chunking: cutting the text into small pieces
print("---Splitting into chunks-----")
splitter=RecursiveCharacterTextSplitter(chunk_size=250,chunk_overlap=25)
chunks=splitter.split_documents(documents)

#convering the text into the numbers so that the machine can understand
print("------Loading embedding model-------")
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#saving  and storing the embeddings into the database
print("----Saving and storing to database----")
db=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chorma.db"
)
print("Successfully, offline memory is ready!!!")