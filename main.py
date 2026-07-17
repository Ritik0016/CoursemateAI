#query embedding
#load vector store
#Convert the Vector Store into a Retriever
#invoke the retriever with query embedding and save the result 
#chat prompt template
#invoke llm


from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings
# pyrefly: ignore [missing-import]
from langchain_chroma import Chroma
# pyrefly: ignore [missing-import]
from langchain_core.prompts import ChatPromptTemplate
# pyrefly: ignore [missing-import]
from langchain_mistralai import ChatMistralAI

load_dotenv()

#query embeddings
embedding_model =  HuggingFaceEndpointEmbeddings(repo_id="sentence-transformers/all-MiniLM-L6-v2")

#load vector store
vector_store = Chroma(
    embedding_function=embedding_model,
    collection_name="coursemate",
    persist_directory="./dbChroma", 
)

#Convert the Vector Store into a Retriever
retriever = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs={
        "k": 5,
        "fetch_k":10,
        "lambda_mult" :0.7
    }
)

#chat prompt template 
template = ChatPromptTemplate([("system","""You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),("human",    """Context:
{context}

Question:
{question}
""")])


chat_model = ChatMistralAI(model="mistral-small-latest")

print("--------CoursemateAI is ready to answer your questions!--------")
print("Type 0(Zero) to quit")
while True:
    query = input("\n\nYou: ")
    if(query == "0"):
        print("Thank you for using CoursemateAI")
        break
    else:

        docs = retriever.invoke(query)

        context = ""
        for i in docs:
            context = context + i.page_content + "\n\n"

        # print("\n" + "=" * 100)
        # print("RETRIEVED CONTEXT")
        # print("=" * 100)
        # print(context)
        # print("=" * 100)

        final_prompt = template.invoke({
            "context": context,
            "question": query
            })

        response = chat_model.invoke(final_prompt)
        
        print(f"\nAI: {response.content}")