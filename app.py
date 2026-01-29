from ingest import model, index, documents
from rag import retrive
from llm import ask_llm

question = "What kind of AI systems do I want to focus on long term?"

context = retrive(question, model, index, documents)
answer = ask_llm(context, question)

print("DOCUMENTS:")
for doc in documents:
    print("-", doc)

print("\nQUESTION:")
print(question)

print("\nANSWER:")
print(answer)