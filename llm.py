from transformers import pipeline # Import the Hugging Face pipeline function

# Create a text-generation pipeline using the Falcon 7B Instruct model
generator = pipeline(
    "text-generation",  # Specify that we want text generation
    model="tiiuae/falcon-7b-instruct", # The pre-trained model to use
    device=-1  # -1 = CPU
)

def ask_llm(context,question):

    # Build the prompt string that will be sent to the LLM
    prompt = f"""You are a helpful AI assistant.
    
Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    result = generator(prompt, max_length=200, do_sample=True, temperature=0.7)
    # Generate a text response from the model
    # max_length=200 limits the generated text to 200 tokens
    # do_sample=True enables randomness in generation (answers are not always identical)

    text = result[0]['generated_text']
    # Extract the generated text from the result and return it

    return text.split("Answer:")[-1].strip()