from sentence_transformers import SentenceTransformer # Library to convert sentences into embeddings (numerical vectors)
import faiss # Library for fast similarity search (nearest neighbors)
import numpy as np # Standard library for array operations in Python

#Load embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")
#"all-MiniLM-L6-v2" is a small, fast pre-trained model that converts sentences into 384-dimensional vectors

#Documents
documents = [
    "I am transitioning from general programming to AI engineering and machine learning.",
    "Most of my projects are built step by step, starting from simple prototypes.",
    "I mainly work on Windows and prefer local development over cloud setups.",
    "My long-term goal is to build production-ready AI systems, not just demos.",
    "I am particularly interested in retrieval-augmented generation and agent-based workflows."
]

#Create embeddings
embeddings=model.encode(documents)
# model.encode() converts each sentence into a fixed-length numeric vector
# For example, embeddings.shape -> (4, 384) → 4 sentences, each with 384 dimensions

#Create FAISS index
dimension = embeddings.shape[1] # Get the vector dimension (384 for this model)
index=faiss.IndexFlatL2(dimension)
# IndexFlatL2 uses Euclidean (L2) distance to compare vectors
# This is a "flat" index → no compression, direct comparison

index.add(np.array(embeddings))
# Adds all vectors to the FAISS index, so we can later search for similar sentences
