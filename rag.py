def retrive(query, model, index, documents, k=2):
    query_embedding=model.encode([query]) # Convert the query sentence into an embedding (vector)

    distances, indices = index.search(query_embedding, k)
    # Search the FAISS index for the k most similar vectors
    # distances: how far each vector is from the query (smaller = more similar)
    # indices: the positions of the closest vectors in the original documents list

    return [documents[i] for i in indices[0]]
    # Return the actual documents corresponding to the closest vectors