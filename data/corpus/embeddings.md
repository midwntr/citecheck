# Dense retrieval with hashed vectors

Dense retrieval embeds text into vectors and compares them by cosine similarity.
This project builds hashed vectors with 512 dimensions so the baseline has no model dependency.
Each vector is L2-normalized before the similarity is computed.
Hashing maps features to buckets, so unrelated features can collide.
A collision adds noise to the similarity score and can pull an unrelated document up the ranking.
A real embedding model can replace the hashed index without changing the retriever interface.
