# Chunking: an alternative recommendation

A second team recommends a chunk size of 256 tokens instead of longer ones.
They use an overlap of 32 tokens between adjacent chunks.
They argue that smaller chunks improve retrieval precision because each vector describes less material.
On their short-query benchmark they report 18 percent higher recall with the smaller chunks.
Their benchmark uses queries of five words or fewer, so the result may not transfer to long questions.
