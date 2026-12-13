# Reranking

A reranker reorders candidate passages after the first retrieval stage.
This project reranks the top 50 candidates.
After reranking it keeps the top 5 passages.
Reranking adds about 80 milliseconds per query, and it dominates the tail latency.
A cross-encoder scores the query and the passage jointly, which is more accurate than comparing independent vectors.
