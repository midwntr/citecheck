# Chunking strategy

Chunking splits documents into passages that can be retrieved on their own.
We recommend a chunk size of 512 tokens.
Adjacent chunks overlap by 64 tokens.
The overlap preserves context across a chunk boundary, so a sentence split between two chunks still appears whole in one of them.
Each chunk stores its document id, its position in the document, and its text.
Smaller chunks improve precision for short queries, but they lose surrounding context.
