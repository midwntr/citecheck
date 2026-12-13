# Hybrid retrieval

Hybrid retrieval combines a lexical signal with a dense signal.
The lexical side catches product names, error codes, and identifiers, while the dense side catches paraphrases.
To merge the two ranked lists, this project uses reciprocal rank fusion.
Reciprocal rank fusion gives each document the sum of 1 / (k + rank) across the lists.
The reciprocal rank fusion constant k is 60 in this project.
Reciprocal rank fusion does not require the raw scores of the two retrievers to be calibrated.
