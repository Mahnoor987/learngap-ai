# Retrieval comparison

| Method | Exact quiz questions: hit@1 | hit@3 | MRR | Paraphrased questions: hit@1 | hit@3 | MRR |
|---|---|---|---|---|---|---|
| tfidf | 100% | 100% | 1.00 | 41% | 73% | 0.56 |
| lsa | 93% | 100% | 0.97 | 36% | 59% | 0.49 |
| hybrid_lsa | 93% | 100% | 0.97 | 36% | 68% | 0.53 |

15 exact and 22 paraphrased queries on the 11-lecture sample course.
Neural-embedding methods were skipped (no GEMINI_API_KEY).
The sample course is small and its slides are short, so differences between methods are small here. Real courses are harder.