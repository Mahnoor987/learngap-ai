# LearnGap AI: evaluation

## 1. Concepts, prerequisites and linking (sample course, 11 lectures)

- Concepts found: 12 (true lectures: 11)
- Prerequisite edges: precision 0.79, recall 0.69, F1 0.73
- Question linked to the right concept: top-1 100%, top-2 100%
- Retrieval: right lecture in the top 3 results for 100% of questions

## 2. Root-cause diagnosis vs naive baseline (simulated students with planted gaps)

| Setting | Root-cause top-1 | Naive top-1 | Root-cause precision@k | Naive precision@k |
|---|---|---|---|---|
| true graph, ~1.5 items/topic | 60% | 27% | 53% | 26% |
| inferred graph, ~1.5 items/topic | 43% | 29% | 43% | 29% |
| true graph, ~3 items/topic | 67% | 26% | 60% | 27% |
| inferred graph, ~3 items/topic | 52% | 27% | 50% | 28% |
| true graph, ~6 items/topic | 71% | 22% | 67% | 24% |
| inferred graph, ~6 items/topic | 50% | 25% | 52% | 28% |

## 3. Next-response prediction (simulated learners)

**BKT-like learners**

| Estimator | AUC | Log loss |
|---|---|---|
| global mean | 0.500 | 0.659 |
| running accuracy | 0.672 | 0.656 |
| Bayesian Beta (recency) | 0.688 | 0.647 |
| BKT (fitted) | 0.744 | 0.572 |

**gradual-growth learners**

| Estimator | AUC | Log loss |
|---|---|---|
| global mean | 0.500 | 0.552 |
| running accuracy | 0.671 | 0.617 |
| Bayesian Beta (recency) | 0.695 | 0.593 |
| BKT (fitted) | 0.792 | 0.455 |

## 4. Calibration of the 90% interval

| Evidence | Coverage of true mastery |
|---|---|
| 1 graded item(s) | 95% |
| 2 graded item(s) | 95% |
| 4 graded item(s) | 95% |

Simulated data tests the algorithms, not real learners. The sample course is small and clean, so real course material will score lower.