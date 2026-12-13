# LearnGap AI

A study companion that reads *your own* course material (slides, quizzes, assignments, exams),
finds the concepts and how they depend on each other, estimates how well you know each one,
finds the root cause behind your weak topics, builds a study plan weighted by your grading
scheme, and answers questions from your slides with the source shown.

## Set up on Windows (about 10 minutes)

1. Unzip this folder to `C:\learngap` (so `app.py` is directly inside it).
2. Double-click **setup.bat**. It creates a private Python environment and installs everything.
3. Open the new file **.env** in Notepad. After `GEMINI_API_KEY=` paste your own key, save and close.
   The app also works without a key (offline mode), but explanations, smarter quizzes and chat need it.
4. Double-click **run.bat**. Your browser opens the app.


## Sample data

*My Courses > Load the 3 sample courses* builds three synthetic courses in a few seconds: **Machine Learning**,
**Tools and Techniques** and **Statistical and Mathematical Methods**. Each has lecture material in mixed formats
(PowerPoint, PDF notes, HTML pages, a Jupyter notebook), a course outline with grading weights, and graded quizzes,
an assignment and a midterm with marks, plus an exam date. Each sample student has a planted gap (derivatives, SQL,
probability) so you can watch the root-cause analysis find it. The files are in [`sample_data/`](sample_data); nothing
in them is real course material or real marks.


## Design choices

**Why there is no vector database (ChromaDB).** The search keeps every chunk's vector in memory and compares a question
with all of them in one matrix multiplication. For one student's courses (a 400-page book is about 800 to 1,500 chunks)
that takes a few milliseconds, builds in a fraction of a second and needs no extra service, so a vector database would
add a dependency and a second copy of the data without a visible speed-up. Embeddings are cached on disk, so they are
not recomputed. A vector store such as ChromaDB would pay off with hundreds of thousands of chunks, several students
sharing one index, or an index that must update without rebuilding; it is listed as future work and the retriever is
a separate module, so it could be swapped in later.

**Everything works without an API key.** Reading files, topic discovery, the prerequisite graph, mastery, the study plan
and search use no language model. Without a key, Ask LearnGap quotes the best-matching sentences from the student's own
slides with their sources instead of writing a new answer.

## Using it
1. **My Courses** > *Load the 3 sample courses* to see everything working straight away.
2. For your own courses, either upload files on the *Files* tab, or put each course in its own folder
   inside `materials\` (for example `materials\Machine Learning\...`) and press
   *Import course folders from the materials folder*.
3. On *Grading setup* enter each course's components and weights (from the course outline).
4. On *Enter marks* type the marks for each quiz, assignment and exam you uploaded.
5. **Dashboard** ranks your courses by marks at risk. **Learning Analysis** shows topic grades,
   the root cause and the prerequisite map. **My Learning Path** builds the day-by-day plan.
   **Assessments** runs short checks written from your slides. **Ask LearnGap** is the assistant.

Scanned pages and photos are read by Gemini when a key is set. Always check extracted text and marks.

## First run for a new user
There is no LearnGap account or login: it runs on your own computer and keeps your data in the `data` folder.
- **Start:** open **My Courses** and create a course, load the 3 sample courses, or import folders from `materials\`.
- **Gemini key (optional):** put your own free key in `.env` for explanations, smarter quizzes, chat and reading scans.
  Without it LearnGap works offline.
- **Google Classroom (optional):** follow `SETUP_GOOGLE.md` once to create your own `credentials.json`, then press
  *Connect Google Classroom*. Google shows its own sign-in page and LearnGap only gets read-only access.
- Your `.env`, `credentials.json`, `data\` and `materials\` are never part of the code and are never uploaded.

## How it works
| Step | Method | File |
|---|---|---|
| Read PDF, PPTX, DOCX, images | pdfplumber, python-pptx, python-docx, Gemini vision | `ingest.py` |
| Find concepts | TF-IDF + SVD embeddings, KMeans with silhouette-chosen k | `concepts.py` |
| Infer prerequisites | topic similarity + lecture order + vocabulary asymmetry | `concepts.py` |
| Link questions to concepts | cosine similarity to concept centroids | `concepts.py`, `pipeline.py` |
| Estimate mastery | Bayesian Beta model with recency decay, 90% credible intervals; BKT for answer sequences | `mastery.py` |
| Root cause | weak concept with no weak prerequisite, ranked by downstream impact | `diagnose.py` |
| Grade outlook and plan | weighted standing, needed score, marks at risk, greedy scheduler | `planner.py` |
| Assistant | tool-using agent: search, mastery, ranking, plan, quiz | `assistant.py` |

Mastery bands: Strong 85%+, Proficient 70-85%, Developing 50-70%, Weak below 50%.
"Not enough evidence" appears when there is almost no graded work for a topic.

## Tests and evaluation
```
.venv\Scripts\activate
python -m pytest tests
python -m learngap.evaluate
```
The second command writes `results\evaluation.md` (also included in this folder).

## Limits to be aware of
- Concept discovery is statistical and can split or merge topics; use *Rebuild concepts* on the Concepts tab.
- Estimates from only a few graded items are wide and flagged as low confidence.
- The simulated evaluation tests the algorithms, not real learners.
- Without a Gemini key the assistant is extractive (it shows matching slides) instead of conversational.
- Your files stay on your computer. With a key set, text sent to Gemini leaves it; on Google's free tier it may be used to improve its products.
