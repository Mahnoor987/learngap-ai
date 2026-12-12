"""Two more synthetic sample courses, so the demo shows three courses side by side.

Everything here is written for the demo: none of it is real course material or real marks.
The lecture content is spread over different file types (PowerPoint, PDF notes, HTML pages and a notebook)
so the readers and the chunking get exercised the way a real folder would.

Courses
  * Tools and Techniques (sample): the data science toolbox. The sample student is comfortable with the
    shell and Git but shaky on SQL, and that gap carries into data cleaning.
  * Statistical and Mathematical Methods (sample): the student is fine with calculus and linear algebra but
    weak on probability, and that gap carries into sampling, estimation and hypothesis testing.
"""
from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------------------------------
# Tools and Techniques
# ---------------------------------------------------------------------------------------------------
TT_NAME = "Tools and Techniques (sample)"

# (topic title, file format, [paragraphs])
TT_LECTURES = [
    ("The command line and the shell", "pptx", [
        "The shell is a text interface to the operating system. A command such as ls lists a directory, cd changes the working directory and pwd prints the current path. Paths can be absolute or relative to the working directory.",
        "Commands are combined with pipes: the pipe operator sends the output of one command into the input of the next. Redirection with the greater-than sign writes output to a file. Tools such as grep search text and wc counts lines.",
        "A shell script is a text file of commands. Environment variables such as PATH tell the shell where to find programs. File permissions control who may read, write or execute a script.",
    ]),
    ("Git and version control", "pptx", [
        "Version control records the history of a project. Git stores snapshots called commits. A repository holds the commits, and the working tree holds the files you edit. Staging with git add chooses what goes into the next commit. Run every Git command from the shell, in the working directory of the project.",
        "A branch is a movable pointer to a line of commits. Create a branch for a new feature, commit on it, then merge it back. A merge conflict happens when two branches change the same lines and the author must resolve it by hand.",
        "A remote repository on GitHub lets a team share work. Push uploads commits and pull downloads them. A pull request asks the team to review a branch before it is merged. A gitignore file keeps secrets and data files out of the repository.",
    ]),
    ("Python environments and packages", "pdf", [
        "A virtual environment is an isolated copy of the Python interpreter with its own installed packages. Create one with the venv module and activate it before installing anything, so projects do not break each other. You activate the environment from the shell with a command, and the path to the interpreter changes.",
        "The pip tool installs packages from the package index. A requirements file lists the package names and versions a project needs, so another person can recreate the same environment with one command.",
        "Pinning versions makes an environment reproducible. Dependency conflicts appear when two packages need incompatible versions of a third. Conda is an alternative environment manager that also installs non-Python libraries.",
    ]),
    ("NumPy and pandas for data wrangling", "ipynb", [
        "NumPy provides the n-dimensional array. Arrays hold one data type, support vectorised arithmetic without loops, and use broadcasting to combine arrays of different shapes. Slicing and boolean masks select elements. Install NumPy and pandas with pip inside the virtual environment, and import them at the top of the notebook.",
        "pandas builds the DataFrame on top of NumPy: a table with labelled columns and an index. Select columns by name, filter rows with a condition, and use loc and iloc for label and position based access.",
        "The groupby operation splits a DataFrame into groups, applies an aggregation such as the mean or the count, and combines the results. Merge joins two DataFrames on a key column, and concat stacks them.",
    ]),
    ("SQL queries and joins", "html", [
        "SQL is the language of relational databases. A SELECT statement chooses columns, FROM names the table and WHERE filters rows. ORDER BY sorts the result and LIMIT keeps only the first rows.",
        "A join combines rows from two tables that share a key. An INNER JOIN keeps only matching rows, while a LEFT JOIN keeps every row of the left table and fills missing matches with NULL. A foreign key links a row to a primary key in another table.",
        "GROUP BY collapses rows into groups for aggregate functions such as COUNT, SUM and AVG. HAVING filters groups after aggregation, whereas WHERE filters rows before it. A subquery nests one SELECT inside another.",
    ]),
    ("Data cleaning and missing values", "pdf", [
        "Real data is messy. Data cleaning finds and fixes duplicate rows, inconsistent spelling, wrong data types and impossible values. Always keep the raw file untouched and clean a copy. In pandas you clean a DataFrame with drop_duplicates and astype, and in SQL with a WHERE clause on the table.",
        "Missing values appear as NULL in SQL and NaN in pandas. You can drop rows with missing values, or impute them with the mean, the median or a model. The choice depends on why the values are missing and how many there are. A SQL query with IS NULL finds them, and the pandas method fillna imputes them in a DataFrame.",
        "Outliers are values far from the rest. Detect them with the interquartile range or a z-score, then decide whether they are errors or real. Cleaning steps should be written as code so they can be repeated on new data.",
    ]),
    ("Data visualisation", "pptx", [
        "A chart should answer one question. Choose the chart type from the data: a line chart for change over time, a bar chart to compare categories, a histogram for the distribution of one variable and a scatter plot for the relationship between two.",
        "Matplotlib draws figures with axes, labels and a title. Seaborn builds statistical charts on top of it with fewer lines of code. Always label axes with units and avoid misleading truncated axes. Pass a pandas DataFrame column to the plot function, and install matplotlib with pip first.",
        "Colour should carry meaning. Use a sequential palette for ordered values and a categorical palette for groups, and keep it readable for people with colour blindness. Remove clutter such as heavy gridlines and three dimensional effects.",
    ]),
    ("APIs and web scraping", "html", [
        "An API lets one program talk to another over HTTP. A request names a URL, a method such as GET and optional parameters; the server answers with a status code and a body, usually JSON. A status of 200 means success and 404 means not found. The response is usually parsed into a Python dictionary, and pip installs the requests package.",
        "Many APIs need an API key or OAuth to identify the caller. Keys are secrets and must never be committed to a repository. Rate limits restrict how many requests are allowed per minute.",
        "Web scraping extracts data from HTML pages when no API exists. A parser such as BeautifulSoup finds elements by tag and class. Check the robots file and the terms of use first, and be polite by slowing down requests.",
    ]),
    ("Reproducible notebooks and pipelines", "pdf", [
        "A Jupyter notebook mixes code, output and explanation in cells. Notebooks are good for exploration but hide state: running cells out of order can give results nobody can reproduce. Restart the kernel and run all cells before sharing.",
        "A pipeline is a sequence of steps from raw data to result, each reading files and writing files. Moving working code out of the notebook into functions and scripts makes the pipeline testable and repeatable. Commit each step to Git, run the scripts from the shell, and keep the cleaning code in the pipeline.",
        "Reproducibility means another person can get the same result. Fix random seeds, record package versions in a requirements file, keep configuration separate from code and describe the steps in a README. Commit the requirements file to the Git repository and ignore the data folder.",
    ]),
]

TT_PREREQS = [
    ("The command line and the shell", "Git and version control"),
    ("The command line and the shell", "Python environments and packages"),
    ("Python environments and packages", "NumPy and pandas for data wrangling"),
    ("NumPy and pandas for data wrangling", "Data cleaning and missing values"),
    ("SQL queries and joins", "Data cleaning and missing values"),
    ("NumPy and pandas for data wrangling", "Data visualisation"),
    ("Python environments and packages", "APIs and web scraping"),
    ("Git and version control", "Reproducible notebooks and pipelines"),
    ("Data cleaning and missing values", "Reproducible notebooks and pipelines"),
]

# (file, component, [(question, marks)]) -- the first line of each question uses the topic's own words
TT_ASSESSMENTS = {
    "Quiz 1.pdf": ("Quizzes", [
        ("Use the shell to list a directory, change into it and print the current path. Name the command for each step.", 3),
        ("Explain how a pipe and redirection are used to send the output of grep to a file.", 4),
        ("Describe what a commit, a branch and the staging area are in Git.", 4),
    ]),
    "Quiz 2.pdf": ("Quizzes", [
        ("Write a SQL SELECT statement with a WHERE clause and ORDER BY that returns the ten highest values of a column.", 4),
        ("Explain the difference between an INNER JOIN and a LEFT JOIN with a short example using a primary key and a foreign key.", 5),
        ("Why is a virtual environment created before installing packages with pip?", 3),
    ]),
    "Assignment 1.pdf": ("Assignments", [
        ("Load a CSV into a pandas DataFrame, filter the rows with a condition and compute the mean per group with groupby.", 8),
        ("Write a SQL query with GROUP BY, COUNT and HAVING, and explain the difference between WHERE and HAVING.", 7),
        ("Describe how you would handle missing values and outliers in a dataset, and which method you would use to impute them.", 5),
    ]),
    "Midterm.pdf": ("Midterm", [
        ("Resolve a merge conflict between two Git branches and explain what a pull request is for.", 6),
        ("Write a SQL query that joins two tables and aggregates with GROUP BY. Explain what a LEFT JOIN returns for rows without a match.", 8),
        ("Explain why a NaN in pandas and a NULL in SQL need care when cleaning data, and give two ways to treat them.", 6),
        ("Choose the right chart type for the distribution of one variable and for change over time, and say what to label.", 5),
    ]),
}
TT_MARKS = {  # strong on the shell, Git and pandas, weak on SQL and the cleaning that depends on it
    "Quiz 1.pdf": {"Q1": 3, "Q2": 3.5, "Q3": 4},
    "Quiz 2.pdf": {"Q1": 1.5, "Q2": 2, "Q3": 3},
    "Assignment 1.pdf": {"Q1": 7, "Q2": 3, "Q3": 2.5},
    "Midterm.pdf": {"Q1": 5.5, "Q2": 3.5, "Q3": 2.5, "Q4": 4.5},
}
TT_COMPONENTS = [("Quizzes", 15, 4), ("Assignments", 25, 3), ("Midterm", 20, 1), ("Final exam", 40, 1)]
TT_EXAM_IN_DAYS = 12

# ---------------------------------------------------------------------------------------------------
# Statistical and Mathematical Methods
# ---------------------------------------------------------------------------------------------------
SM_NAME = "Statistical and Mathematical Methods (sample)"

SM_LECTURES = [
    ("Calculus review: limits, derivatives and integrals", "pptx", [
        "A limit describes the value a function approaches. The derivative is the limit of the difference quotient and gives the slope of a curve. The integral is the area under a curve and reverses differentiation.",
        "Rules of differentiation include the power rule, the product rule and the chain rule. A function has a maximum or minimum where its derivative is zero, and the second derivative tells which one. Calculus is the tool for continuous probability and likelihoods later in the course.",
        "Definite integrals compute accumulated quantity between two bounds. Integration by substitution reverses the chain rule. These tools are needed later for probability density functions and likelihoods. The area under a probability density function is a probability, and the expectation is an integral.",
    ]),
    ("Linear algebra: matrices and eigenvalues", "pdf", [
        "A matrix represents a linear map. Matrix multiplication composes maps, and the inverse of a matrix undoes it when the determinant is not zero. Systems of linear equations are written as a matrix equation.",
        "An eigenvector of a matrix keeps its direction when the matrix is applied, and the eigenvalue is the factor by which it is stretched. Symmetric matrices have real eigenvalues and orthogonal eigenvectors.",
        "Principal component analysis uses the eigenvectors of the covariance matrix to find directions of largest variance. The singular value decomposition generalises the idea to any matrix.",
    ]),
    ("Probability and random variables", "pptx", [
        "Probability measures how likely an event is, from zero to one. The sample space is the set of all outcomes and an event is a subset of it. The probability of the union of disjoint events is the sum of their probabilities.",
        "Conditional probability is the probability of A given B. Two events are independent when knowing one does not change the probability of the other. Bayes theorem reverses a conditional probability using the prior.",
        "A random variable maps outcomes to numbers. A discrete variable has a probability mass function; a continuous variable has a density whose integral over an interval gives a probability. The integral of the density of a continuous random variable over an interval gives a probability.",
    ]),
    ("Common distributions: binomial, Poisson and normal", "html", [
        "The binomial distribution counts the successes in n independent trials, each with success probability p. The Poisson distribution counts rare events in a fixed interval and is described by one rate parameter. Each trial is an independent event with a probability, and the random variable counts the successes.",
        "The normal distribution is the bell curve, set by its mean and standard deviation. About 68 percent of values lie within one standard deviation of the mean and 95 percent within two. Its expectation is the mean and its variance is the squared standard deviation, and its density is integrated to find probabilities.",
        "A z-score converts a value to standard deviations from the mean, so any normal variable can be compared with the standard normal table. The uniform and exponential distributions model equal likelihood and waiting times.",
    ]),
    ("Expectation, variance and covariance", "pdf", [
        "The expectation is the probability weighted average of a random variable. Expectation is linear: the expectation of a sum is the sum of the expectations, even without independence. It applies to every random variable, discrete or continuous, and for a continuous one it is an integral of the density.",
        "The variance measures the spread around the expectation, and the standard deviation is its square root. The variance of a sum of independent variables is the sum of the variances.",
        "Covariance measures how two variables move together, and the correlation coefficient rescales covariance to lie between minus one and one. Zero correlation does not imply independence.",
    ]),
    ("Sampling and the central limit theorem", "html", [
        "A sample is a subset drawn from a population. Random sampling keeps the sample representative, while a biased sampling method gives misleading results. The sample mean is itself a random variable. The sample mean has an expectation and a variance, and with independent draws the variance of the mean shrinks.",
        "The law of large numbers says the sample mean approaches the population mean as the sample grows. The standard error is the standard deviation of the sample mean and shrinks with the square root of the sample size.",
        "The central limit theorem says the distribution of the sample mean becomes approximately normal for large samples, whatever the shape of the population. This lets us use the normal distribution for inference. It rests on the normal distribution, the variance of a sum and the expectation of the sample mean.",
    ]),
    ("Point estimation and maximum likelihood", "pptx", [
        "An estimator is a rule that computes a parameter estimate from a sample. A good estimator is unbiased, meaning its expectation equals the true parameter, and has small variance. Its bias is a difference of expectations and its variance comes from the sampling distribution of the sample.",
        "The likelihood is the probability of the observed data viewed as a function of the parameter. Maximum likelihood chooses the parameter value that makes the data most likely; in practice we maximise the log likelihood by setting its derivative to zero. It uses the probability density of the distribution and the derivative of the log likelihood, which is a calculus step.",
        "For a normal sample the maximum likelihood estimate of the mean is the sample mean. The method of moments is a simpler alternative that matches sample moments to population moments.",
    ]),
    ("Confidence intervals and hypothesis testing", "pdf", [
        "A confidence interval gives a range of plausible values for a parameter. A 95 percent interval is built so that 95 percent of intervals made this way contain the true value. It uses the standard error and a critical value from the normal or t distribution. It relies on the central limit theorem for the sampling distribution of the mean and the normal distribution for the critical value.",
        "A hypothesis test compares a null hypothesis with an alternative. The test statistic measures how far the data are from the null, and the p-value is the probability of a result at least this extreme if the null is true. The p-value is a tail probability of the sampling distribution under the null, using the standard error.",
        "A type one error rejects a true null hypothesis and its probability is the significance level alpha. A type two error fails to reject a false null. The t-test compares means and the chi-square test compares counts.",
    ]),
    ("Correlation and simple linear regression", "ipynb", [
        "Simple linear regression fits a line y equals a plus b x to paired data. The least squares method chooses the slope and intercept that minimise the sum of squared residuals. Its slope is the covariance of x and y divided by the variance of x, and the least squares solution can be written with matrices.",
        "The coefficient of determination R squared is the share of the variance of y explained by x. Residual plots check the assumptions: a linear pattern, constant variance and roughly normal errors.",
        "A significant slope is tested with a t-test on the coefficient and a confidence interval for the slope. Correlation does not prove causation, and extrapolating beyond the data is risky.",
    ]),
]

SM_PREREQS = [
    ("Calculus review: limits, derivatives and integrals", "Probability and random variables"),
    ("Probability and random variables", "Common distributions: binomial, Poisson and normal"),
    ("Probability and random variables", "Expectation, variance and covariance"),
    ("Common distributions: binomial, Poisson and normal", "Sampling and the central limit theorem"),
    ("Expectation, variance and covariance", "Sampling and the central limit theorem"),
    ("Sampling and the central limit theorem", "Confidence intervals and hypothesis testing"),
    ("Calculus review: limits, derivatives and integrals", "Point estimation and maximum likelihood"),
    ("Probability and random variables", "Point estimation and maximum likelihood"),
    ("Sampling and the central limit theorem", "Point estimation and maximum likelihood"),
    ("Point estimation and maximum likelihood", "Confidence intervals and hypothesis testing"),
    ("Linear algebra: matrices and eigenvalues", "Correlation and simple linear regression"),
    ("Expectation, variance and covariance", "Correlation and simple linear regression"),
]

SM_ASSESSMENTS = {
    "Quiz 1.pdf": ("Quizzes", [
        ("Differentiate f(x) = x^3 e^x with the product rule and find where the derivative is zero.", 4),
        ("Find the eigenvalues and eigenvectors of a 2 by 2 symmetric matrix.", 5),
        ("State the rule for the probability of the union of two events and compute it for a fair die.", 3),
    ]),
    "Quiz 2.pdf": ("Quizzes", [
        ("Explain conditional probability and use Bayes theorem to reverse it in a medical screening example.", 5),
        ("A binomial variable counts successes in 10 trials with p = 0.3. Compute its expectation and variance.", 4),
        ("Convert a value to a z-score and use the normal distribution to find the share of values below it.", 4),
    ]),
    "Assignment 1.pdf": ("Assignments", [
        ("Show that the expectation is linear and compute the variance of a sum of two independent random variables.", 6),
        ("Explain the central limit theorem and why the standard error of the sample mean shrinks with the sample size.", 7),
        ("Derive the maximum likelihood estimate of the mean of a normal sample by setting the derivative of the log likelihood to zero.", 7),
    ]),
    "Midterm.pdf": ("Midterm", [
        ("Compute the covariance and the correlation coefficient of two variables, and say why zero correlation does not imply independence.", 8),
        ("Build a 95 percent confidence interval for a mean from a sample using the standard error and a critical value.", 8),
        ("State a null and alternative hypothesis, compute the t statistic and the p-value, and explain a type one error.", 9),
        ("Fit a simple linear regression by least squares and interpret the slope and R squared.", 8),
    ]),
}
SM_MARKS = {  # fine on calculus and linear algebra, weak on probability and everything that builds on it
    "Quiz 1.pdf": {"Q1": 4, "Q2": 4.5, "Q3": 1},
    "Quiz 2.pdf": {"Q1": 2, "Q2": 1.5, "Q3": 2.5},
    "Assignment 1.pdf": {"Q1": 3, "Q2": 3, "Q3": 5.5},
    "Midterm.pdf": {"Q1": 4, "Q2": 3.5, "Q3": 3, "Q4": 6.5},
}
SM_COMPONENTS = [("Quizzes", 10, 6), ("Assignments", 20, 4), ("Midterm", 30, 1), ("Final exam", 40, 1)]
SM_EXAM_IN_DAYS = 9

SAMPLE_COURSES = {
    TT_NAME: dict(lectures=TT_LECTURES, assessments=TT_ASSESSMENTS, marks=TT_MARKS, components=TT_COMPONENTS,
                  exam_in_days=TT_EXAM_IN_DAYS, prereqs=TT_PREREQS, title="Tools and Techniques for Data Science",
                  folder="Tools and Techniques", priority=1.0),
    SM_NAME: dict(lectures=SM_LECTURES, assessments=SM_ASSESSMENTS, marks=SM_MARKS, components=SM_COMPONENTS,
                  exam_in_days=SM_EXAM_IN_DAYS, prereqs=SM_PREREQS, title="Statistical and Mathematical Methods",
                  folder="Statistical Methods", priority=1.0),
}


# ---------------------------------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------------------------------
def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")[:40]


def _write_pptx(path: Path, items):
    from pptx import Presentation
    prs = Presentation()
    for no, title, paras in items:
        for j, body in enumerate(paras, 1):
            s = prs.slides.add_slide(prs.slide_layouts[1])
            s.shapes.title.text = f"Lecture {no}: {title} ({j}/{len(paras)})"
            s.placeholders[1].text = body
    prs.save(path)


def _write_pdf(path: Path, items):
    """Lecture slides exported to PDF: one page per slide."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
    styles = getSampleStyleSheet()
    story = []
    pages = [(no, title, j, len(paras), body) for no, title, paras in items for j, body in enumerate(paras, 1)]
    for k, (no, title, j, n, body) in enumerate(pages):
        story += [Paragraph(f"Lecture {no}: {title} ({j}/{n})", styles["Heading2"]), Spacer(1, 12),
                  Paragraph(body, styles["BodyText"])]
        if k < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def _write_html(path: Path, items):
    out = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Lecture notes</title></head><body>"]
    for no, title, paras in items:
        for j, b in enumerate(paras, 1):
            out.append(f"<h2>Lecture {no}: {title} ({j}/{len(paras)})</h2>")
            out.append(f"<p>{b}</p>")
    out.append("</body></html>")
    path.write_text("\n".join(out), encoding="utf-8")


def _write_ipynb(path: Path, items):
    cells = []
    for no, title, paras in items:
        for j, p in enumerate(paras, 1):
            cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## Lecture {no}: {title} ({j}/{len(paras)})\n", "\n", p + "\n"]})
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": ["# worked demo for this lecture\n", "print('run the cells in order')\n"]})
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb), encoding="utf-8")


_WRITERS = {"pptx": _write_pptx, "pdf": _write_pdf, "html": _write_html, "ipynb": _write_ipynb}
_FILE_NAMES = {"pptx": "Lectures {r} slides.pptx", "pdf": "Lectures {r} notes.pdf",
               "html": "Week {r} page.html", "ipynb": "Lectures {r} demo.ipynb"}


def write_course_files(name: str, folder) -> dict:
    """Write the lecture files, the assessments and the outline for one sample course.

    Consecutive lectures in the same format share a file, and the files come back in lecture order, so one course has
    slides, PDF notes, HTML pages and a notebook the way a real course folder does.
    Returns {'lectures': [paths], 'assessments': [paths], 'outline': path}.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    import docx

    spec = SAMPLE_COURSES[name]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, list]] = []
    for no, (title, fmt, paras) in enumerate(spec["lectures"], 1):
        if runs and runs[-1][0] == fmt:
            runs[-1][1].append((no, title, paras))
        else:
            runs.append((fmt, [(no, title, paras)]))
    lectures = []
    for fmt, items in runs:
        a, z = items[0][0], items[-1][0]
        p = folder / _FILE_NAMES[fmt].format(r=str(a) if a == z else f"{a}-{z}")
        _WRITERS[fmt](p, items)
        lectures.append(p)

    styles = getSampleStyleSheet()
    assessments = []
    for fname, (_, qs) in spec["assessments"].items():
        doc = SimpleDocTemplate(str(folder / fname), pagesize=A4)
        story = [Paragraph(fname.replace(".pdf", ""), styles["Title"]), Spacer(1, 12)]
        for i, (q, marks) in enumerate(qs, 1):
            story += [Paragraph(f"{i}. {q} [{marks} marks]", styles["BodyText"]), Spacer(1, 10)]
        doc.build(story)
        assessments.append(folder / fname)

    d = docx.Document()
    d.add_heading(f"{spec['title']}: course outline", 1)
    weights = ", ".join(f"{n} {w:g}%" for n, w, _ in spec["components"])
    d.add_paragraph(f"Grading: {weights}.")
    outline = folder / "Course outline.docx"
    d.save(outline)
    return {"lectures": lectures, "assessments": assessments, "outline": outline}
