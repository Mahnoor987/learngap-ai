"""Sample 'Machine Learning' course used for the demo, tests and evaluation.

It writes realistic lecture slides (PPTX), graded assessments (PDF) and a course
outline (DOCX). It also returns the true prerequisite graph and a sample student's
marks (strong overall, with a hidden gap in derivatives) so the system can be checked.
"""
from __future__ import annotations

from pathlib import Path

LECTURES = [
    ("Linear algebra basics", [
        "Vectors and matrices. A vector is an ordered list of numbers; a matrix is a rectangular array of numbers. Rows and columns index matrix entries.",
        "The dot product multiplies two vectors entry by entry and sums the result. The dot product measures how aligned two vectors are.",
        "Matrix multiplication combines rows of one matrix with columns of another. Transpose swaps rows and columns. These operations let us write many equations in one line.",
    ]),
    ("Derivatives and the chain rule", [
        "A derivative measures the rate of change of a function. The derivative is the slope of the tangent line at a point.",
        "Rules of differentiation: power rule, sum rule and product rule. The derivative of x squared is two x.",
        "The chain rule differentiates a composition of functions: multiply the derivative of the outer function by the derivative of the inner function. A partial derivative differentiates with respect to one variable while the others are held fixed.",
    ]),
    ("Probability review", [
        "Probability assigns a number between zero and one to an event. Random variables take values with a probability distribution.",
        "Conditional probability is the probability of an event given another event. Bayes rule links conditional probabilities. Independent events do not change each other's probability.",
        "Expectation is the average value of a random variable; variance measures its spread around the expectation. The Gaussian distribution is described by its mean and variance.",
    ]),
    ("Linear regression", [
        "Linear regression predicts a number from features using a weighted sum. The prediction is the dot product of the weight vector and the feature vector plus an intercept.",
        "The squared error loss measures how far predictions are from targets. Least squares chooses the weights that minimise the sum of squared errors over the training data.",
        "In matrix form linear regression has the normal equation solution, which uses matrix multiplication and a matrix inverse. Residuals are the gaps between predictions and targets.",
    ]),
    ("Gradient descent", [
        "Gradient descent minimises a loss function by repeatedly stepping against the gradient. The gradient is the vector of partial derivatives of the loss.",
        "The learning rate sets the step size. A learning rate that is too large overshoots the minimum and the loss can diverge; too small and training is slow to converge.",
        "Apply gradient descent to the squared error loss of linear regression: compute the derivative of the loss with respect to each weight and update the weights. Stochastic gradient descent uses mini-batches of training examples.",
    ]),
    ("Logistic regression", [
        "Logistic regression is a classification model for two classes. The sigmoid function squashes a linear score into a probability between zero and one.",
        "The model is trained by minimising the cross-entropy loss, which comes from the probability of the labels. Training uses gradient descent because there is no closed form solution.",
        "Decision boundaries of logistic regression are linear. Classification uses a probability threshold, usually one half. Accuracy, precision and recall evaluate the classifier.",
    ]),
    ("Overfitting and cross-validation", [
        "Overfitting happens when a model memorises noise in the training data and performs poorly on new data. Underfitting is the opposite: the model is too simple.",
        "Split data into training, validation and test sets. The bias variance tradeoff explains why very flexible models have high variance.",
        "K-fold cross-validation repeatedly trains on k minus one folds and validates on the remaining fold, giving a reliable estimate of generalisation error for linear regression and other models.",
    ]),
    ("Regularization", [
        "Regularization fights overfitting by penalising large weights. The penalty is added to the squared error loss of linear regression.",
        "Ridge regression adds the L2 penalty, the sum of squared weights, and shrinks weights smoothly. Lasso adds the L1 penalty, the sum of absolute weights, and drives some weights to exactly zero.",
        "The regularization strength lambda is chosen with cross-validation. A large lambda causes underfitting; lambda zero gives ordinary least squares and the risk of overfitting.",
    ]),
    ("Decision trees", [
        "A decision tree classifies examples by asking a sequence of questions about features. Each internal node splits the data; each leaf gives a prediction.",
        "Splits are chosen to reduce impurity. Entropy and Gini impurity measure how mixed the classes are, using class probabilities. Information gain is the drop in entropy after a split.",
        "Deep trees overfit, so we limit depth or prune branches. Random forests average many trees trained on bootstrap samples to reduce variance.",
    ]),
    ("Neural networks", [
        "A neural network stacks layers of neurons. Each neuron computes a weighted sum of its inputs, a dot product, and applies an activation function.",
        "Common activation functions are sigmoid, tanh and ReLU. A single sigmoid neuron is exactly logistic regression. Hidden layers let the network learn non-linear features.",
        "The forward pass computes the output layer by layer with matrix multiplication. Training chooses the weights to minimise a loss with gradient descent on all layers.",
    ]),
    ("Backpropagation", [
        "Backpropagation computes the gradient of the loss with respect to every weight in a neural network efficiently. It applies the chain rule backward from the output layer.",
        "For each layer, multiply the upstream gradient by the local derivative of the activation function and by the layer's inputs. Gradients flow backward through the hidden layers.",
        "Vanishing gradients occur when many derivatives smaller than one are multiplied through deep sigmoid networks. ReLU activations and careful initialisation reduce the problem. The gradients from backpropagation feed gradient descent updates.",
    ]),
]

TRUE_EDGES = [
    ("Linear algebra basics", "Linear regression"), ("Derivatives and the chain rule", "Gradient descent"),
    ("Linear regression", "Gradient descent"), ("Probability review", "Logistic regression"),
    ("Linear regression", "Logistic regression"), ("Gradient descent", "Logistic regression"),
    ("Linear regression", "Overfitting and cross-validation"), ("Overfitting and cross-validation", "Regularization"),
    ("Linear regression", "Regularization"), ("Probability review", "Decision trees"),
    ("Linear algebra basics", "Neural networks"), ("Gradient descent", "Neural networks"),
    ("Logistic regression", "Neural networks"), ("Derivatives and the chain rule", "Backpropagation"),
    ("Neural networks", "Backpropagation"), ("Gradient descent", "Backpropagation"),
]

# (file, component, [(question, marks, topic)])
ASSESSMENTS = {
    "Quiz 1.pdf": ("Quizzes", [
        ("Compute the dot product of the vectors (1, 2, 3) and (4, 5, 6) and explain what it measures.", 4, "Linear algebra basics"),
        ("Differentiate f(x) = 3x^2 + 5x and state the slope of the tangent line at x = 2.", 4, "Derivatives and the chain rule"),
        ("State Bayes rule and explain conditional probability with an example.", 4, "Probability review"),
        ("Write the prediction of a linear regression model as a dot product of weights and features.", 3, "Linear regression"),
    ]),
    "Quiz 2.pdf": ("Quizzes", [
        ("Explain what happens to gradient descent if the learning rate is set too large.", 4, "Gradient descent"),
        ("Write one update step of gradient descent on the squared error loss using the derivative of the loss.", 6, "Gradient descent"),
        ("Why does the sigmoid function appear in logistic regression and what loss is minimised?", 4, "Logistic regression"),
    ]),
    "Assignment 1.pdf": ("Assignments", [
        ("Use the chain rule to differentiate f(x) = (2x + 1)^3 and explain each step.", 5, "Derivatives and the chain rule"),
        ("Derive the gradient of the squared error loss for linear regression with respect to the weights.", 8, "Gradient descent"),
        ("Fit a linear regression with least squares and compute the residuals for the given data.", 7, "Linear regression"),
    ]),
    "Midterm.pdf": ("Midterm", [
        ("Explain overfitting and how k-fold cross-validation helps detect it.", 8, "Overfitting and cross-validation"),
        ("Compare ridge and lasso regularization and describe the effect of a large lambda.", 8, "Regularization"),
        ("Compute the entropy and the information gain of a split in a decision tree.", 9, "Decision trees"),
        ("Show how backpropagation uses the chain rule to compute gradients for a two layer network.", 10, "Backpropagation"),
        ("Describe the forward pass of a neural network with one hidden layer.", 5, "Neural networks"),
    ]),
}

# Marks for a sample student: strong on algebra, probability, trees; weak on derivatives
# and the topics that depend on it. Keyed by file then question number.
SAMPLE_MARKS = {
    "Quiz 1.pdf": {"Q1": 4, "Q2": 2, "Q3": 4, "Q4": 3},
    "Quiz 2.pdf": {"Q1": 3, "Q2": 3, "Q3": 4},
    "Assignment 1.pdf": {"Q1": 2.5, "Q2": 4, "Q3": 6.5},
    "Midterm.pdf": {"Q1": 7, "Q2": 7, "Q3": 8.5, "Q4": 4.5, "Q5": 4},
}

COMPONENTS = [("Quizzes", 10, 4), ("Assignments", 20, 3), ("Midterm", 30, 1), ("Final exam", 40, 1)]


def write_sample_files(folder) -> dict:
    """Create the sample files. Returns {'slides': path, 'assessments': [paths], 'outline': path}."""
    from pptx import Presentation
    from pptx.util import Inches
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    import docx

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    for lec_no, (title, slides) in enumerate(LECTURES, 1):
        for j, body in enumerate(slides, 1):
            s = prs.slides.add_slide(prs.slide_layouts[1])
            s.shapes.title.text = f"Lecture {lec_no}: {title} ({j}/{len(slides)})"
            s.placeholders[1].text = body
    slides_path = folder / "Lectures 1-11.pptx"
    prs.save(slides_path)

    styles = getSampleStyleSheet()
    paths = []
    for fname, (_, qs) in ASSESSMENTS.items():
        doc = SimpleDocTemplate(str(folder / fname), pagesize=A4)
        story = [Paragraph(fname.replace(".pdf", ""), styles["Title"]), Spacer(1, 12)]
        for i, (q, marks, _) in enumerate(qs, 1):
            story += [Paragraph(f"{i}. {q} [{marks} marks]", styles["BodyText"]), Spacer(1, 10)]
        doc.build(story)
        paths.append(folder / fname)

    d = docx.Document()
    d.add_heading("Machine Learning: course outline", 1)
    d.add_paragraph("Grading: Quizzes 10%, Assignments 20%, Midterm 30%, Final exam 40%.")
    outline = folder / "Course outline.docx"
    d.save(outline)
    return {"slides": slides_path, "assessments": paths, "outline": outline}
