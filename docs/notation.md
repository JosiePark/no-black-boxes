# Notation

Every notebook uses the symbols and terms on this page, with the same meaning everywhere. Each notebook still defines a symbol where it first appears, so you can start reading anywhere; this page is the place to check a symbol you have forgotten.

When a later part of the notes needs new symbols, they are added here in a section for that part.

## Typography

| Written as | Means | Example |
|---|---|---|
| Italic lowercase | A scalar | $x$, $b$, $\eta$ |
| Bold lowercase | A column vector | $\mathbf{x}$, $\mathbf{w}$ |
| Bold uppercase | A matrix | $\mathbf{X}$, $\mathbf{H}$ |
| Hat | An estimate or a prediction | $\hat{y}$, $\hat{\boldsymbol{\theta}}$ |
| Bar | A sample mean | $\bar{x}$ |
| Subscript | An index | $x_{ij}$ is feature $j$ of example $i$ |
| Superscript in brackets | An iteration | $\boldsymbol{\theta}^{(t)}$ is $\boldsymbol{\theta}$ after $t$ steps |
| Plain superscript | A power | $x^2$ |
| $^\top$ | Transpose | $\mathbf{w}^\top\mathbf{x}$ is a dot product |

Vectors are columns, so $\mathbf{w}^\top\mathbf{x} = \sum_j w_j x_j$.

## Data

| Symbol | Meaning |
|---|---|
| $n$ | Number of examples |
| $d$ | Number of features |
| $K$ | Number of classes |
| $\mathbf{x}_i$ | Features of example $i$, a vector of length $d$ |
| $x_{ij}$ | Feature $j$ of example $i$ (written $x_j$ when only one example is in view) |
| $\mathbf{X}$ | Design matrix, $n \times d$, with row $i$ equal to $\mathbf{x}_i^\top$ |
| $y_i$ | True target of example $i$ |
| $\mathbf{y}$ | All targets, a vector of length $n$ |

## Models

| Symbol | Meaning |
|---|---|
| $\mathbf{w}$, $w_j$ | Weights; the weight on feature $j$ |
| $b$ | Bias |
| $\boldsymbol{\theta}$ | All parameters together, used when the particular model doesn't matter |
| $z$ | Score: the linear part of a model, $z = \mathbf{w}^\top\mathbf{x} + b$ |
| $\hat{y}_i$ | Prediction for example $i$ |
| $\sigma(z)$ | Sigmoid, $1/(1 + e^{-z})$ |

## Training

| Symbol | Meaning |
|---|---|
| $\ell_i$ | Loss on example $i$ |
| $J$ | Objective: the average loss, plus any penalty, that training minimises |
| $\hat{\boldsymbol{\theta}}$ | The parameters that minimise $J$ |
| $\nabla J$ | Gradient of $J$ |
| $\mathbf{H}$ | Hessian of $J$ |
| $\eta$ | Learning rate |
| $\boldsymbol{\delta}$ | Step: the change in $\boldsymbol{\theta}$ proposed by an optimiser |
| $\alpha$ | Fraction of the step that a line search takes |
| $c$ | Sufficient decrease constant in the Armijo condition |
| $\lambda$ | Regularisation strength |
| $B$ | Batch size |
| $t$ | Iteration (or time step) |

## Probability

| Symbol | Meaning |
|---|---|
| $Y$, $y$ | A random variable (capital) and a value it takes (lowercase) |
| $P(Y = 1 \mid \mathbf{x})$ | Probability that $Y = 1$ given features $\mathbf{x}$ |
| $p$ | A probability. Never a count: the number of features is $d$. |
| $\mathbb{E}$, $\operatorname{Var}$ | Expectation, variance |
| $\mathcal{N}(\mu, \sigma^2)$ | Normal distribution with mean $\mu$ and variance $\sigma^2$ |
| $\sim$ | "is distributed as" |
| $\log$ | Natural logarithm |

"Bias" means the constant term $b$ of a model, except in the bias-variance trade-off, where it means the part of the error caused by a model that is too simple. Notebooks that use the second meaning say so.

$\sigma$ means the sigmoid unless a notebook says otherwise. Where it means a standard deviation, as in $\mathcal{N}(\mu, \sigma^2)$, the notebook says so.

## Model evaluation

| Symbol | Meaning |
|---|---|
| $\mathcal{D}$ | The dataset |
| $\mathcal{D}_{\text{train}}$, $\mathcal{D}_{\text{val}}$, $\mathcal{D}_{\text{test}}$ | Training, validation and test sets |
| $n_{\text{train}}$, $n_{\text{val}}$, $n_{\text{test}}$ | Number of examples in each |
| $\ell(y, \hat{y})$ | Loss as a function of the target and the prediction, so $\ell_i = \ell(y_i, \hat{y}_i)$ |
| $E_{\text{gen}}$ | Generalisation error: the expected loss on a new example |
| $\hat{E}_{\text{train}}$, $\hat{E}_{\text{val}}$, $\hat{E}_{\text{test}}$ | Average loss on the training, validation or test set: an estimate of $E_{\text{gen}}$ |
| $g_i$ | Group of example $i$ (e.g. the patient it came from) |
| $V$ | Number of folds in cross-validation (the "k" in "k-fold") |
| $\hat{E}_v$ | Average loss on fold $v$, from the model trained on the other folds |
| $\hat{E}_{\text{CV}}$ | Cross-validation error: the average of $\hat{E}_1, \dots, \hat{E}_V$ |
| $f(x)$ | True average target at input $x$ |
| $\hat{f}_m(x)$ | Prediction at $x$ of the model fitted to training set $m$ |
| $\bar{f}(x)$ | Average of the $M$ predictions $\hat{f}_1(x), \dots, \hat{f}_M(x)$ |

## Indices

| Index | Runs over |
|---|---|
| $i$ | Examples, $1, \dots, n$ |
| $j$ | Features, $1, \dots, d$ |
| $k$ | Classes, $1, \dots, K$ |
| $m$ | Fits to different training sets, $1, \dots, M$ |
| $v$ | Folds, $1, \dots, V$ |
| $t$ | Iterations or time steps |

## Terms

Each concept has one name in these notes. Other sources use other names, which are listed so you can recognise them.

| Term used here | Also called elsewhere |
|---|---|
| Feature | Variable, predictor, input, covariate, attribute |
| Target | Label, response, output, dependent variable |
| Example | Sample, observation, data point, instance, row |
| Weights | Coefficients, parameters |
| Bias | Intercept, offset |
| Score | Logit (for classifiers), linear predictor |
| Loss | Error (for one example) |
| Objective | Cost function, loss function (for the whole dataset), risk |
| Learning rate | Step size |
| Hyperparameter | Tuning parameter |
| Validation set | Development set, dev set, holdout set |
| Test set | Holdout set |
| Generalisation error | Test error, out-of-sample error, expected risk |
| Leakage | Data leakage |
