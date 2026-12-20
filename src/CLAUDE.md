# Coding standards for `src/`

These standards apply to the `noblackbox` package. The package contains from-scratch implementations of the algorithms explained in the notes (`docs/notes/`). The goal is **clarity for learning**, so prefer readable code that mirrors the maths over clever or highly optimised code.

## Package structure

Organise the package however suits the code; it does not have to follow the structure of the notes. To see what exists, look at `src/noblackbox/` itself.

- **Each family of classes has a `base.py`** holding its abstract parent class and anything its members share (see "Object-oriented design").
- **Never create a circular import.** If two packages need the same code, it belongs in whichever one the other already depends on, or in a shared module.
- Every package directory has an `__init__.py` with a one-line module docstring.
- Use UK spelling in names and docs (`optimisation`, `minimise`), to match the notes.

## Separating what is fitted from how

The notes separate **what is minimised** (a model's objective $J$) from **how it is minimised** (an optimiser). The code keeps the same split, so any optimiser works with any model.

- **An objective is its own object.** It holds one dataset and exposes, through an abstract interface:
  - the number of examples $n$;
  - its value $J(\boldsymbol{\theta})$;
  - its gradient $\nabla J(\boldsymbol{\theta})$, optionally over a subset of examples given by their indices, which is how mini-batch methods work.
- **Higher derivatives are an opt-in subclass, not an optional method.** An objective that also provides the Hessian $\mathbf{H}(\boldsymbol{\theta})$ subclasses the basic interface. An optimiser that needs the Hessian accepts only that subclass and raises `TypeError` otherwise. Never add a method that raises `NotImplementedError` to mean "not supported": the test hook in `tests/conftest.py` would hide it as "not implemented yet".
- **Optimisers work on one flat parameter vector $\boldsymbol{\theta}$**, as the optimisation notes do, and never know which model they are optimising. They return a dataclass result: the final $\boldsymbol{\theta}$, the objective's history, the number of iterations and whether they converged.
- **Models own their objective and their parameters.** A model's `fit(X, y)` builds its objective from the data, passes it to its optimiser, and unpacks $\boldsymbol{\theta}$ into named attributes (e.g. `w_` and `b_`). Everything specific to a model (its prediction function, objective and derivatives, and any closed-form solver) lives in that model's module.
- **A closed-form solution, if one exists, is part of the model**, used when no optimiser is given. Each model documents what it does with `optimiser=None`.

## Dependencies

- The only runtime dependencies are **NumPy** and **Matplotlib**. Do not use scikit-learn, SciPy, PyTorch or similar in `src/`: the point is to implement the algorithms ourselves. These libraries may be used in `tests/` only, to check results.
- Matplotlib is for plotting helpers only. Algorithm code must not import it.
- Add a dependency only after asking, and then with `uv add`.

## Style

- Ruff (configured in `pyproject.toml`) is the source of truth for formatting, import order and lint rules. Run `uv run ruff check src tests` and `uv run ruff format src tests` before finishing.
- Prefer **object-oriented** code. See "Object-oriented design" below.
- Name variables after the notation in `docs/notation.md`: `X`, `y`, `y_hat`, `w`, `b`, `z`, `theta`, `n`, `d`. Public constructor arguments use descriptive names instead of Greek letters: `learning_rate` (not `eta` or `lr`), `regularisation` (not `lam`), `batch_size`.
- Vectorise with NumPy. Avoid Python loops over examples, except where the loop is the algorithm (e.g. iterating over mini-batches).
- No `print` in library code. Return values instead, e.g. a history of the objective for plotting.

## Object-oriented design

- **Algorithms are classes.** Each optimiser and each model is a class, configured through its constructor (hyperparameters such as `learning_rate` and `batch_size`) and used through its methods (e.g. `minimise`, `fit`, `predict`).
- **Shared behaviour lives in an abstract parent class.** Each family has an abstract base class (`abc.ABC`) in a `base.py` module, e.g. `optimisation/base.py` defines `Optimiser`. The parent implements everything that is the same across the family. Subclasses implement only what differs, through methods marked `@abstractmethod`.
- **Use the template-method pattern.** A public method on the parent (e.g. `Optimiser.minimise`) runs the overall algorithm and calls protected hooks (e.g. `_step`, `_reset`) where subclasses differ. Subclasses override the hooks, not the public method.
- **Named variants may be their own subclasses.** When an algorithm has well-known named variants that differ only in a setting, each variant may be a subclass that fixes that setting in its constructor. This makes the variant explicit and lets its docstring show its own maths. For example, `BatchGradientDescent`, `StochasticGradientDescent` and `MiniBatchGradientDescent` each fix `batch_size`. Settings that are not a named variant (e.g. `learning_rate`) stay as constructor arguments.
- **Related subclasses may share a module.** Several classes may live in one file if they are all children of the same parent and share its common logic, e.g. the three gradient descent variants in `optimisation/gradient_descent.py`. Logic the variants share goes in the parent, never copied between siblings beyond a one-line method body. Unrelated classes, or classes from different families, go in separate modules.
- **Prefer composition between families.** A model takes an optimiser instance as an argument (e.g. `LinearRegression(optimiser=GradientDescent(...))`) rather than inheriting from it.
- Keep inheritance shallow: one abstract parent and its concrete subclasses.
- Name protected methods with a leading underscore. Store constructor arguments as attributes with the same names. Store values learned during fitting with a trailing underscore (e.g. `self.w_`, `self.b_`), so they are distinct from settings.
- Return structured results as `@dataclass` objects (e.g. `OptimisationResult`), not tuples or dicts.
- Small, stateless mathematical helpers (e.g. `sigmoid`, or a loss and its gradient) may be plain module-level functions. Classes use them.

## Array conventions

- `X` has shape `(n_examples, n_features)`, i.e. $n \times d$.
- `y`, `y_hat` and per-example quantities have shape `(n_examples,)`.
- `w` has shape `(n_features,)` and `b` is a `float`. When a model packs them into `theta`, the bias goes last: `theta` has shape `(n_features + 1,)`.
- Validate shapes at public entry points and raise `ValueError` with a message that states the expected and actual shapes.
- Never modify input arrays in place. Copy first if needed.

## Randomness

- Classes and functions that use randomness (shuffling, initialisation) take an `rng: np.random.Generator | None = None` argument (for classes, in the constructor) and fall back to `np.random.default_rng()` when it is `None`.
- Never use `np.random.seed` or the legacy global `np.random.*` functions.

## Type hints

- All public functions have full type hints, using `from __future__ import annotations` and modern syntax (`X | None`, `list[float]`).
- Annotate arrays as plain `np.ndarray`. Do not use `numpy.typing` (`npt.NDArray`) or an alias such as `Array`. Shapes and dtypes are documented in the docstring instead.
- Gradient and objective callbacks are typed with `collections.abc.Callable`.

## Docstrings

Docstrings are **short, and for someone calling the code**. The theory, the maths and the reasons behind a method live in the notes (`docs/notes/`). A docstring says how to use the code, so that it does not get in the way of reading it.

Use **NumPy style** (rendered by `sphinx.ext.napoleon` and `sphinx-autoapi`). Document a class's constructor arguments in the class docstring, not in `__init__`.

- **Summary line:** what it does, in one line. Always.
- **Notes:** at most two or three sentences, and only for what a caller would otherwise get wrong, e.g. it changes an input, it leaves a model fitted, or a setting is worked out from the others. Leave out the theory, the steps the code takes, and edge cases nobody will hit.
- **No maths.** Where the theory matters, point to the note, e.g. "See the cross-validation note."
- **Parameters:** one line each, giving the shape of arrays and the meaning only where the name doesn't say it. Don't repeat the type hints.
- **Returns:** the type, plus one line if it isn't obvious.
- **Raises:** one line of conditions, for the errors this code raises itself. Don't list errors passed on from code it calls.
- **Private and abstract methods:** one line, or nothing if the name says it all.
- **Length:** about 20 lines at most for a public class or function. Anything longer probably belongs in the notes.

```python
def mean_squared_error(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Average squared difference between targets and predictions.

    Parameters
    ----------
    y : ndarray of shape (n_examples,)
    y_hat : ndarray of shape (n_examples,)

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``y`` is not 1-D, is empty, or has a different shape from ``y_hat``.
    """
```

To write or update docstrings, use the `docstring-writer` agent (`.claude/agents/docstring-writer.md`). It changes docstrings only, never code. After a commit that changes Python files in `src/`, a hook (`.claude/hooks/docstring_check.py`) asks for it to be run on the changed files, and for any fixes to go in a separate follow-up commit.

## Tests

Every public class, method and function needs tests. The testing standards are in `tests/CLAUDE.md`. To generate tests, use the `test-writer` agent (`.claude/agents/test-writer.md`).

After adding or changing a public class, method, function or docstring in `src/`, use the `test-writer` agent to add or update its tests before finishing. This also applies when the user has written the change and asks for a review. Tell the user which tests were added or changed, and pass on the agent's report of any failures or likely bugs.

## Working on this code

- The user writes the algorithm implementations themselves, to learn. Unless asked to implement something, explain, review or suggest, and leave the implementation to them.
- When a function in `src/` changes, check whether the notebooks in `docs/notes/` use it, and update them if needed.
