from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

# -----------------------------
# Allowed sets (from your consts)
# -----------------------------
INIT_ALG_TYPES = Literal["uniform", "furthest_sum", "plus_plus"]
OPTIM_ALGS_TYPES = Literal["regularized_nnls", "projected_gradients", "frank_wolfe", "active_set"]
WEIGHT_ALGS_TYPES = Literal[None, "bisquare", "huber"]
CORESET_ALGS_TYPES = Literal[None, "standard", "lightweight_kmeans", "uniform"]

INIT_ALGS = get_args(INIT_ALG_TYPES)
OPTIM_ALGS = get_args(OPTIM_ALGS_TYPES)
WEIGHT_ALGS = get_args(WEIGHT_ALGS_TYPES)
CORESET_ALGS = get_args(CORESET_ALGS_TYPES)

# `"auto"` is resolved to one of `OPTIM_ALGS` by `resolve_optim` before fitting, and is never stored in a config.
AUTO_OPTIM_TYPE = Literal["auto"]
OPTIM_INPUT_TYPES = AUTO_OPTIM_TYPE | OPTIM_ALGS_TYPES
AUTO_OPTIM: AUTO_OPTIM_TYPE = "auto"
# With more features than this, an active-set fit can take many times longer than a PCHA fit, while the difference in RSS
# between the two becomes small. The rule deliberately ignores the number of threads, so results do not depend on it.
AUTO_OPTIM_MAX_ACTIVE_SET_FEATURES: int = 100

_OPTIM_ALIAS_MAP: dict[str, OPTIM_ALGS_TYPES] = {name: name for name in OPTIM_ALGS}
_OPTIM_ALIAS_MAP.update(
    {
        "pcha": "projected_gradients",
        "projectedgradients": "projected_gradients",
        "fw": "frank_wolfe",
        "frankwolfe": "frank_wolfe",
        "as": "active_set",
        "activeset": "active_set",
    }
)


def canonicalize_optim(value: str) -> OPTIM_INPUT_TYPES:
    """Normalize optimizer identifiers (case/spacing insensitive) to `"auto"` or one of `OPTIM_ALGS`."""
    if not isinstance(value, str):
        raise TypeError("Optimization algorithm must be provided as a string.")
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized == "":
        raise ValueError("Optimization algorithm must be a non-empty string.")
    if normalized == AUTO_OPTIM:
        return AUTO_OPTIM
    canonical = _OPTIM_ALIAS_MAP.get(normalized)
    if canonical is None:
        allowed = ", ".join(sorted([AUTO_OPTIM, *_OPTIM_ALIAS_MAP]))
        raise ValueError(f"Optimization algorithm '{value}' is not supported. Allowed names include: {allowed}.")
    return canonical


def resolve_optim(value: str, n_features: int) -> OPTIM_ALGS_TYPES:
    """Return the solver to use for data with `n_features` features, resolving `"auto"`."""
    canonical = canonicalize_optim(value)
    if canonical == AUTO_OPTIM:
        return "active_set" if n_features <= AUTO_OPTIM_MAX_ACTIVE_SET_FEATURES else "projected_gradients"
    return canonical


# -----------------------------
# Defaults / constants
# -----------------------------
DEFAULT_INIT: INIT_ALG_TYPES = "plus_plus"
DEFAULT_WEIGHT: WEIGHT_ALGS_TYPES = None
DEFAULT_OPTIM: AUTO_OPTIM_TYPE = AUTO_OPTIM

LAMBDA: float = 1_000.0
MIN_ITERATIONS: int = 20

DEFAULT_MAX_ITER: int = 500
DEFAULT_REL_TOL: float = 1e-4
DEFAULT_OBSM_KEY: str = "X_pca"

DEFAULT_SEED: int = 42


# -----------------------------
# Hashable freezing helper
# -----------------------------
def _freeze(x: Any) -> Any:
    from collections.abc import Mapping, Sequence

    import numpy as np

    if x is None or isinstance(x, int | float | str | bool):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Mapping):
        return tuple(sorted((k, _freeze(v)) for k, v in x.items()))
    if isinstance(x, set | frozenset):
        return tuple(sorted(_freeze(v) for v in x))
    if isinstance(x, Sequence) and not isinstance(x, str | bytes):
        return tuple(_freeze(v) for v in x)
    return repr(x)


# -----------------------------
# Immutable, hashable schema
# -----------------------------
class ArchetypeConfig(BaseModel):
    """Hashable Specification of Archetype Analysis Optimization Configuration"""

    model_config = ConfigDict(frozen=True)  # -> immutable & hashable

    # data keys
    obsm_key: str = DEFAULT_OBSM_KEY
    n_dimensions: tuple[int, ...]  # NOTE: n_dimensions is actually list[int] but we need to use immutable tuple instead

    # core optimization knobs
    n_archetypes: int = Field(ge=2)
    init: INIT_ALG_TYPES = DEFAULT_INIT
    optim: OPTIM_ALGS_TYPES = Field(default=cast(OPTIM_ALGS_TYPES, DEFAULT_OPTIM), validate_default=True)
    weight: WEIGHT_ALGS_TYPES = DEFAULT_WEIGHT

    # early stopping
    max_iter: int = Field(default=DEFAULT_MAX_ITER, ge=MIN_ITERATIONS)
    rel_tol: float = Field(default=DEFAULT_REL_TOL, gt=0.0, lt=1.0)
    early_stopping: bool = True

    # coreset control
    coreset_algorithm: CORESET_ALGS_TYPES = None
    coreset_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    coreset_size: int | None = Field(default=None, ge=1)

    # objective relaxation
    delta: float = Field(default=0.0, ge=0.0, lt=1.0)

    # misc
    seed: int = DEFAULT_SEED

    # free-form optimizer kwargs (validated + frozen)
    optim_kwargs: Mapping[str, Any] = Field(default_factory=dict, validate_default=True)

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            obsm_key: str = DEFAULT_OBSM_KEY,
            n_dimensions: tuple[int, ...] | list[int],
            n_archetypes: int,
            init: INIT_ALG_TYPES = DEFAULT_INIT,
            optim: OPTIM_INPUT_TYPES = DEFAULT_OPTIM,
            weight: WEIGHT_ALGS_TYPES = DEFAULT_WEIGHT,
            max_iter: int = DEFAULT_MAX_ITER,
            rel_tol: float = DEFAULT_REL_TOL,
            early_stopping: bool = True,
            coreset_algorithm: CORESET_ALGS_TYPES = None,
            coreset_fraction: float | None = None,
            coreset_size: int | None = None,
            delta: float = 0.0,
            seed: int = DEFAULT_SEED,
            optim_kwargs: Mapping[str, Any] = ...,
        ) -> None: ...

    @field_validator("optim", mode="before")
    @classmethod
    def _normalize_optim(cls, value: str, info: ValidationInfo) -> OPTIM_ALGS_TYPES:
        # `n_dimensions` is validated first; it is missing here only if it is itself invalid, which pydantic reports
        return resolve_optim(value, n_features=len(info.data.get("n_dimensions", ())))

    @field_validator("optim_kwargs")
    @classmethod
    def _freeze_ok(cls, v: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted((k, _freeze(val)) for k, val in dict(v).items()))

    @model_validator(mode="after")
    def _check_coreset_logic(self) -> ArchetypeConfig:
        if len(self.n_dimensions) == 0:
            raise ValueError("`n_dimensions` must contain at least one dimension index.")
        if min(self.n_dimensions) < 0:
            raise ValueError("`n_dimensions` indices must be non-negative.")
        if len(set(self.n_dimensions)) != len(self.n_dimensions):
            raise ValueError("`n_dimensions` must not contain duplicate dimension indices.")
        if self.coreset_algorithm is not None and self.weight is not None:
            raise ValueError("Using coresets and robust vertex weights simultaneously is not supported.")
        if self.coreset_size is not None and self.coreset_size < self.n_archetypes:
            raise ValueError(f"coreset_size ({self.coreset_size}) must be >= n_archetypes ({self.n_archetypes}).")
        # Exclusivity: at most one of fraction/size
        if self.coreset_fraction is not None and self.coreset_size is not None:
            raise ValueError("Set either `coreset_fraction` or `coreset_size` (not both).")
        if self.coreset_algorithm is not None and (self.coreset_fraction is None) == (self.coreset_size is None):
            raise ValueError("With a coreset algorithm, set exactly one of fraction or size.")
        return self

    def _signature(self, *, ignore_fields: Iterable[str] = ("n_archetypes",)) -> tuple[tuple[str, Any], ...]:
        ignore = set(ignore_fields)
        fields = type(self).model_fields  # <-- class-level access (v2-safe)
        return tuple((name, getattr(self, name)) for name in fields if name not in ignore)

    def _matches_signature(
        self,
        other: ArchetypeConfig,
        *,
        ignore_fields: Iterable[str] = ("n_archetypes",),
    ) -> bool:
        return self._signature(ignore_fields=ignore_fields) == other._signature(ignore_fields=ignore_fields)


def query_configs_by_signature(
    configs: Iterable[ArchetypeConfig],
    reference: ArchetypeConfig,
    *,
    ignore_fields: Iterable[str] = ("n_archetypes",),
) -> list[ArchetypeConfig]:
    """
    Return all `ArchetypeConfig` objects from `configs` that match a given reference configuration,
    up to a set of ignored fields.

    Two configurations are considered equivalent if their field-value pairs match exactly
    after excluding all fields listed in `ignore_fields`. This function is useful for grouping
    or retrieving configurations that share the same hyperparameter signature except for
    specific parameters such as `n_archetypes`.

    Parameters
    ----------
    configs : Iterable[ArchetypeConfig]
        Collection of configuration objects to be filtered.
    reference : ArchetypeConfig
        Reference configuration against which all others are compared.
    ignore_fields : Iterable[str], optional
        Field names to exclude from the equality check (default: ("n_archetypes",)).

    Returns
    -------
    list[ArchetypeConfig]
        All configurations whose signatures match the reference configuration
        when ignoring the specified fields.

    Examples
    --------
    >>> ref = ArchetypeConfig(n_archetypes=5, n_dimensions=(50,), init="plus_plus", optim="projected_gradients")
    >>> cfgs = [
    ...     ref,
    ...     ref.model_copy(update={"n_archetypes": 10}),
    ...     ref.model_copy(update={"optim": "frank_wolfe"}),
    ... ]
    >>> query_configs_by_signature(cfgs, ref)
    [cfgs[0], cfgs[1]]  # only differ by n_archetypes
    """
    ignore = tuple(ignore_fields)
    ref_signature = reference._signature(ignore_fields=ignore)
    return [cfg for cfg in configs if cfg._signature(ignore_fields=ignore) == ref_signature]
