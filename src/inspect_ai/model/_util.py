from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Sequence

from inspect_ai._util.error import PrerequisiteError
from inspect_ai.model._model import (
    Model,
    ModelRoles,
    get_model,
    unpriced_model_message,
)

if TYPE_CHECKING:
    from inspect_ai._eval.task.resolved import ResolvedTask


def resolve_model_roles(
    model_roles: ModelRoles | None,
) -> dict[str, Model | list[Model]] | None:
    if model_roles is not None:
        resolved_model_roles: dict[str, Model | list[Model]] = {}
        for k, v in model_roles.items():
            if isinstance(v, str | Model):
                resolved_model_roles[k] = _resolve_role_model(k, v)
            else:
                # guard against untyped values (e.g. CLI YAML parsing can
                # yield None or numeric scalars) so they get a clean error
                # rather than a TypeError/AttributeError downstream
                if not isinstance(v, Sequence) or not all(
                    isinstance(m, str | Model) for m in v
                ):
                    raise PrerequisiteError(
                        f"Model role '{k}' has an invalid value ({v!r}): "
                        + "expected a model name, a Model instance, or a "
                        + "list of these."
                    )
                if len(v) == 0:
                    raise PrerequisiteError(
                        f"Model role '{k}' was assigned an empty list "
                        + "(at least one model is required)."
                    )
                models = [_resolve_role_model(k, m) for m in v]
                # a single-model list is equivalent to a single model --
                # collapse it so downstream consumers (get_model, scorer
                # fan-out, the log) all see the canonical single-model shape
                resolved_model_roles[k] = models if len(models) > 1 else models[0]
        return resolved_model_roles
    else:
        return None


def _resolve_role_model(role: str, model: str | Model) -> Model:
    # memoize=False for strings / copy for Model instances so that each role
    # gets a distinct Model instance; otherwise roles sharing the same model
    # collapse onto one object and per-role usage is misattributed (see #4450)
    resolved = (
        get_model(model, memoize=False) if isinstance(model, str) else copy(model)
    )
    resolved._set_role(role)
    return resolved


def resolve_model(model: str | Model | None) -> Model | None:
    if isinstance(model, str):
        return get_model(model)
    else:
        return model


def resolve_model_costs(
    resolved_tasks: list[ResolvedTask],
    cost_limit: float | None,
    spend_cap: bool = False,
) -> None:
    """Require cost data for the models of tasks that limit cost.

    Under a cost limit only each task's own model is checked. Model-role
    models are not: a role may serve only calls made with cost suspended (an
    approver, a sentinel monitor), which need no price, and this check cannot
    tell how a role will be used. An unsuspended call to an unpriced model
    under a cost limit is refused when it is made (`UnmeteredCallError`).

    Under an eval-set spend cap every model of every task is checked, role
    models included. A model whose provider reports each call's charge needs
    no cost data for the cap.

    Args:
        resolved_tasks: Tasks about to run.
        cost_limit: Eval-level sample cost limit (a task's own applies otherwise).
        spend_cap: Whether an eval-set spend cap is active.

    Raises:
        PrerequisiteError: If a task under a cost limit has a model with no
            cost data, or a task under a spend cap has a model with neither
            cost data nor a provider that reports its charges.
    """
    for task in resolved_tasks:
        task_cost_limit = cost_limit if cost_limit is not None else task.task.cost_limit
        if task_cost_limit is not None:
            message = unpriced_model_message(task.model)
            if message is not None:
                raise PrerequisiteError(message)
        if not spend_cap:
            continue

        models: set[Model] = {task.model}
        if task.model_roles:
            for role_models in task.model_roles.values():
                models.update(
                    role_models if isinstance(role_models, list) else [role_models]
                )

        missing: list[str] = []
        for model in models:
            if unpriced_model_message(model) is None:
                continue
            if not model.api.reports_cost():
                missing.append(f"{model}")

        if missing:
            raise PrerequisiteError(
                "spend_cap requires cost data for all models. "
                f"Missing cost data for: {', '.join(missing)}. "
                "Use set_model_cost() or --model-cost-config to "
                "configure pricing."
            )
