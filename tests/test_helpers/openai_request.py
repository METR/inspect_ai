from collections.abc import Mapping
from typing import Any

from openai import NotGiven, Omit


def sent_request(create_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The body an openai SDK create() call sends: its kwargs with extra_body merged in, unset values dropped."""
    kwargs = dict(create_kwargs)
    extra_body = kwargs.pop("extra_body", None) or {}
    return {
        k: v
        for k, v in {**kwargs, **extra_body}.items()
        if not isinstance(v, (NotGiven, Omit))
    }


def walked_request(create_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """An openai SDK create() call's kwargs as a provider built them: the conversation fields it passes through extra_body are back at the top level, and extra_body holds only what the provider put there."""
    kwargs = dict(create_kwargs)
    extra_body = dict(kwargs.pop("extra_body", None) or {})
    for field in ("input", "messages", "tools"):
        if field in extra_body:
            kwargs[field] = extra_body.pop(field)
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs
