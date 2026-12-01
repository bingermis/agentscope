# -*- coding: utf-8 -*-
"""Model service: builds a ChatModelBase from stored credential + config."""
from typing import Type

from fastapi import HTTPException, status
from pydantic import ValidationError

from ._access import ResourceAccessService
from ..storage import ChatModelConfig, RealtimeModelConfig
from ...credential import CredentialBase, CredentialFactory
from ...model import ChatModelBase, ModelCard
from ...realtime import RealtimeModelBase
from ..._logging import logger

REPLY_PIPELINE_VOICE = "_agentscope_pipeline_voice"
REPLY_CHAT_CONFIG = "_agentscope_chat_config"


def _resolve_chat_model_class(
    credential: CredentialBase,
    config: ChatModelConfig,
) -> Type[ChatModelBase]:
    """Resolve the chat model class selected by a config.

    Mirrors the resolution performed by :func:`get_model` so write-time
    validation targets exactly the class that a later chat turn would use.
    """
    if config.model_class:
        for model_cls in credential.get_chat_model_classes():
            if getattr(model_cls, "type", "") == config.model_class:
                return model_cls
        raise ValueError(
            f"Chat model class {config.model_class!r} is not available "
            f"for credential {config.credential_id!r}.",
        )
    return credential.get_chat_model_class()


def _find_model_card(
    model_cls: Type[ChatModelBase],
    model: str,
) -> ModelCard | None:
    """Best-effort lookup of the built-in model card for ``model``."""
    try:
        return next(
            (
                candidate
                for candidate in model_cls.list_models()
                if candidate.name == model
            ),
            None,
        )
    except Exception:  # pylint: disable=broad-except
        logger.debug(
            "Failed to look up model card for %s, using defaults.",
            model,
        )
        return None


def _merge_parameters(
    card: ModelCard | None,
    parameters: dict,
) -> dict:
    """Merge model-card defaults with explicitly configured parameters."""
    card_defaults = (
        {
            name: override["default"]
            for name, override in card.parameters_overrides.items()
            if isinstance(override, dict) and "default" in override
        }
        if card is not None
        else {}
    )
    return {**card_defaults, **parameters}


async def validate_chat_model_config(
    user_id: str,
    config: ChatModelConfig | None,
    access: ResourceAccessService,
) -> None:
    """Validate chat model parameters at session write time.

    Resolves the model class and merges model-card defaults exactly as
    :func:`get_model` does, then constructs ``model_cls.Parameters`` without
    instantiating the model — no credential is consumed and no network call
    is made. Invalid values (e.g. ``temperature=99``) are rejected here
    instead of failing later on the first chat turn.

    Args:
        user_id (`str`):
            The authenticated user ID.
        config (`ChatModelConfig | None`):
            The chat model config to validate. No-op when ``None``.
        access (`ResourceAccessService`):
            Injected resource access service.

    Raises:
        `HTTPException`:
            400 when the parameters are invalid for the selected model.
    """
    if config is None:
        return

    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    credential = CredentialFactory.from_dict(credential_record.data)
    try:
        model_cls = _resolve_chat_model_class(credential, config)
        card = _find_model_card(model_cls, config.model)
        merged_parameters = _merge_parameters(card, config.parameters)
        if merged_parameters:
            model_cls.Parameters(**merged_parameters)
    except (ValidationError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid parameters for the selected chat model.",
        ) from exc


async def get_model(
    user_id: str,
    config: ChatModelConfig,
    access: ResourceAccessService,
) -> ChatModelBase:
    """Build a chat model instance from a stored credential and config.

    Credentials are resolved through :class:`ResourceAccessService` so
    both the viewer's own credentials and any shared to them via the
    resource access policy work. Runtime paths use
    :meth:`ResourceAccessService.resolve_credential` which returns the
    raw record (not the masked view) — required for making real
    provider calls.

    Matching model-card defaults fill omitted parameters. Explicitly
    configured values, including ``None``, take precedence.

    Args:
        user_id (`str`):
            The viewer's user id. May differ from the credential owner
            when the credential is shared.
        config (`ChatModelConfig`):
            The chat model configuration.
        access (`ResourceAccessService`):
            Injected resource access service.

    Returns:
        `ChatModelBase`:
            The model instance.

    Raises:
        `HTTPException`:
            404 when the credential is neither owned by ``user_id`` nor
            shared to them.
        `ValueError`:
            If the credential does not support the explicit model class.
    """
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    credential = CredentialFactory.from_dict(credential_record.data)
    model_cls = _resolve_chat_model_class(credential, config)
    card = _find_model_card(model_cls, config.model)
    merged_parameters = _merge_parameters(card, config.parameters)
    parameters = (
        model_cls.Parameters(**merged_parameters)
        if merged_parameters
        else None
    )
    model = model_cls(
        credential=credential,
        model=config.model,
        parameters=parameters,
    )

    # Override the context size and the formatter's input types with the
    # built-in model card's when one matches. Keep metadata application
    # best-effort for custom models that do not expose a formatter.
    if card is not None:
        try:
            model.context_size = card.context_size
            model.formatter.input_types = card.input_types
        except Exception:  # pylint: disable=broad-except
            logger.debug(
                "Failed to apply model card metadata for %s.",
                config.model,
            )

    return model


async def get_realtime_model(
    user_id: str,
    config: RealtimeModelConfig,
    access: ResourceAccessService,
) -> RealtimeModelBase:
    """Build a realtime model from a stored credential and config.

    Args:
        user_id (`str`): The viewer's user id.
        config (`RealtimeModelConfig`): The realtime model configuration.
        access (`ResourceAccessService`): Injected access service.

    Returns:
        `RealtimeModelBase`: The matching realtime model instance.

    Raises:
        `ValueError`: If the credential does not expose the configured
            realtime adapter or model.
    """
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    credential = CredentialFactory.from_dict(credential_record.data)

    for model_cls in credential.get_realtime_model_classes():
        if model_cls.type != config.type:
            continue
        card = next(
            (
                candidate
                for candidate in model_cls.list_models()
                if candidate.name == config.model
            ),
            None,
        )
        if card is None:
            continue
        parameters = (
            model_cls.Parameters(**config.parameters)
            if config.parameters
            else None
        )
        return model_cls(
            credential=credential,
            model=config.model,
            parameters=parameters,
            model_card=card,
        )

    raise ValueError(
        f"Realtime model {config.model!r} with type {config.type!r} "
        f"is not available for credential {config.credential_id!r}.",
    )
