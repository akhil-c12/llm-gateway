from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from llm_gateway.api.errors import GatewayError
from llm_gateway.db import ApiKey
from llm_gateway.services import Services


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


async def require_api_key(request: Request, services: ServicesDep) -> ApiKey:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise GatewayError(401, "Missing bearer token", "authentication_error", "missing_api_key")
    key = await services.db.find_active_key(token.strip())
    if key is None:
        raise GatewayError(401, "Invalid API key", "authentication_error", "invalid_api_key")
    return key


ApiKeyDep = Annotated[ApiKey, Depends(require_api_key)]
