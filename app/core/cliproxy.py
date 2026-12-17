"""Optional personal OpenAI route. OAuth credentials stay on the owner's machine."""

import logging
from contextlib import contextmanager
from ipaddress import IPv4Address, IPv4Network

import httpx
from openai import APIConnectionError, AsyncOpenAI, InternalServerError

from app.core.config import Settings

logger = logging.getLogger(__name__)


@contextmanager
def fallback_on_outage():
    """Only around opening a request. Never replay accepted streams or invalid grants."""
    try:
        yield
    except (httpx.ConnectError, httpx.ConnectTimeout, InternalServerError):
        pass
    except httpx.HTTPStatusError as exc:
        if not exc.response.is_server_error:
            raise
    except APIConnectionError as exc:
        if not isinstance(exc.__cause__, (httpx.ConnectError, httpx.ConnectTimeout)):
            raise
    else:
        return
    logger.warning("CLIProxy unavailable, routing this request through OpenRouter")


class CLIProxy:
    def __init__(self, settings: Settings, *, transport=None):
        host = IPv4Address(settings.cliproxy_host)
        key = settings.cliproxy_api_key.get_secret_value()
        self.owner = settings.cliproxy_owner.strip()
        self.background = settings.cliproxy_background
        if host not in IPv4Network("100.64.0.0/10") or not self.owner or len(key) < 32:
            raise ValueError("CLIProxy requires a Tailscale IP, owner ID and dedicated key")
        url = f"http://{host}:8317/synapse/v1/"
        self.http = httpx.AsyncClient(
            base_url=url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(300, connect=5),
            trust_env=False,
            transport=transport,
        )
        self.sdk = AsyncOpenAI(
            api_key=key, base_url=url, http_client=self.http, max_retries=0, timeout=120
        )

    @classmethod
    def configured(cls, settings: Settings):
        if not (
            settings.cliproxy_host
            or settings.cliproxy_owner
            or settings.cliproxy_api_key
            or settings.cliproxy_background
        ):
            return None
        return cls(settings)

    def matches(self, owner: str | None, model: str, *, background=False) -> bool:
        return (
            owner == self.owner
            and model.startswith("openai/")
            and (not background or self.background)
        )

    async def close(self):
        await self.sdk.close()
