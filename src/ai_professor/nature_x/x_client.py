"""Minimal X API v2 client (read via bearer; write when user tokens exist)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode

import httpx

logger = logging.getLogger(__name__)

API_BASE = "https://api.x.com/2"


class XAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass
class XCredentials:
    api_key: str | None = None
    api_secret: str | None = None
    bearer_token: str | None = None
    access_token: str | None = None
    access_token_secret: str | None = None

    @property
    def can_read(self) -> bool:
        return bool(self.bearer_token or (self.api_key and self.access_token))

    @property
    def can_write(self) -> bool:
        return bool(
            self.api_key
            and self.api_secret
            and self.access_token
            and self.access_token_secret
        )


def _percent_encode(value: str) -> str:
    return quote(str(value), safe="~-._")


class XClient:
    def __init__(self, credentials: XCredentials, *, timeout: float = 30.0) -> None:
        self.credentials = credentials
        self.timeout = timeout

    def _bearer_headers(self) -> dict[str, str]:
        if not self.credentials.bearer_token:
            raise XAPIError("X_BEARER_TOKEN is not configured")
        return {
            "Authorization": f"Bearer {self.credentials.bearer_token}",
            "Content-Type": "application/json",
        }

    def _oauth1_header(self, method: str, url: str, params: dict[str, str] | None = None) -> str:
        creds = self.credentials
        if not creds.can_write:
            raise XAPIError(
                "X write credentials incomplete. Set X_API_KEY, X_API_SECRET, "
                "X_ACCESS_TOKEN, and X_ACCESS_TOKEN_SECRET."
            )
        oauth_params = {
            "oauth_consumer_key": creds.api_key or "",
            "oauth_nonce": hashlib.sha1(f"{time.time_ns()}".encode()).hexdigest(),
            "oauth_signature_method": "HMAC-SHA1",
            "oauth_timestamp": str(int(time.time())),
            "oauth_token": creds.access_token or "",
            "oauth_version": "1.0",
        }
        all_params = {**(params or {}), **oauth_params}
        param_str = "&".join(
            f"{_percent_encode(k)}={_percent_encode(all_params[k])}"
            for k in sorted(all_params)
        )
        base = "&".join(
            [
                method.upper(),
                _percent_encode(url),
                _percent_encode(param_str),
            ]
        )
        signing_key = (
            f"{_percent_encode(creds.api_secret or '')}&"
            f"{_percent_encode(creds.access_token_secret or '')}"
        )
        digest = hmac.new(signing_key.encode(), base.encode(), hashlib.sha1).digest()
        import base64

        oauth_params["oauth_signature"] = base64.b64encode(digest).decode()
        return "OAuth " + ", ".join(
            f'{_percent_encode(k)}="{_percent_encode(oauth_params[k])}"'
            for k in sorted(oauth_params)
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        write: bool = False,
    ) -> dict[str, Any]:
        url = f"{API_BASE}{path}"
        query = {k: str(v) for k, v in (params or {}).items() if v is not None}
        if write:
            headers = {
                "Authorization": self._oauth1_header(method, url, query if method.upper() == "GET" else None),
                "Content-Type": "application/json",
            }
        else:
            headers = self._bearer_headers()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.request(
                method,
                url,
                params=query or None,
                json=json_body,
                headers=headers,
            )
        try:
            payload = response.json()
        except Exception:
            payload = {"raw": response.text}
        if response.status_code >= 400:
            detail = payload.get("detail") if isinstance(payload, dict) else payload
            title = ""
            if isinstance(payload, dict):
                title = str(payload.get("title") or payload.get("error") or "")
            raise XAPIError(
                f"X API {method} {path} failed ({response.status_code}): {title or detail}",
                status_code=response.status_code,
                body=payload,
            )
        return payload if isinstance(payload, dict) else {"data": payload}

    def get_user_by_username(self, username: str) -> dict[str, Any]:
        handle = username.lstrip("@")
        payload = self._request("GET", f"/users/by/username/{handle}")
        data = payload.get("data") or {}
        if not data.get("id"):
            raise XAPIError(f"User @{handle} not found", body=payload)
        return data

    def get_user_tweets(
        self,
        user_id: str,
        *,
        since_id: str | None = None,
        max_results: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "max_results": max(5, min(100, max_results)),
            "tweet.fields": "created_at,entities,lang,conversation_id,referenced_tweets",
            "exclude": "retweets,replies",
        }
        if since_id:
            params["since_id"] = since_id
        payload = self._request("GET", f"/users/{user_id}/tweets", params=params)
        data = payload.get("data") or []
        return list(data) if isinstance(data, list) else []

    def create_tweet(self, text: str, *, in_reply_to_tweet_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"text": text}
        if in_reply_to_tweet_id:
            body["reply"] = {"in_reply_to_tweet_id": str(in_reply_to_tweet_id)}
        payload = self._request("POST", "/tweets", json_body=body, write=True)
        data = payload.get("data") or {}
        if not data.get("id"):
            raise XAPIError("Create tweet response missing id", body=payload)
        return data

    def delete_tweet(self, tweet_id: str) -> None:
        self._request("DELETE", f"/tweets/{tweet_id}", write=True)
