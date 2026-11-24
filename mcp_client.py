"""Connects to Robinhood's MCP server with OAuth (browser sign-in once; tokens cached on disk).

Written against the `mcp` Python SDK 2.3.0 (pinned in requirements.txt).
"""
from __future__ import annotations

import json
import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import anyio
import httpx2
from mcp import types
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider, TokenStorage
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken


class FileTokenStorage(TokenStorage):
    """Keeps the OAuth tokens in a 0600 JSON file so you only sign in once."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data))
        os.chmod(self.path, 0o600)

    async def get_tokens(self) -> OAuthToken | None:
        t = self.data.get("tokens")
        return OAuthToken.model_validate(t) if t else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        self._save()

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        c = self.data.get("client_info")
        return OAuthClientInformationFull.model_validate(c) if c else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        self._save()


class _CallbackServer:
    """Tiny localhost server that receives the OAuth redirect."""

    def __init__(self, port: int):
        self.port, self.result, self.error = port, None, None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path != "/callback" or not ("code" in q or "error" in q):
                    self.send_response(404)  # e.g. the browser asking for /favicon.ico
                    self.end_headers()
                    return
                if "code" in q:
                    outer.result = {k: q[k][0] for k in ("code", "state", "iss") if k in q}
                    msg, status = "Signed in. You can close this tab and return to the terminal.", 200
                else:
                    outer.error = q.get("error", ["unknown error"])[0]
                    msg, status = f"Sign-in failed: {outer.error}", 400
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(msg.encode())

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("localhost", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def _read_pasted_url(self):
        """Fallback: the user pastes the redirect URL if the browser couldn't reach localhost."""
        try:
            line = input()
        except EOFError:
            return
        q = parse_qs(urlparse(line.strip()).query)
        if "code" in q and self.result is None:
            self.result = {k: q[k][0] for k in ("code", "state", "iss") if k in q}
        elif "error" in q:
            self.error = q["error"][0]

    async def wait(self, timeout: float = 900) -> AuthorizationCodeResult:
        threading.Thread(target=self._read_pasted_url, daemon=True).start()
        try:
            with anyio.fail_after(timeout):
                while self.result is None and self.error is None:
                    await anyio.sleep(0.25)
            if self.error:
                raise RuntimeError(f"Robinhood sign-in failed: {self.error}")
            return AuthorizationCodeResult(code=self.result["code"], state=self.result.get("state"),
                                           iss=self.result.get("iss"))
        finally:
            self.httpd.shutdown()


@asynccontextmanager
async def connect(server_url: str, token_file: Path, callback_port: int = 3030):
    redirect_uri = f"http://localhost:{callback_port}/callback"
    callback: dict[str, _CallbackServer] = {}

    async def redirect_handler(authorization_url: str) -> None:
        callback["server"] = _CallbackServer(callback_port)
        print(f"\nSign in to Robinhood in your browser to authorize the agent (15 minutes):\n"
              f"  {authorization_url}\n\nIf the browser ends on a page at localhost:{callback_port} that "
              f"won't load, copy that page's full URL, paste it here and press Enter.\n")
        webbrowser.open(authorization_url)

    async def callback_handler() -> AuthorizationCodeResult:
        return await callback["server"].wait()

    oauth = OAuthClientProvider(
        server_url=server_url,
        client_metadata=OAuthClientMetadata.model_validate({
            "client_name": "Personal trading agent",
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
        }),
        storage=FileTokenStorage(token_file),
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )
    async with httpx2.AsyncClient(auth=oauth, timeout=httpx2.Timeout(30.0, read=300.0)) as http:
        async with streamable_http_client(url=server_url, http_client=http) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def list_all_tools(session: ClientSession) -> list[types.Tool]:
    tools, cursor = [], None
    while True:
        params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
        page = await session.list_tools(params=params)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if not cursor:
            return tools


def result_to_text(result) -> tuple[str, bool]:
    """Flatten an MCP CallToolResult into (text, is_error)."""
    parts = []
    for block in getattr(result, "content", None) or []:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
        else:
            parts.append(f"[{getattr(block, 'type', 'non-text')} content omitted]")
    structured = getattr(result, "structured_content", None)
    if not parts and structured is not None:
        parts.append(json.dumps(structured))
    return "\n".join(parts) or "(empty result)", bool(getattr(result, "is_error", False))
