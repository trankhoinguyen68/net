from __future__ import annotations

import os
import secrets
import socket

from net.paths import data_dir, prepare_runtime


def server_host() -> str:
    return os.environ.get("NET_HOST", "127.0.0.1")


def server_port() -> int:
    return int(os.environ.get("NET_PORT", "8787"))


def ensure_token() -> str:
    prepare_runtime()
    path = data_dir() / "token"
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    token = secrets.token_urlsafe(32)
    path.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return token


def read_token() -> str:
    return ensure_token()


def _lan_ips() -> list[str]:
    found: list[str] = []
    try:
        import psutil

        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family != socket.AF_INET:
                    continue
                ip = addr.address
                if ip and not ip.startswith("127."):
                    found.append(ip)
    except Exception:
        pass
    if not found:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            sock.close()
            if ip and not ip.startswith("127."):
                found.append(ip)
        except OSError:
            pass
    unique: list[str] = []
    for ip in found:
        if ip not in unique:
            unique.append(ip)
    return unique


def lan_urls(port: int | None = None) -> list[str]:
    port = server_port() if port is None else port
    host = server_host()
    if host in {"::1", "::"}:
        return [f"http://[::1]:{port}"]
    if host not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        address = f"[{host}]" if ":" in host else host
        return [f"http://{address}:{port}"]
    ips = _lan_ips() if host == "0.0.0.0" else []
    return [f"http://{ip}:{port}" for ip in [*ips, "localhost", "127.0.0.1"]]


def settings_payload() -> dict:
    return {
        "token": read_token(),
        "port": server_port(),
        "lan_urls": lan_urls(),
    }
