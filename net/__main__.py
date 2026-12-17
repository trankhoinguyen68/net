from __future__ import annotations

import logging

import uvicorn

from net.app import create_app
from net.settings import server_host, server_port


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(create_app(), host=server_host(), port=server_port(), log_level="info")


if __name__ == "__main__":
    main()
