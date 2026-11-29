"""Live check of the deployed MCP server (used by CI). Not collected by pytest."""

import asyncio
import json
import os
import sys

from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main() -> int:
    token = os.environ.get("CM_ACCESS_TOKEN", "")
    if not token:
        print("CM_ACCESS_TOKEN secret not set; skipping live MCP check.")
        return 0
    url = f"{os.environ.get('BASE', 'https://creator-momentum.onrender.com')}/mcp/{token}"
    async with streamable_http_client(url) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            print("tools:", tools)
            result = await session.call_tool("predict_from_stats", {
                "views": 12000, "age_hours": 10, "channel_subs": 250000, "channel_views": 4e7, "channel_videos": 400})
            text = result.content[0].text
            print(text[:600])
            assert "predicted_views_day7" in json.loads(text)["forecast"]
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
