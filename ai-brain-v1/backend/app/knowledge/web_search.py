from __future__ import annotations

import asyncio
import html
import re
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import httpx

from app.config import get_settings


async def _search_google_news(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict]:
    settings = get_settings()
    country = settings.daily_pulse_news_country.upper()
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-{country}&gl={country}&ceid={country}:en"
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        results: list[dict] = []
        for item in root.findall(".//item")[:limit]:
            title = html.unescape(re.sub(r"\s+", " ", item.findtext("title") or "")).strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if title:
                results.append({
                    "source": "Google News",
                    "title": title,
                    "snippet": f"Published: {pub_date}" if pub_date else title,
                    "url": link,
                })
        return results
    except Exception:
        return []


async def _search_duckduckgo(client: httpx.AsyncClient, query: str) -> list[dict]:
    url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        data = resp.json()
        results: list[dict] = []
        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            results.append({
                "source": data.get("AbstractSource") or "DuckDuckGo",
                "title": data.get("Heading") or query,
                "snippet": abstract,
                "url": data.get("AbstractURL") or "",
            })
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({
                    "source": "DuckDuckGo",
                    "title": (topic.get("Text") or "")[:80],
                    "snippet": topic.get("Text", ""),
                    "url": topic.get("FirstURL") or "",
                })
        return results
    except Exception:
        return []


async def _search_wikipedia(client: httpx.AsyncClient, query: str, limit: int = 2) -> list[dict]:
    url = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(query)}&format=json&srlimit={limit}"
    )
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        items = resp.json().get("query", {}).get("search", [])
        results: list[dict] = []
        for item in items:
            clean_snippet = html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", ""))).strip()
            title = item.get("title", "")
            if title:
                results.append({
                    "source": "Wikipedia",
                    "title": title,
                    "snippet": clean_snippet,
                    "url": f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
                })
        return results
    except Exception:
        return []


async def search_web_live(query: str, max_results: int = 6) -> list[dict]:
    """Query Google News RSS, DuckDuckGo, and Wikipedia concurrently for live web context."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Brain/1.0"}
    async with httpx.AsyncClient(follow_redirects=True, timeout=7.0, headers=headers) as client:
        gnews, ddg, wiki = await asyncio.gather(
            _search_google_news(client, query, limit=4),
            _search_duckduckgo(client, query),
            _search_wikipedia(client, query, limit=2),
        )
    combined = [*gnews, *ddg, *wiki]
    return combined[:max_results]
