from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html
import re
from typing import Any
import xml.etree.ElementTree as ET

import httpx

from app.config import get_settings
from app.events import emit_agent_event
from app.knowledge.graph_store import get_graph_store
from app.knowledge.store import get_knowledge_store

DAILY_DOC_ID = "daily-pulse-today"

WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Rime fog",
    51: "Light drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    80: "Rain showers",
    95: "Thunderstorm",
}

_last_pulse: dict[str, Any] | None = None
_pulse_lock = asyncio.Lock()


async def _fetch_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


async def _fetch_rss_headlines(client: httpx.AsyncClient, url: str, limit: int = 4) -> list[dict[str, str]]:
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[dict[str, str]] = []
        for item in root.findall(".//item")[:limit]:
            raw_title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub_date = item.findtext("pubDate") or ""
            clean_title = html.unescape(re.sub(r"\s+", " ", raw_title)).strip()
            if clean_title:
                items.append({"title": clean_title, "link": link, "published": pub_date})
        return items
    except Exception:
        return []


def _build_pulse_payload(
    *,
    gold: dict | None,
    silver: dict | None,
    fx: dict | None,
    btc: dict | None,
    weather: dict | None,
    world_news: list[dict[str, str]],
    regional_news: list[dict[str, str]],
) -> dict[str, Any]:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    date_label = now.strftime("%Y-%m-%d")

    rates = (fx or {}).get("rates", {})
    usd_inr = rates.get("INR")
    usd_eur = rates.get("EUR")
    usd_gbp = rates.get("GBP")

    gold_usd = float(gold["price"]) if gold and "price" in gold else None
    gold_inr_10g = (
        round((gold_usd * float(usd_inr) / 31.1034768) * 10, 0)
        if gold_usd is not None and usd_inr is not None
        else None
    )
    silver_usd = float(silver["price"]) if silver and "price" in silver else None
    btc_usd = float(btc["data"]["amount"]) if btc and "data" in btc else None

    current_w = (weather or {}).get("current", {})
    temp_c = current_w.get("temperature_2m")
    humidity = current_w.get("relative_humidity_2m")
    w_code = current_w.get("weather_code")
    w_desc = WMO_WEATHER_CODES.get(w_code, "Conditions normal") if w_code is not None else "Unavailable"

    headlines: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    for item in [*regional_news[:3], *world_news[:3]]:
        key = item["title"].lower()
        if key not in seen_titles:
            seen_titles.add(key)
            headlines.append(item)
    headlines = headlines[:5]

    metrics = {
        "date": date_label,
        "updated_at": now.isoformat(),
        "gold_usd_oz": round(gold_usd, 2) if gold_usd is not None else None,
        "gold_inr_10g": int(gold_inr_10g) if gold_inr_10g is not None else None,
        "silver_usd_oz": round(silver_usd, 2) if silver_usd is not None else None,
        "usd_inr": round(float(usd_inr), 2) if usd_inr is not None else None,
        "usd_eur": round(float(usd_eur), 4) if usd_eur is not None else None,
        "usd_gbp": round(float(usd_gbp), 4) if usd_gbp is not None else None,
        "btc_usd": round(btc_usd, 2) if btc_usd is not None else None,
        "weather_city": settings.daily_pulse_city,
        "weather_temp_c": temp_c,
        "weather_humidity": humidity,
        "weather_summary": w_desc,
        "headlines": headlines,
    }

    lines = [f"Daily Intelligence Brief for {date_label} (Updated {now.strftime('%H:%M UTC')}):"]
    if gold_usd is not None:
        inr_note = f" (~INR {int(gold_inr_10g):,}/10g)" if gold_inr_10g is not None else ""
        lines.append(f"- Gold (XAU) Spot Price: ${gold_usd:,.2f} USD/oz{inr_note}.")
    if silver_usd is not None:
        lines.append(f"- Silver (XAG) Spot Price: ${silver_usd:,.2f} USD/oz.")
    if usd_inr is not None:
        lines.append(f"- Currency Exchange Rates: 1 USD = {usd_inr:.2f} INR, {usd_eur:.4f} EUR, {usd_gbp:.4f} GBP.")
    if btc_usd is not None:
        lines.append(f"- Bitcoin (BTC-USD) Spot Price: ${btc_usd:,.2f}.")
    if temp_c is not None:
        lines.append(f"- Weather in {settings.daily_pulse_city}: {temp_c}°C, {w_desc}, humidity {humidity}%.")
    if headlines:
        lines.append("- Major Headlines Today:")
        for item in headlines:
            lines.append(f"  * {item['title']}")

    metrics["brief_text"] = "\n".join(lines)
    return metrics


def _build_pulse_graph(pulse: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    hub_id = "daily-pulse-hub"
    nodes: list[dict] = [
        {
            "id": hub_id,
            "label": f"Today ({pulse['date']})",
            "type": "daily_pulse",
            "summary": "Live daily market, weather, and world news context synced into AI Brain.",
            "value": f"{len(pulse['headlines'])} headlines",
            "neural_path": "knowledge",
        }
    ]
    edges: list[dict] = []

    if pulse["gold_usd_oz"] is not None:
        val = f"${pulse['gold_usd_oz']:,.2f}/oz"
        if pulse["gold_inr_10g"] is not None:
            val += f" · ₹{pulse['gold_inr_10g']:,}/10g"
        nodes.append({
            "id": "daily-gold",
            "label": "Gold (XAU)",
            "type": "market",
            "summary": f"Today's live Gold spot price: {val}",
            "value": val,
            "neural_path": "knowledge",
        })
        edges.append({"source_id": hub_id, "target_id": "daily-gold", "relation": "TRACKS_PRICE"})

    if pulse["silver_usd_oz"] is not None:
        sval = f"${pulse['silver_usd_oz']:,.2f}/oz"
        nodes.append({
            "id": "daily-silver",
            "label": "Silver (XAG)",
            "type": "market",
            "summary": f"Today's live Silver spot price: {sval}",
            "value": sval,
            "neural_path": "knowledge",
        })
        edges.append({"source_id": hub_id, "target_id": "daily-silver", "relation": "TRACKS_PRICE"})

    if pulse["usd_inr"] is not None:
        fx_val = f"₹{pulse['usd_inr']:.2f} / USD"
        nodes.append({
            "id": "daily-fx",
            "label": "USD / INR FX",
            "type": "market",
            "summary": f"Exchange rates: 1 USD = {pulse['usd_inr']:.2f} INR, {pulse['usd_eur']} EUR, {pulse['usd_gbp']} GBP",
            "value": fx_val,
            "neural_path": "reasoning",
        })
        edges.append({"source_id": hub_id, "target_id": "daily-fx", "relation": "FX_RATE"})
        if pulse["gold_usd_oz"] is not None:
            edges.append({"source_id": "daily-fx", "target_id": "daily-gold", "relation": "INFLUENCES"})

    if pulse["btc_usd"] is not None:
        bval = f"${pulse['btc_usd']:,.0f}"
        nodes.append({
            "id": "daily-btc",
            "label": "Bitcoin (BTC)",
            "type": "market",
            "summary": f"Today's live Bitcoin spot price: ${pulse['btc_usd']:,.2f} USD",
            "value": bval,
            "neural_path": "research",
        })
        edges.append({"source_id": hub_id, "target_id": "daily-btc", "relation": "CRYPTO_PRICE"})

    if pulse["weather_temp_c"] is not None:
        wval = f"{pulse['weather_temp_c']}°C · {pulse['weather_summary']}"
        nodes.append({
            "id": "daily-weather",
            "label": f"{pulse['weather_city']} Weather",
            "type": "weather",
            "summary": f"Current conditions in {pulse['weather_city']}: {wval}, humidity {pulse['weather_humidity']}%",
            "value": f"{pulse['weather_temp_c']}°C",
            "neural_path": "general",
        })
        edges.append({"source_id": hub_id, "target_id": "daily-weather", "relation": "LOCAL_WEATHER"})

    for idx, item in enumerate(pulse["headlines"][:4]):
        nid = f"daily-news-{idx + 1}"
        short = item["title"][:34] + ("..." if len(item["title"]) > 34 else "")
        nodes.append({
            "id": nid,
            "label": short,
            "type": "news",
            "summary": item["title"],
            "value": "TODAY",
            "neural_path": "research" if idx % 2 == 0 else "general",
        })
        edges.append({"source_id": hub_id, "target_id": nid, "relation": "HEADLINE_TODAY"})

    return nodes, edges


async def refresh_daily_pulse(*, force: bool = True) -> dict[str, Any]:
    """Fetch live daily prices, weather, and headlines, then sync into Qdrant + Knowledge Graph."""
    global _last_pulse
    async with _pulse_lock:
        if not force and _last_pulse is not None:
            updated = datetime.fromisoformat(_last_pulse["updated_at"])
            age_seconds = (datetime.now(timezone.utc) - updated).total_seconds()
            if age_seconds < 1800:
                return _last_pulse

        settings = get_settings()
        headers = {"User-Agent": "AI-Brain-Daily-Pulse/1.0"}
        async with httpx.AsyncClient(follow_redirects=True, timeout=8.0, headers=headers) as client:
            weather_url = (
                f"https://api.open-meteo.com/v1/forecast?"
                f"latitude={settings.daily_pulse_lat}&longitude={settings.daily_pulse_lon}"
                "&current=temperature_2m,relative_humidity_2m,weather_code"
            )
            country = settings.daily_pulse_news_country.upper()
            gnews_url = f"https://news.google.com/rss?hl=en-{country}&gl={country}&ceid={country}:en"

            gold, silver, fx, btc, weather, world_news, regional_news = await asyncio.gather(
                _fetch_json(client, "https://api.gold-api.com/price/XAU"),
                _fetch_json(client, "https://api.gold-api.com/price/XAG"),
                _fetch_json(client, "https://api.frankfurter.app/latest?from=USD&to=INR,EUR,GBP"),
                _fetch_json(client, "https://api.coinbase.com/v2/prices/BTC-USD/spot"),
                _fetch_json(client, weather_url),
                _fetch_rss_headlines(client, "https://feeds.bbci.co.uk/news/world/rss.xml", 4),
                _fetch_rss_headlines(client, gnews_url, 4),
            )

        pulse = _build_pulse_payload(
            gold=gold,
            silver=silver,
            fx=fx,
            btc=btc,
            weather=weather,
            world_news=world_news,
            regional_news=regional_news,
        )

        # Store in Qdrant + Knowledge Graph so RAG and 3D brain always reflect today's live info.
        await asyncio.to_thread(
            get_knowledge_store().add_document,
            f"Daily Pulse ({pulse['date']})",
            pulse["brief_text"],
            doc_id=DAILY_DOC_ID,
            source_type="daily_pulse",
            source_uri="live://daily-pulse",
            owner_user_id="public",
        )
        nodes, edges = _build_pulse_graph(pulse)
        graph_stats = await asyncio.to_thread(
            get_graph_store().upsert_graph,
            doc_id=DAILY_DOC_ID,
            nodes=nodes,
            edges=edges,
            replace_doc=True,
            owner_user_id="public",
        )
        pulse["graph"] = graph_stats
        _last_pulse = pulse

        await emit_agent_event(
            "knowledge_updated",
            "knowledge",
            "completed",
            f"Synced Daily Pulse ({pulse['date']}): Gold, FX, BTC, weather & {len(pulse['headlines'])} headlines",
            metadata={"doc_id": DAILY_DOC_ID, "source_type": "daily_pulse"},
        )
        return pulse


def get_cached_daily_pulse() -> dict[str, Any] | None:
    return _last_pulse
