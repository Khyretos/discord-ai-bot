import asyncio
import logging
from typing import Dict, List, Optional

import aiohttp
from ddgs import DDGS

logger = logging.getLogger(__name__)


class WebSearch:
    def __init__(
        self,
        provider: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.api_key = api_key
        self.api_base = api_base

    async def search(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        """Perform a web search and return a list of results with title, snippet, link."""
        if self.provider == "duckduckgo":
            return await self._search_duckduckgo(query, num_results)
        elif self.provider == "serper":
            return await self._search_serper(query, num_results)
        elif self.provider == "brave":
            return await self._search_brave(query, num_results)
        elif self.provider == "searxng":
            return await self._search_searxng(query, num_results)
        else:
            logger.warning(f"Unknown search provider: {self.provider}")
            return []

    async def _search_duckduckgo(
        self, query: str, num_results: int
    ) -> List[Dict[str, str]]:
        logger.debug(f"DDG search: {query}")

        loop = asyncio.get_event_loop()
        try:
            results = await loop.run_in_executor(
                None, lambda: list(DDGS().text(query, max_results=num_results))
            )
            formatted = []
            for r in results:
                formatted.append(
                    {
                        "title": r.get("title", ""),
                        "snippet": r.get("body", ""),
                        "link": r.get("href", ""),
                    }
                )
            logger.debug(f"DDG returned {len(formatted)} results")
            return formatted
        except Exception as e:
            logger.error(f"DuckDuckGo search error: {e}")
            return []

    async def _search_serper(
        self, query: str, num_results: int
    ) -> List[Dict[str, str]]:
        if not self.api_key:
            logger.error("Serper API key missing")
            return []
        url = "https://google.serper.dev/search"
        headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}
        payload = {"q": query, "num": num_results}
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"Serper error {resp.status}: {await resp.text()}")
                        return []
                    data = await resp.json()
                    organic = data.get("organic", [])
                    results = []
                    for item in organic[:num_results]:
                        results.append(
                            {
                                "title": item.get("title", ""),
                                "snippet": item.get("snippet", ""),
                                "link": item.get("link", ""),
                            }
                        )
                    return results
            except Exception as e:
                logger.error(f"Serper search error: {e}")
                return []

    async def _search_brave(self, query: str, num_results: int) -> List[Dict[str, str]]:
        if not self.api_key:
            logger.error("Brave API key missing")
            return []
        url = "https://api.search.brave.com/res/v1/web/search"
        params = {"q": query, "count": num_results}
        headers = {"Accept": "application/json", "X-Subscription-Token": self.api_key}
        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(url, params=params, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"Brave error {resp.status}: {await resp.text()}")
                        return []
                    data = await resp.json()
                    web_results = data.get("web", {}).get("results", [])
                    results = []
                    for item in web_results:
                        results.append(
                            {
                                "title": item.get("title", ""),
                                "snippet": item.get("description", ""),
                                "link": item.get("url", ""),
                            }
                        )
                    return results
            except Exception as e:
                logger.error(f"Brave search error: {e}")
                return []

    async def search_lang(self, query: str, num_results: int, language: str) -> List[Dict[str, str]]:
        """Search in one language (SearXNG only; other providers search normally)."""
        if self.provider != "searxng":
            return await self.search(query, num_results)
        return await self._search_searxng(query, num_results, language=language)

    async def search_images(self, query: str, num_results: int = 8) -> List[Dict[str, str]]:
        """Image search (SearXNG only): title, link (the page), img (the picture)."""
        if self.provider != "searxng":
            return []
        return await self._search_searxng(query, num_results, category="images")

    async def _search_searxng(
        self, query: str, num_results: int, category: str = "", language: str = ""
    ) -> List[Dict[str, str]]:
        if not self.api_base:
            logger.error("SearXNG API base missing")
            return []
        url = self.api_base.rstrip("/") + "/search"
        params = {"q": query, "format": "json", "number_of_results": num_results}
        if category:
            params["categories"] = category
        if language:
            params["language"] = language
        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        logger.error(
                            f"SearXNG error {resp.status}: {await resp.text()}"
                        )
                        return []
                    data = await resp.json()
                    results = data.get("results", [])
                    formatted = []
                    if category == "images":
                        results = [r for r in results if r.get("img_src")]
                    for item in results[:num_results]:
                        row = {
                            "title": item.get("title", ""),
                            "snippet": item.get("content", ""),
                            "link": item.get("url", ""),
                        }
                        if item.get("publishedDate"):
                            row["date"] = str(item["publishedDate"])[:10]
                        if item.get("img_src"):
                            row["img"] = item["img_src"]
                        formatted.append(row)
                    return formatted
            except Exception as e:
                logger.error(f"SearXNG search error: {e}")
                return []
