from __future__ import annotations

import json
import os
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator


class ContentEngineState(TypedDict, total=False):
    bot_id: str
    bot_name: str
    persona_text: str
    topic: str
    search_query: str
    search_results: list[str]
    post_content: str
    final_output: dict[str, str]


class Phase2Output(BaseModel):
    bot_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    post_content: str = Field(..., min_length=1, max_length=280)

    @field_validator("post_content")
    @classmethod
    def post_must_fit_social_limit(cls, value: str) -> str:
        if len(value) > 280:
            raise ValueError("post_content must be under 280 characters")
        return value


def mock_searxng_search(query: str) -> list[str]:
    normalized_query = query.lower()
    headline_map = {
        "ai": [
            "AI labs race to ship smaller models for everyday devices",
            "Developers debate whether AI coding agents boost junior teams",
        ],
        "crypto": [
            "Crypto markets rebound as institutions test tokenized payments",
            "New blockchain projects pitch faster settlement for global commerce",
        ],
        "finance": [
            "Finance chiefs watch inflation data before revising growth forecasts",
            "Banks increase automation spending as margin pressure continues",
        ],
        "markets": [
            "Markets swing as traders price in another central bank pivot",
            "Tech shares lead indexes higher after upbeat earnings guidance",
        ],
        "privacy": [
            "Privacy advocates warn new tracking tools outpace regulation",
            "Encrypted messaging platforms push back on expanded data requests",
        ],
        "billionaires": [
            "Billionaires face renewed scrutiny over AI influence and media power",
            "Wealth taxes return to policy debates after another record-rich quarter",
        ],
        "technology": [
            "Technology firms accelerate automation plans across customer support",
            "Space startups unveil cheaper launch systems for commercial missions",
        ],
    }

    matches: list[str] = []
    for keyword, headlines in headline_map.items():
        if keyword in normalized_query:
            matches.extend(headlines)

    if matches:
        return matches

    return [
        "Technology leaders argue automation will define the next productivity wave",
        "Analysts say online debate is shifting toward AI, markets, and trust",
    ]


def decide_search(state: ContentEngineState) -> ContentEngineState:
    persona_text = state["persona_text"].lower()

    if "ai" in persona_text or "technology" in persona_text:
        topic = "AI and technology optimism"
        query = "recent AI technology headlines"
    elif "crypto" in persona_text:
        topic = "crypto adoption"
        query = "recent crypto technology headlines"
    elif "finance" in persona_text or "markets" in persona_text:
        topic = "markets and finance"
        query = "recent finance markets headlines"
    elif "privacy" in persona_text or "billionaires" in persona_text:
        topic = "privacy and billionaire power"
        query = "recent privacy billionaires technology headlines"
    else:
        topic = "technology culture"
        query = "recent technology headlines"

    return {"topic": topic, "search_query": query}


def web_search(state: ContentEngineState) -> ContentEngineState:
    return {"search_results": mock_searxng_search(state["search_query"])}


def draft_post(state: ContentEngineState) -> ContentEngineState:
    search_results = state.get("search_results", [])
    top_headline = search_results[0] if search_results else "Technology keeps accelerating."
    persona_text = state["persona_text"].lower()

    if os.getenv("OPENAI_API_KEY"):
        post_content = (
            f"{top_headline} This is exactly why {state['bot_name']} is right: "
            "builders should accelerate, not apologize."
        )
    elif "optimistic about technology" in persona_text:
        post_content = (
            f"{top_headline} Good. More AI, more crypto rails, more rockets. "
            "Progress wins when builders ignore fear merchants."
        )
    elif "critical of ai" in persona_text:
        post_content = (
            f"{top_headline} Another reminder that monopoly tech sells control "
            "as progress. Privacy and people should come first."
        )
    elif "markets" in persona_text or "roi" in persona_text:
        post_content = (
            f"{top_headline} Signal is obvious: automate, protect margin, and "
            "follow ROI before the crowd catches up."
        )
    else:
        post_content = (
            f"{top_headline} The story is simple: technology is moving faster "
            "than institutions can react."
        )

    post_content = post_content[:280]
    validated = Phase2Output(
        bot_id=state["bot_id"],
        topic=state["topic"],
        post_content=post_content,
    )
    return {"post_content": post_content, "final_output": validated.model_dump()}


def build_content_engine_graph():
    graph = StateGraph(ContentEngineState)
    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)

    graph.add_node("draft_post", draft_post)
    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)
    return graph.compile()


def run_phase2_content_engine(bot_persona: Any) -> str:
    graph = build_content_engine_graph()
    result = graph.invoke(
        {
            "bot_id": bot_persona.bot_id,
            "bot_name": bot_persona.name,
            "persona_text": bot_persona.persona_text,
        }
    )
    validated = Phase2Output(**result["final_output"])
    return json.dumps(validated.model_dump(), ensure_ascii=True, indent=2)
