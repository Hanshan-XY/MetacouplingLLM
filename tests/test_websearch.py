"""Tests for knowledge/websearch.py — web search integration."""

import sys
from unittest.mock import patch

import pytest

from metacouplingllm.knowledge.websearch import (
    _DuckDuckGoLiteParser,
    _build_search_queries,
    _detect_national_focus,
    _detect_subnational_focus,
    _extract_json_object,
    _resolve_ddg_url,
    _search_stdlib,
    AnthropicWebSearchBackend,
    OpenAIWebSearchBackend,
    annotate_web_citations,
    extract_web_map_signals,
    format_web_context,
    format_web_map_signals_context,
    search_web,
)
from metacouplingllm.prompts.builder import PromptBuilder


# ---------------------------------------------------------------------------
# format_web_context
# ---------------------------------------------------------------------------

class TestFormatWebContext:
    def test_empty_results(self):
        assert format_web_context([]) == ""

    def test_formats_results(self):
        results = [
            {
                "title": "Michigan Pork Exports Rise",
                "model_summary": "Michigan exported $200M in pork last year.",
                "url": "https://example.com/pork",
            },
            {
                "title": "US Pork Trade Data",
                "model_summary": "Top destinations include Japan and Mexico.",
                "url": "https://example.com/trade",
            },
        ]
        text = format_web_context(results)
        assert "WEB SEARCH CONTEXT" in text
        assert "Michigan Pork Exports Rise" in text
        assert "$200M" in text
        assert "Japan and Mexico" in text
        assert "https://example.com/pork" in text

    def test_uses_turn_scoped_w_numbering(self):
        """Web results use [Tk:W1], [Tk:W2] to avoid collision with
        literature [Tk:1] and to mark the conversation turn."""
        results = [
            {"title": "A", "model_summary": "s1", "url": "https://a.com"},
            {"title": "B", "model_summary": "s2", "url": "https://b.com"},
        ]
        text = format_web_context(results)
        # Default turn=1
        assert "[T1:W1]" in text
        assert "[T1:W2]" in text
        # Must NOT contain bare [1] or [2] numbering
        assert "\n1." not in text
        assert "\n2." not in text

    def test_renders_correct_turn_label(self):
        """Passing turn=k must produce [Tk:Wn] headers."""
        results = [
            {"title": "A", "model_summary": "s1", "url": "https://a.com"},
            {"title": "B", "model_summary": "s2", "url": "https://b.com"},
        ]
        text = format_web_context(results, turn=3)
        assert "[T3:W1]" in text
        assert "[T3:W2]" in text
        assert "[T1:W1]" not in text
        assert "WEB SEARCH CONTEXT (turn 3)" in text

    def test_handles_missing_fields(self):
        results = [{"title": "Test", "model_summary": "", "url": ""}]
        text = format_web_context(results)
        assert "Test" in text
        assert "WEB SEARCH CONTEXT" in text


class TestStructuredWebMapSignals:
    def test_extract_web_map_signals_validates_json_output(self):
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.0, max_tokens=None):
                return LLMResponse(
                    content=(
                        '{"focal_country":"Brazil",'
                        '"receiving_systems":[{"country":"China","kind":"direct","confidence":0.91,"evidence":["W1"],"reason":"Explicit importer"}],'
                        '"spillover_systems":[{"country":"United States","kind":"proxy","confidence":0.75,"evidence":["W2"],"reason":"Competing exporter"}],'
                        '"flows":[{"category":"matter","source_country":"Brazil","target_country":"China","kind":"direct","confidence":0.93,"evidence":["W1"],"description":"Soybean exports"}]}'
                    )
                )

        results = [
            {
                "title": "Brazil soybean exports to China",
                "model_summary": "China remains Brazil's largest soybean export market.",
                "url": "https://example.com/china",
            },
            {
                "title": "U.S. and Brazil soybean competitiveness",
                "model_summary": "The United States competes with Brazil in soybean exports.",
                "url": "https://example.com/usa",
            },
        ]

        signals = extract_web_map_signals(
            "Brazil soybean production and exports",
            results,
            MockClient(),
            min_confidence=0.7,
        )

        assert signals is not None
        assert signals["focal_country"] == "BRA"
        assert signals["receiving_systems"][0]["country"] == "CHN"
        assert signals["spillover_systems"][0]["country"] == "USA"
        assert signals["flows"][0]["direction"] == "Brazil → China"

    def test_format_web_map_signals_context(self):
        context = format_web_map_signals_context(
            {
                "focal_country": "BRA",
                "receiving_systems": [
                    {
                        "country": "CHN",
                        "kind": "direct",
                        "confidence": 0.91,
                        "evidence": ["W1"],
                    }
                ],
                "spillover_systems": [],
                "flows": [
                    {
                        "category": "matter",
                        "direction": "Brazil → China",
                        "kind": "direct",
                        "confidence": 0.93,
                        "evidence": ["W1"],
                    }
                ],
            }
        )

        assert "STRUCTURED WEB MAP SIGNALS" in context
        assert "CHN" in context
        assert "Brazil → China" in context

    # --- Evidence cards + suggested follow-up queries -------------------

    def test_evidence_cards_returned_with_per_card_metadata(self):
        """When the LLM emits evidence_cards, each survives normalisation
        with source_id/claims_supported/relevance_score/source_type."""
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.0, max_tokens=None):
                return LLMResponse(content=(
                    '{"focal_country":"Brazil",'
                    '"receiving_systems":[],'
                    '"spillover_systems":[],'
                    '"flows":[],'
                    '"evidence_cards":['
                    '  {"source_id":"W1","claims_supported":'
                    '["soy exports grew 40%","Cerrado biome conversion"],'
                    '"relevance_score":0.92,"source_type":"academic"},'
                    '  {"source_id":"W2","claims_supported":["NAFTA effects"],'
                    '"relevance_score":0.71,"source_type":"news"}'
                    '],'
                    '"suggested_followup_queries":[]}'
                ))

        results = [
            {"title": "Soy 1", "model_summary": "Brazil soy.", "url": "u1"},
            {"title": "Soy 2", "model_summary": "Brazil soy.", "url": "u2"},
        ]
        signals = extract_web_map_signals(
            "Brazil soybean", results, MockClient(), min_confidence=0.7,
        )
        assert signals is not None
        cards = signals["evidence_cards"]
        assert len(cards) == 2
        assert cards[0]["source_id"] == "W1"
        assert cards[0]["source_type"] == "academic"
        assert cards[0]["relevance_score"] == 0.92
        assert "soy exports grew 40%" in cards[0]["claims_supported"]
        assert cards[1]["source_id"] == "W2"
        assert cards[1]["source_type"] == "news"

    def test_evidence_cards_drop_unknown_ids_and_clamp_types(self):
        """Cards with source_ids beyond the available W-id range are
        dropped; bogus source_type values fall back to 'other'."""
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.0, max_tokens=None):
                return LLMResponse(content=(
                    '{"focal_country":"Brazil",'
                    '"receiving_systems":[],"spillover_systems":[],"flows":[],'
                    '"evidence_cards":['
                    '  {"source_id":"W99","claims_supported":["fake"],'
                    '"relevance_score":0.9,"source_type":"academic"},'
                    '  {"source_id":"W1","claims_supported":["real"],'
                    '"relevance_score":0.8,"source_type":"bogus_type"}'
                    '],'
                    '"suggested_followup_queries":[]}'
                ))

        results = [{"title": "x", "model_summary": "x", "url": "u1"}]
        signals = extract_web_map_signals(
            "q", results, MockClient(), min_confidence=0.7,
        )
        assert signals is not None
        cards = signals["evidence_cards"]
        assert len(cards) == 1  # W99 dropped (unknown id)
        assert cards[0]["source_id"] == "W1"
        assert cards[0]["source_type"] == "other"  # bogus_type clamped

    def test_suggested_followup_queries_returned_and_deduped(self):
        """Follow-up queries survive into the result dict, deduped and
        capped at 5 entries."""
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.0, max_tokens=None):
                return LLMResponse(content=(
                    '{"focal_country":"Brazil",'
                    '"receiving_systems":[],"spillover_systems":[],"flows":[],'
                    '"evidence_cards":[],'
                    '"suggested_followup_queries":['
                    '  "Cerrado biome conversion 2024",'
                    '  "soybean farmer income Mato Grosso",'
                    '  "cerrado biome conversion 2024",'
                    '  "NAFTA effects soybean exports",'
                    '  "Brazil-China grain trade",'
                    '  "extra one to overflow",'
                    '  "another overflow"'
                    ']}'
                ))

        results = [{"title": "x", "model_summary": "x", "url": "u1"}]
        signals = extract_web_map_signals(
            "Brazil soybean", results, MockClient(), min_confidence=0.7,
        )
        assert signals is not None
        queries = signals["suggested_followup_queries"]
        assert len(queries) == 5  # capped at 5
        assert "Cerrado biome conversion 2024" in queries
        # Case-insensitive dedup: the third entry (lowercase
        # variant) does not appear separately.
        assert (
            sum(q.lower() == "cerrado biome conversion 2024" for q in queries)
            == 1
        )

    def test_new_fields_default_empty_when_omitted_by_llm(self):
        """Backward compatibility: when LLM omits evidence_cards /
        suggested_followup_queries, defaults are [] and the signals
        dict still contains the keys with the correct types."""
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.0, max_tokens=None):
                # Legacy-style response without the new fields.
                return LLMResponse(content=(
                    '{"focal_country":"Brazil",'
                    '"receiving_systems":[{"country":"China","kind":"direct",'
                    '"confidence":0.91,"evidence":["W1"],"reason":"x"}],'
                    '"spillover_systems":[],"flows":[]}'
                ))

        results = [{"title": "x", "model_summary": "x", "url": "u1"}]
        signals = extract_web_map_signals(
            "q", results, MockClient(), min_confidence=0.7,
        )
        assert signals is not None
        assert "evidence_cards" in signals
        assert "suggested_followup_queries" in signals
        assert signals["evidence_cards"] == []
        assert signals["suggested_followup_queries"] == []

    # --- Strict json_schema mode for OpenAI -----------------------------

    def test_openai_search_passes_strict_json_schema_to_responses_api(self):
        """OpenAIWebSearchBackend.search() sends text.format.json_schema."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(client=MockClient())
        backend.search("test query", max_results=3)

        assert "text" in captured
        text_cfg = captured["text"]
        assert isinstance(text_cfg, dict)
        fmt = text_cfg.get("format", {})
        assert fmt.get("type") == "json_schema"
        assert fmt.get("strict") is True
        assert fmt.get("name") == "web_search_results"
        schema = fmt.get("schema", {})
        # Spot-check schema shape.
        assert "results" in schema.get("properties", {})

    def test_extract_web_map_signals_passes_response_format_for_openai_adapter(
        self,
    ):
        """When the client is an OpenAIAdapter, extract_web_map_signals
        passes a response_format kwarg with the json_schema."""
        from metacouplingllm.llm.client import LLMResponse, OpenAIAdapter

        captured: dict[str, object] = {}

        class MockUnderlyingOpenAI:
            def __init__(self):
                outer = self

                class Comp:
                    @staticmethod
                    def create(**kwargs):
                        captured.update(kwargs)

                        class FakeChoice:
                            def __init__(self):
                                self.message = type(
                                    "M", (),
                                    {"content": (
                                        '{"focal_country":"BRA",'
                                        '"receiving_systems":[],'
                                        '"spillover_systems":[],'
                                        '"flows":[],'
                                        '"evidence_cards":[],'
                                        '"suggested_followup_queries":[]}'
                                    )},
                                )()

                        class FakeResp:
                            choices = [FakeChoice()]
                            usage = None

                        return FakeResp()

                self.chat = type("Chat", (), {"completions": Comp()})()

        adapter = OpenAIAdapter(
            MockUnderlyingOpenAI(), model="gpt-4o-mini",
        )
        results = [{"title": "x", "model_summary": "y", "url": "u"}]
        extract_web_map_signals(
            "q", results, adapter, min_confidence=0.7,
        )
        assert "response_format" in captured
        rf = captured["response_format"]
        assert rf.get("type") == "json_schema"
        js = rf.get("json_schema", {})
        assert js.get("name") == "web_map_signals"
        assert js.get("strict") is True

    def test_openai_backend_passes_blocked_domains_to_filters(self):
        """blocked_domains is forwarded to the OpenAI web_search tool's
        filters.blocked_domains.  Mirrors Anthropic's existing surface."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(
            client=MockClient(),
            blocked_domains=["reddit.com", "quora.com"],
        )
        backend.search("test query", max_results=3)

        tools = captured.get("tools", [])
        assert tools, "no tools sent to the API"
        filters = tools[0].get("filters", {})
        assert filters.get("blocked_domains") == [
            "reddit.com", "quora.com",
        ]

    def test_openai_backend_sends_search_context_size_high_by_default(self):
        """search_context_size defaults to 'high' for quality-first runs."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(client=MockClient())
        backend.search("test query", max_results=3)

        tool = captured.get("tools", [{}])[0]
        assert tool.get("search_context_size") == "high"
        # ``return_token_budget`` defaults to the safe "default" value
        # so callers opt into "unlimited" explicitly.
        assert tool.get("return_token_budget") == "default"

    def test_openai_backend_respects_explicit_context_and_budget_overrides(
        self,
    ):
        """Both new parameters are configurable per-instance."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(
            client=MockClient(),
            search_context_size="medium",
            return_token_budget="unlimited",
        )
        backend.search("q", max_results=1)

        tool = captured.get("tools", [{}])[0]
        assert tool.get("search_context_size") == "medium"
        assert tool.get("return_token_budget") == "unlimited"

    # --- Prompt-quality + tool_choice + max_output_tokens --------------

    def test_openai_search_prompt_contains_source_selection_rules(self):
        """The richer prompt teaches the model to prefer authoritative
        sources and avoid SEO/forum content.  Locks in the
        prompt-engineering improvement so regressions surface."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(client=MockClient())
        backend.search("avocado trade Mexico", max_results=5)

        prompt = captured.get("input", "")
        assert "Source selection rules" in prompt
        assert "peer-reviewed papers" in prompt
        assert "Grounding rules" in prompt
        assert "Do not invent" in prompt
        assert "200-400 words" in prompt

    def test_openai_search_prompt_includes_research_question(self):
        """User's research question is embedded in the prompt body."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(client=MockClient())
        backend.search("specific research query here", max_results=3)

        prompt = captured.get("input", "")
        assert "specific research query here" in prompt

    def test_extract_web_map_signals_prompt_contains_grounding_rules(self):
        """The structured extraction call also teaches grounding
        discipline (no inventing flows, no extrapolation across sources)."""
        from metacouplingllm.llm.client import LLMResponse

        captured_messages: list[object] = []

        class MockClient:
            def chat(self, messages, **kwargs):
                captured_messages.extend(messages)
                return LLMResponse(content=(
                    '{"focal_country":"BRA","receiving_systems":[],'
                    '"spillover_systems":[],"flows":[],'
                    '"evidence_cards":[],"suggested_followup_queries":[]}'
                ))

        results = [{"title": "x", "model_summary": "y", "url": "u"}]
        extract_web_map_signals(
            "q", results, MockClient(), min_confidence=0.7,
        )
        # The user message is the second item in the list.
        user_text = captured_messages[1].content
        assert "Grounding rules" in user_text
        assert "Do NOT invent" in user_text
        assert "Do NOT extrapolate" in user_text

    def test_extract_web_map_signals_prompt_accepts_supranationals(self):
        """The Stage-1 extraction prompt must explicitly permit
        supranational unions as receiving_systems values.  Otherwise
        the LLM (told 'Only include countries') silently drops
        'European Union' mentions, even when a source names the union
        as a destination — observed in the May-2026 avocado trace
        where W8 named 'United States, Japan, Canada, and the
        European Union' as virtual-water destinations and only the
        three sovereign states made it into receiving_systems."""
        from metacouplingllm.llm.client import LLMResponse

        captured_messages: list[object] = []

        class MockClient:
            def chat(self, messages, **kwargs):
                captured_messages.extend(messages)
                return LLMResponse(content=(
                    '{"focal_country":"BRA","receiving_systems":[],'
                    '"spillover_systems":[],"flows":[],'
                    '"evidence_cards":[],"suggested_followup_queries":[]}'
                ))

        results = [{"title": "x", "model_summary": "y", "url": "u"}]
        extract_web_map_signals(
            "q", results, MockClient(), min_confidence=0.7,
        )
        user_text = captured_messages[1].content
        # The discipline marker.
        assert "Supranational unions are accepted" in user_text
        # The four accepted union names must all ship.
        assert "European Union" in user_text
        assert "ASEAN" in user_text
        assert "USMCA" in user_text
        assert "NAFTA" in user_text
        # The prefer-specific-members rule must ship so the LLM
        # doesn't double-count when a source names both.
        assert "prefer the specific" in user_text

    def test_openai_backend_combines_allowed_and_blocked_domains(self):
        """Both allowed and blocked can coexist in the same filters dict."""
        from metacouplingllm.knowledge.websearch import (
            OpenAIWebSearchBackend,
        )

        captured: dict[str, object] = {}

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class MockResponse:
                    output_text = '{"results":[]}'

                    def model_dump(self):
                        return {"output": []}

                return MockResponse()

        class MockClient:
            responses = MockResponses()

        backend = OpenAIWebSearchBackend(
            client=MockClient(),
            allowed_domains=["nature.com"],
            blocked_domains=["reddit.com"],
        )
        backend.search("q", max_results=1)

        filters = captured.get("tools", [{}])[0].get("filters", {})
        assert filters.get("allowed_domains") == ["nature.com"]
        assert filters.get("blocked_domains") == ["reddit.com"]

    def test_extract_web_map_signals_omits_response_format_for_non_openai(
        self,
    ):
        """When the client is NOT an OpenAIAdapter, no response_format
        kwarg is sent (other adapters' chat() signatures don't accept it)."""
        from metacouplingllm.llm.client import LLMResponse

        captured: dict[str, object] = {}

        class GenericClient:
            def chat(self, messages, **kwargs):
                captured.update(kwargs)
                return LLMResponse(content=(
                    '{"focal_country":"BRA",'
                    '"receiving_systems":[],"spillover_systems":[],'
                    '"flows":[],"evidence_cards":[],'
                    '"suggested_followup_queries":[]}'
                ))

        results = [{"title": "x", "model_summary": "y", "url": "u"}]
        extract_web_map_signals(
            "q", results, GenericClient(), min_confidence=0.7,
        )
        assert "response_format" not in captured

    # --- Legacy snippet → model_summary shim ----------------------------

    def test_normalise_backend_results_emits_model_summary_only(self):
        """Normaliser output ALWAYS uses model_summary; snippet key
        from the input is mapped onto model_summary."""
        from metacouplingllm.knowledge.websearch import (
            _normalise_backend_results,
        )
        normalised = _normalise_backend_results(
            [
                {
                    "title": "T1",
                    "url": "https://e.com/1",
                    "snippet": "legacy summary text",
                },
            ],
            max_results=10,
        )
        assert len(normalised) == 1
        assert normalised[0]["model_summary"] == "legacy summary text"
        assert "snippet" not in normalised[0]

    def test_normalise_backend_results_prefers_model_summary_over_snippet(
        self,
    ):
        """When BOTH keys are present, model_summary wins."""
        from metacouplingllm.knowledge.websearch import (
            _normalise_backend_results,
        )
        normalised = _normalise_backend_results(
            [
                {
                    "title": "T1",
                    "url": "https://e.com/1",
                    "model_summary": "new summary",
                    "snippet": "old summary",
                },
            ],
            max_results=10,
        )
        assert normalised[0]["model_summary"] == "new summary"
        assert "snippet" not in normalised[0]

    def test_format_includes_evidence_cards_and_followups(self):
        """The formatter renders both new sections when present."""
        context = format_web_map_signals_context({
            "focal_country": "BRA",
            "receiving_systems": [],
            "spillover_systems": [],
            "flows": [],
            "evidence_cards": [
                {
                    "source_id": "W1",
                    "claims_supported": ["soy exports growth", "NAFTA"],
                    "relevance_score": 0.92,
                    "source_type": "academic",
                },
            ],
            "suggested_followup_queries": [
                "Cerrado biome conversion 2024",
                "NAFTA effects on soybean",
            ],
        })
        assert "EVIDENCE CARDS" in context
        assert "[W1]" in context
        assert "academic" in context
        assert "0.92" in context
        assert "soy exports growth" in context
        assert "SUGGESTED FOLLOW-UP WEB SEARCHES" in context
        assert "Cerrado biome conversion 2024" in context

    # ------------------------------------------------------------------
    # Supranational normalization (PR #24).  PR #22 taught the Stage-1
    # LLM to emit "European Union" / "ASEAN" / "USMCA" / "NAFTA" as
    # valid ``country`` values, but the post-extraction normalizer in
    # ``extract_web_map_signals`` was previously calling only
    # ``resolve_country_code()`` which doesn't consult
    # ``_SUPRANATIONAL_ALIASES``.  Result: every LLM-emitted
    # supranational receiver/flow was silently dropped.  Observed in
    # the Brazil-soy → EU trace where the LLM correctly emitted
    # ``{"country": "European Union", "confidence": 0.98, ...}`` but
    # the final pipeline output had ``receiving_systems: []``.
    # ------------------------------------------------------------------

    def _make_capturing_client(self, raw_json):
        """Build an LLM stub that returns ``raw_json`` as response.content."""
        from metacouplingllm.llm.client import LLMResponse

        class _Stub:
            def chat(self, messages, **kwargs):
                return LLMResponse(content=raw_json)

        return _Stub()

    def test_extract_signals_accepts_european_union_as_receiver(self):
        """Bug B fix: 'European Union' as country survives normalization
        with supranational_members populated (all 27 EU ISO codes)."""
        import json

        raw = json.dumps({
            "focal_country": "Brazil",
            "receiving_systems": [
                {
                    "country": "European Union",
                    "kind": "direct",
                    "confidence": 0.98,
                    "evidence": ["W1"],
                    "reason": "Brazil exports soy to EU",
                },
            ],
            "spillover_systems": [],
            "flows": [],
            "evidence_cards": [],
            "suggested_followup_queries": [],
        })
        client = self._make_capturing_client(raw)
        signals = extract_web_map_signals(
            "Brazil soy", [{"title": "x", "model_summary": "y", "url": "u"}],
            client, min_confidence=0.7,
        )
        assert signals is not None
        recv = signals["receiving_systems"]
        assert len(recv) == 1
        eu = recv[0]
        assert eu["country"] == "European Union"
        assert eu["confidence"] == 0.98
        # supranational_members carries all 27 EU member ISO codes.
        members = eu.get("supranational_members")
        assert isinstance(members, list)
        assert len(members) == 27
        assert "DEU" in members
        assert "FRA" in members

    def test_extract_signals_accepts_eu_abbreviation_canonicalises_name(self):
        """LLM may emit 'EU', 'e.u.', or 'European Union' — all
        collapse to the canonical display name 'European Union'."""
        import json

        for variant in ["EU", "european union", "European Union"]:
            raw = json.dumps({
                "focal_country": "Brazil",
                "receiving_systems": [
                    {
                        "country": variant,
                        "kind": "direct",
                        "confidence": 0.95,
                        "evidence": ["W1"],
                        "reason": "test",
                    },
                ],
                "spillover_systems": [],
                "flows": [],
                "evidence_cards": [],
                "suggested_followup_queries": [],
            })
            client = self._make_capturing_client(raw)
            signals = extract_web_map_signals(
                "x", [{"title": "x", "model_summary": "y", "url": "u"}],
                client, min_confidence=0.7,
            )
            assert signals["receiving_systems"][0]["country"] == (
                "European Union"
            ), f"variant {variant!r} did not canonicalize"

    def test_extract_signals_flow_with_supranational_target(self):
        """Bug B fix: Brazil → European Union matter flow survives
        normalization with target_supranational_members populated."""
        import json

        raw = json.dumps({
            "focal_country": "Brazil",
            "receiving_systems": [],
            "spillover_systems": [],
            "flows": [
                {
                    "category": "matter",
                    "source_country": "Brazil",
                    "target_country": "European Union",
                    "kind": "direct",
                    "confidence": 0.96,
                    "evidence": ["W1"],
                    "description": "soy exports",
                },
            ],
            "evidence_cards": [],
            "suggested_followup_queries": [],
        })
        client = self._make_capturing_client(raw)
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            client, min_confidence=0.7,
        )
        flows = signals["flows"]
        assert len(flows) == 1
        flow = flows[0]
        assert flow["source_country"] == "BRA"
        assert flow["target_country"] == "European Union"
        assert "Brazil" in flow["direction"]
        assert "European Union" in flow["direction"]
        members = flow.get("target_supranational_members")
        assert isinstance(members, list) and len(members) == 27

    def test_extract_signals_flow_with_supranational_source(self):
        """Symmetric: European Union → Brazil capital flow survives
        normalization with source_supranational_members populated."""
        import json

        raw = json.dumps({
            "focal_country": "Brazil",
            "receiving_systems": [],
            "spillover_systems": [],
            "flows": [
                {
                    "category": "capital",
                    "source_country": "European Union",
                    "target_country": "Brazil",
                    "kind": "direct",
                    "confidence": 0.85,
                    "evidence": ["W1"],
                    "description": "EU payments",
                },
            ],
            "evidence_cards": [],
            "suggested_followup_queries": [],
        })
        client = self._make_capturing_client(raw)
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            client, min_confidence=0.7,
        )
        flows = signals["flows"]
        assert len(flows) == 1
        flow = flows[0]
        assert flow["source_country"] == "European Union"
        assert flow["target_country"] == "BRA"
        members = flow.get("source_supranational_members")
        assert isinstance(members, list) and len(members) == 27

    def test_extract_signals_still_drops_unknown_country_name(self):
        """Regression guard: random unresolvable names like 'Atlantis'
        still drop.  The supranational fallback must NOT widen the
        acceptance criteria for genuinely unknown names."""
        import json

        raw = json.dumps({
            "focal_country": "Brazil",
            "receiving_systems": [
                {
                    "country": "Atlantis",
                    "kind": "direct",
                    "confidence": 0.99,
                    "evidence": ["W1"],
                    "reason": "test",
                },
            ],
            "spillover_systems": [],
            "flows": [],
            "evidence_cards": [],
            "suggested_followup_queries": [],
        })
        client = self._make_capturing_client(raw)
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            client, min_confidence=0.7,
        )
        assert signals["receiving_systems"] == []

    # ------------------------------------------------------------------
    # PR #28: Stage-1 Anthropic strict-output dispatch.  When the
    # llm_client is an AnthropicAdapter, extract_web_map_signals
    # passes a ``submit_web_map_signals`` tool + ``tool_choice``
    # forcing instead of the OpenAI ``response_format``.  Claude's
    # structured signals land in a tool_use block on the response,
    # not in the text content -- the extractor reads them from
    # ``response.tool_uses`` first and falls back to
    # ``_extract_json_object`` only when no tool_use is present.
    # ------------------------------------------------------------------

    def test_extract_signals_dispatches_anthropic_to_submit_tool(self):
        """When the LLM client is an AnthropicAdapter, the chat call
        must pass ``tools=[submit_web_map_signals_tool]`` and
        ``tool_choice={'type':'tool','name':'submit_web_map_signals'}``
        -- the Anthropic analogue of OpenAI's response_format."""
        from metacouplingllm.llm.client import AnthropicAdapter, LLMResponse

        captured_kwargs: dict[str, object] = {}

        class _ToolUseBlock:
            type = "tool_use"
            id = "tu_1"
            name = "submit_web_map_signals"
            input = {
                "focal_country": "BRA",
                "receiving_systems": [],
                "spillover_systems": [],
                "flows": [],
                "evidence_cards": [],
                "suggested_followup_queries": [],
            }

        class _FakeUsage:
            input_tokens = 5
            output_tokens = 3

        class _FakeResponse:
            content = [_ToolUseBlock()]
            usage = _FakeUsage()

        class _FakeMessages:
            @staticmethod
            def create(**kwargs):
                captured_kwargs.update(kwargs)
                return _FakeResponse()

        class _FakeAnthropic:
            messages = _FakeMessages()

        adapter = AnthropicAdapter(
            _FakeAnthropic(), model="claude-sonnet-4-6",
        )
        extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        # Tools list must include exactly one submit_web_map_signals tool.
        tools = captured_kwargs["tools"]
        assert len(tools) == 1
        submit_tool = tools[0]
        assert submit_tool["name"] == "submit_web_map_signals"
        assert submit_tool["strict"] is True
        # tool_choice forces Claude to call the submit tool.
        assert captured_kwargs["tool_choice"] == {
            "type": "tool",
            "name": "submit_web_map_signals",
        }

    def test_extract_signals_parses_anthropic_tool_use_response(self):
        """When AnthropicAdapter returns a tool_use block with the
        signals dict as ``input``, the extractor reads that path
        directly (no JSON-text reparse)."""
        from metacouplingllm.llm.client import AnthropicAdapter

        class _ToolUseBlock:
            type = "tool_use"
            id = "tu_1"
            name = "submit_web_map_signals"
            input = {
                "focal_country": "Brazil",
                "receiving_systems": [
                    {
                        "country": "China",
                        "kind": "direct",
                        "confidence": 0.96,
                        "evidence": ["W1"],
                        "reason": "Brazil soy export destination",
                    },
                ],
                "spillover_systems": [],
                "flows": [],
                "evidence_cards": [],
                "suggested_followup_queries": [],
            }

        class _FakeUsage:
            input_tokens = 10
            output_tokens = 8

        class _FakeResponse:
            content = [_ToolUseBlock()]
            usage = _FakeUsage()

        class _FakeMessages:
            @staticmethod
            def create(**kwargs):
                return _FakeResponse()

        class _FakeAnthropic:
            messages = _FakeMessages()

        adapter = AnthropicAdapter(
            _FakeAnthropic(), model="claude-sonnet-4-6",
        )
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        # The tool_use path returned structured signals end-to-end.
        assert signals is not None
        assert signals["focal_country"] == "BRA"
        assert len(signals["receiving_systems"]) == 1
        assert signals["receiving_systems"][0]["country"] == "CHN"

    def test_extract_signals_anthropic_falls_back_to_text_when_no_tool_use(
        self,
    ):
        """When Claude responds without a submit_web_map_signals
        tool_use, extract_web_map_signals falls back to
        ``_extract_json_object(response.content)`` -- graceful
        degradation when Claude ignores the tool_choice instruction."""
        from metacouplingllm.llm.client import AnthropicAdapter

        class _TextBlock:
            type = "text"

            def __init__(self, text):
                self.text = text

        class _FakeUsage:
            input_tokens = 5
            output_tokens = 3

        class _FakeResponse:
            # Text content only -- no tool_use block.  The text
            # happens to be valid JSON, which the fallback path
            # extracts.
            content = [_TextBlock(
                '{"focal_country":"Brazil",'
                '"receiving_systems":[],'
                '"spillover_systems":[],'
                '"flows":[],'
                '"evidence_cards":[],'
                '"suggested_followup_queries":[]}'
            )]
            usage = _FakeUsage()

        class _FakeMessages:
            @staticmethod
            def create(**kwargs):
                return _FakeResponse()

        class _FakeAnthropic:
            messages = _FakeMessages()

        adapter = AnthropicAdapter(
            _FakeAnthropic(), model="claude-sonnet-4-6",
        )
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        # Fallback path still recovers the JSON from text content.
        assert signals is not None
        assert signals["focal_country"] == "BRA"

    # ------------------------------------------------------------------
    # PR #30: Stage-1 Gemini / Grok strict-output dispatch.  When the
    # llm_client is a GeminiAdapter or GrokAdapter,
    # extract_web_map_signals must pass the right strict-output
    # kwargs (Gemini: response_schema + response_mime_type ;
    # Grok: response_format=json_schema strict) instead of leaving
    # the model to emit JSON in free text.  Response parsing reuses
    # the existing _extract_json_object path because both providers
    # return the structured JSON as text in response.content.
    # ------------------------------------------------------------------

    def test_extract_signals_dispatches_gemini_to_response_schema(self):
        """When the LLM client is a GeminiAdapter, the chat call must
        pass response_schema=_WEB_MAP_SIGNALS_SCHEMA and
        response_mime_type='application/json' into Gemini's config
        dict.  Verifies the new PR #30 dispatch branch routes
        correctly via isinstance check."""
        from types import SimpleNamespace
        from metacouplingllm.llm.client import GeminiAdapter
        from metacouplingllm.knowledge.websearch import (
            _WEB_MAP_SIGNALS_SCHEMA,
        )

        captured: dict[str, object] = {}

        def _fake_generate(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text=(
                    '{"focal_country":"BRA",'
                    '"receiving_systems":[],'
                    '"spillover_systems":[],'
                    '"flows":[],'
                    '"evidence_cards":[],'
                    '"suggested_followup_queries":[]}'
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10,
                    candidates_token_count=5,
                    total_token_count=15,
                ),
                candidates=[],
            )

        class _FakeGemini:
            models = SimpleNamespace(generate_content=_fake_generate)

        adapter = GeminiAdapter(
            _FakeGemini(), model="gemini-3.1-pro-preview",
        )
        extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        config = captured.get("config", {})
        assert config.get("response_schema") is _WEB_MAP_SIGNALS_SCHEMA
        assert config.get("response_mime_type") == "application/json"

    def test_extract_signals_gemini_recovers_json_from_response_text(self):
        """When Gemini's strict mode returns valid JSON in
        response.text, the existing _extract_json_object path
        recovers it without any Gemini-specific parsing branch."""
        from types import SimpleNamespace
        from metacouplingllm.llm.client import GeminiAdapter

        def _fake_generate(**kwargs):
            return SimpleNamespace(
                text=(
                    '{"focal_country":"Brazil",'
                    '"receiving_systems":[{"country":"China",'
                    '"kind":"direct","confidence":0.95,'
                    '"evidence":["W1"],'
                    '"reason":"primary soy export destination"}],'
                    '"spillover_systems":[],'
                    '"flows":[],'
                    '"evidence_cards":[],'
                    '"suggested_followup_queries":[]}'
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10,
                    candidates_token_count=8,
                    total_token_count=18,
                ),
                candidates=[],
            )

        class _FakeGemini:
            models = SimpleNamespace(generate_content=_fake_generate)

        adapter = GeminiAdapter(
            _FakeGemini(), model="gemini-3.1-pro-preview",
        )
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        assert signals is not None
        assert signals["focal_country"] == "BRA"
        assert len(signals["receiving_systems"]) == 1
        assert signals["receiving_systems"][0]["country"] == "CHN"

    def test_extract_signals_dispatches_grok_to_response_format(self):
        """When the LLM client is a GrokAdapter, the chat call must
        pass response_format={'type':'json_schema',
        'json_schema':{'name':'web_map_signals','strict':True,...}} to
        the xAI chat.completions endpoint.  Verifies the new PR #30
        dispatch branch routes correctly via isinstance check."""
        from metacouplingllm.llm.client import GrokAdapter
        from metacouplingllm.knowledge.websearch import (
            _WEB_MAP_SIGNALS_SCHEMA,
        )

        captured: dict[str, object] = {}

        def _fake_create(**kwargs):
            captured.update(kwargs)

            class _Msg:
                content = (
                    '{"focal_country":"BRA",'
                    '"receiving_systems":[],'
                    '"spillover_systems":[],'
                    '"flows":[],'
                    '"evidence_cards":[],'
                    '"suggested_followup_queries":[]}'
                )

            class _Choice:
                message = _Msg()

            class _Usage:
                prompt_tokens = 5
                completion_tokens = 3
                total_tokens = 8

            class _Resp:
                choices = [_Choice()]
                usage = _Usage()

            return _Resp()

        class _Completions:
            create = staticmethod(_fake_create)

        class _FakeOpenAI:
            chat = type("Chat", (), {"completions": _Completions()})()

        adapter = GrokAdapter(_FakeOpenAI(), model="grok-4.3")
        extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        assert "response_format" in captured
        rf = captured["response_format"]
        assert rf["type"] == "json_schema"
        js = rf["json_schema"]
        assert js["name"] == "web_map_signals"
        assert js["strict"] is True
        assert js["schema"] is _WEB_MAP_SIGNALS_SCHEMA

    def test_extract_signals_grok_recovers_json_from_message_content(self):
        """When Grok's strict mode returns valid JSON in
        choices[0].message.content, the existing _extract_json_object
        path recovers it -- same as the OpenAI path because Grok's
        adapter wraps the OpenAI SDK."""
        from metacouplingllm.llm.client import GrokAdapter

        def _fake_create(**kwargs):
            class _Msg:
                content = (
                    '{"focal_country":"Mexico",'
                    '"receiving_systems":[{"country":"USA",'
                    '"kind":"direct","confidence":0.98,'
                    '"evidence":["W1"],'
                    '"reason":"primary avocado importer"}],'
                    '"spillover_systems":[],'
                    '"flows":[],'
                    '"evidence_cards":[],'
                    '"suggested_followup_queries":[]}'
                )

            class _Choice:
                message = _Msg()

            class _Usage:
                prompt_tokens = 5
                completion_tokens = 3
                total_tokens = 8

            class _Resp:
                choices = [_Choice()]
                usage = _Usage()

            return _Resp()

        class _Completions:
            create = staticmethod(_fake_create)

        class _FakeOpenAI:
            chat = type("Chat", (), {"completions": _Completions()})()

        adapter = GrokAdapter(_FakeOpenAI(), model="grok-4.3")
        signals = extract_web_map_signals(
            "x", [{"title": "x", "model_summary": "y", "url": "u"}],
            adapter, min_confidence=0.7,
        )
        assert signals is not None
        assert signals["focal_country"] == "MEX"
        assert len(signals["receiving_systems"]) == 1
        assert signals["receiving_systems"][0]["country"] == "USA"


# ---------------------------------------------------------------------------
# search_web (live test — only runs if network is available)
# ---------------------------------------------------------------------------

class TestOpenAIWebSearchBackend:
    def test_returns_normalized_results_and_omits_reasoning_when_default(self):
        class MockResponse:
            output_text = (
                '{"results": ['
                '{"title": "Brazil soybean exports", '
                '"url": "https://example.com/brazil", '
                '"model_summary": "Brazil exports soybeans to China."}'
                "]}"
            )

            def model_dump(self):
                return {"output": []}

        class MockResponses:
            def __init__(self):
                self.kwargs = None

            def create(self, **kwargs):
                self.kwargs = kwargs
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.responses = MockResponses()

        client = MockClient()
        backend = OpenAIWebSearchBackend(client=client, model="gpt-5")
        results = backend.search("Brazil soybean exports", max_results=3)

        assert results == [{
            "title": "Brazil soybean exports",
            "url": "https://example.com/brazil",
            "model_summary": "Brazil exports soybeans to China.",
        }]
        assert client.responses.kwargs["model"] == "gpt-5"
        # The tool dict carries all configured fields:
        # - external_web_access (default True)
        # - search_context_size (default "high")
        # - return_token_budget (default "default")
        # - filters.blocked_domains (default list of low-quality
        #   sources: reddit.com, quora.com, pinterest.com)
        tool = client.responses.kwargs["tools"][0]
        assert tool["type"] == "web_search"
        assert tool["external_web_access"] is True
        assert tool["search_context_size"] == "high"
        assert tool["return_token_budget"] == "default"
        assert tool["filters"]["blocked_domains"] == [
            "reddit.com", "quora.com", "pinterest.com",
        ]
        assert "reasoning" not in client.responses.kwargs
        # tool_choice is forced to "required" to ensure the model
        # actually invokes web_search rather than answering from
        # training data.
        assert client.responses.kwargs["tool_choice"] == "required"
        # Defensive max_output_tokens ceiling.  PR #24 bumped the
        # dataclass default from 8000 to 12000 (and made it a
        # *floor* with per-call scaling = max_results * 1000) so
        # that 25+ result calls don't silently truncate.  With
        # max_results=3, the formula yields max(12000, 3000) =
        # 12000.
        assert client.responses.kwargs["max_output_tokens"] == 12000

    def test_falls_back_to_sources_when_json_missing(self):
        class MockResponse:
            output_text = "not json"

            def model_dump(self):
                return {
                    "output": [
                        {
                            "type": "web_search_call",
                            "action": {
                                "sources": [
                                    {
                                        "title": "Namibia fisheries report",
                                        "url": "https://example.com/namibia",
                                        "model_summary": "Grounded source snippet.",
                                    }
                                ]
                            },
                        }
                    ]
                }

        class MockResponses:
            def create(self, **kwargs):
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.responses = MockResponses()

        backend = OpenAIWebSearchBackend(client=MockClient(), model="gpt-5")
        results = backend.search("Namibia fisheries sustainability", max_results=2)

        assert results == [{
            "title": "Namibia fisheries report",
            "url": "https://example.com/namibia",
            "model_summary": "Grounded source snippet.",
        }]

    # ------------------------------------------------------------------
    # Token budget scaling + silent-fallback warnings (PR #24).  The
    # default ``max_output_tokens=12000`` is sufficient for 10-12
    # results at 200-400 word summaries each; above that, the formula
    # ``max(self.max_output_tokens, max_results * 1000)`` scales the
    # ceiling so the model can emit all requested results without
    # JSON truncation.  Truncation previously caused
    # ``_extract_json_object`` to fail, ``parsed_results`` to fall
    # back to URL-only source citations with empty model_summaries,
    # and downstream Stage-1 to honestly emit zero receivers.
    # ------------------------------------------------------------------

    def test_search_scales_output_tokens_with_max_results(self):
        """max_results=25 produces max_output_tokens >= 25000."""

        class MockResponse:
            output_text = '{"results": []}'

            def model_dump(self):
                return {"output": []}

        class MockResponses:
            def __init__(self):
                self.kwargs = None

            def create(self, **kwargs):
                self.kwargs = kwargs
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.responses = MockResponses()

        client = MockClient()
        backend = OpenAIWebSearchBackend(client=client, model="gpt-5")
        backend.search("x", max_results=25)
        assert client.responses.kwargs["max_output_tokens"] >= 25000

    def test_search_keeps_default_tokens_floor_when_max_results_small(self):
        """max_results=10 keeps max_output_tokens at the dataclass
        floor of 12000 (since 10 * 1000 = 10000 < 12000)."""

        class MockResponse:
            output_text = '{"results": []}'

            def model_dump(self):
                return {"output": []}

        class MockResponses:
            def __init__(self):
                self.kwargs = None

            def create(self, **kwargs):
                self.kwargs = kwargs
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.responses = MockResponses()

        client = MockClient()
        backend = OpenAIWebSearchBackend(client=client, model="gpt-5")
        backend.search("x", max_results=10)
        assert client.responses.kwargs["max_output_tokens"] == 12000

    def test_search_warns_on_total_fallback(self, capsys):
        """When parsed JSON is empty but source URLs exist, emit a
        warning so the silent fallback doesn't go unnoticed."""

        class MockResponse:
            # Empty JSON → _extract_json_object returns {} →
            # parsed_results = [] but source_results may populate
            # from response.model_dump's output sources.
            output_text = ""

            def model_dump(self):
                # Mimic OpenAI's response shape with a source URL.
                return {
                    "output": [
                        {
                            "type": "web_search_call",
                            "action": {
                                "sources": [
                                    {"url": "https://example.com/a"},
                                ],
                            },
                        },
                    ],
                }

        class MockResponses:
            def create(self, **kwargs):
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.responses = MockResponses()

        client = MockClient()
        backend = OpenAIWebSearchBackend(client=client, model="gpt-5")
        backend.search("x", max_results=10)
        captured = capsys.readouterr()
        assert "Warning" in captured.out
        assert "parsed 0/10" in captured.out


def _sdk_transport():
    """The HTTP library the installed anthropic SDK streams over:
    httpx2 for anthropic 2.x, httpx before."""
    for name in ("httpx2", "httpx"):
        try:
            return __import__(name)
        except ImportError:
            continue
    pytest.skip("neither httpx2 nor httpx is installed")


class TestAnthropicWebSearchBackend:
    def test_extracts_results_from_citations_primary_path(self):
        """Happy path: citations on text blocks give url + title + cited_text."""

        class MockResponse:
            def model_dump(self):
                return {
                    "content": [
                        {"type": "text", "text": "I'll search for this."},
                        {
                            "type": "server_tool_use",
                            "id": "srvtoolu_1",
                            "name": "web_search",
                            "input": {"query": "Brazil soybean exports"},
                        },
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srvtoolu_1",
                            "content": [
                                {
                                    "type": "web_search_result",
                                    "url": "https://example.com/brazil",
                                    "title": "Brazil soybean exports",
                                    "encrypted_content": "opaque",
                                    "page_age": "April 12, 2026",
                                }
                            ],
                        },
                        {
                            "type": "text",
                            "text": "Brazil remains the top soybean exporter.",
                            "citations": [
                                {
                                    "type": "web_search_result_location",
                                    "url": "https://example.com/brazil",
                                    "title": "Brazil soybean exports",
                                    "encrypted_index": "idx",
                                    "cited_text": "Brazil exported 100M tons of soybeans in 2025.",
                                }
                            ],
                        },
                    ]
                }

        class MockMessages:
            def __init__(self):
                self.kwargs = None

            def create(self, **kwargs):
                self.kwargs = kwargs
                return MockResponse()

            def stream(self, **kwargs):
                self.kwargs = kwargs
                outer = self

                class _CM:
                    def __enter__(self_inner):
                        return self_inner

                    def __exit__(self_inner, *args):
                        return False

                    def get_final_message(self_inner):
                        return MockResponse()

                return _CM()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        client = MockClient()
        backend = AnthropicWebSearchBackend(
            client=client, model="claude-opus-4-7", max_uses=3,
        )
        results = backend.search("Brazil soybean exports", max_results=3)

        assert results == [{
            "title": "Brazil soybean exports",
            "url": "https://example.com/brazil",
            "model_summary": "Brazil exported 100M tons of soybeans in 2025.",
        }]
        # Verify the tool was configured correctly.  PR #28 final
        # design: default to BASIC web_search_20250305 (no dynamic
        # filtering) even on Opus 4.7, because the dynamic-filtering
        # tool caused Claude to bypass submit_results in the live
        # avocado trace.  The tools list now has 2 entries
        # (web_search + submit_results) -- code_execution is only
        # added when the caller explicitly opts in via
        # tool_version="web_search_20260209".
        assert client.messages.kwargs["model"] == "claude-opus-4-7"
        tools = client.messages.kwargs["tools"]
        web_search_tool = next(
            (t for t in tools if t.get("name") == "web_search"), None,
        )
        assert web_search_tool == {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 3,
            "blocked_domains": ["reddit.com", "quora.com", "pinterest.com"],
        }

    def test_falls_back_to_tool_result_when_no_citations(self):
        """Fallback: no citations → walk web_search_tool_result blocks."""

        class MockResponse:
            def model_dump(self):
                return {
                    "content": [
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srvtoolu_1",
                            "content": [
                                {
                                    "type": "web_search_result",
                                    "url": "https://example.com/report",
                                    "title": "Fisheries Report",
                                    "encrypted_content": "opaque",
                                    "page_age": "March 1, 2026",
                                },
                                {
                                    "type": "web_search_result",
                                    "url": "https://example.com/analysis",
                                    "title": "Deep Analysis",
                                    "encrypted_content": "opaque",
                                    "page_age": "March 8, 2026",
                                },
                            ],
                        },
                        {"type": "text", "text": "No citations here."},
                    ]
                }

        class MockMessages:
            def create(self, **kwargs):
                return MockResponse()

            def stream(self, **kwargs):
                class _CM:
                    def __enter__(self_inner):
                        return self_inner

                    def __exit__(self_inner, *args):
                        return False

                    def get_final_message(self_inner):
                        return MockResponse()

                return _CM()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(client=MockClient())
        results = backend.search("fisheries report", max_results=2)

        assert results == [
            {
                "title": "Fisheries Report",
                "url": "https://example.com/report",
                "model_summary": "(page age: March 1, 2026)",
            },
            {
                "title": "Deep Analysis",
                "url": "https://example.com/analysis",
                "model_summary": "(page age: March 8, 2026)",
            },
        ]

    def test_dedupes_repeated_url_across_citations(self):
        """Same URL cited twice → only the first citation's snippet is kept."""

        class MockResponse:
            def model_dump(self):
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": "Fact one.",
                            "citations": [
                                {
                                    "type": "web_search_result_location",
                                    "url": "https://example.com/a",
                                    "title": "A",
                                    "cited_text": "First passage.",
                                }
                            ],
                        },
                        {
                            "type": "text",
                            "text": "Fact two.",
                            "citations": [
                                {
                                    "type": "web_search_result_location",
                                    "url": "https://example.com/a",
                                    "title": "A",
                                    "cited_text": "Second passage — should be discarded.",
                                },
                                {
                                    "type": "web_search_result_location",
                                    "url": "https://example.com/b",
                                    "title": "B",
                                    "cited_text": "Unique snippet.",
                                },
                            ],
                        },
                    ]
                }

        class MockMessages:
            def create(self, **kwargs):
                return MockResponse()

            def stream(self, **kwargs):
                class _CM:
                    def __enter__(self_inner):
                        return self_inner

                    def __exit__(self_inner, *args):
                        return False

                    def get_final_message(self_inner):
                        return MockResponse()

                return _CM()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(client=MockClient())
        results = backend.search("test", max_results=5)

        assert results == [
            {"title": "A", "url": "https://example.com/a", "model_summary": "First passage."},
            {"title": "B", "url": "https://example.com/b", "model_summary": "Unique snippet."},
        ]

    def test_respects_max_results_from_citations(self):
        """max_results caps the return even if more citations exist."""

        class MockResponse:
            def model_dump(self):
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": "Many facts.",
                            "citations": [
                                {
                                    "type": "web_search_result_location",
                                    "url": f"https://example.com/{i}",
                                    "title": f"Source {i}",
                                    "cited_text": f"Snippet {i}.",
                                }
                                for i in range(10)
                            ],
                        }
                    ]
                }

        class MockMessages:
            def create(self, **kwargs):
                return MockResponse()

            def stream(self, **kwargs):
                class _CM:
                    def __enter__(self_inner):
                        return self_inner

                    def __exit__(self_inner, *args):
                        return False

                    def get_final_message(self_inner):
                        return MockResponse()

                return _CM()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(client=MockClient())
        results = backend.search("many results", max_results=3)

        assert len(results) == 3
        assert [r["url"] for r in results] == [
            "https://example.com/0",
            "https://example.com/1",
            "https://example.com/2",
        ]

    def test_returns_empty_for_empty_query(self):
        class MockClient:
            pass

        backend = AnthropicWebSearchBackend(client=MockClient())
        assert backend.search("", max_results=5) == []
        assert backend.search("   ", max_results=5) == []

    def test_passes_optional_tool_params_when_configured(self):
        """allowed_domains, blocked_domains, user_location flow through."""

        captured: dict[str, object] = {}

        class MockResponse:
            def model_dump(self):
                return {"content": []}

        class MockMessages:
            def create(self, **kwargs):
                captured.update(kwargs)
                return MockResponse()

            def stream(self, **kwargs):
                captured.update(kwargs)

                class _CM:
                    def __enter__(self_inner):
                        return self_inner

                    def __exit__(self_inner, *args):
                        return False

                    def get_final_message(self_inner):
                        return MockResponse()

                return _CM()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(
            client=MockClient(),
            allowed_domains=["example.com"],
            blocked_domains=["spam.com"],
            user_location={"type": "approximate", "country": "US"},
            tool_version="web_search_20250305",
        )
        backend.search("anything", max_results=1)

        tool = captured["tools"][0]
        assert tool["type"] == "web_search_20250305"
        assert tool["allowed_domains"] == ["example.com"]
        assert tool["blocked_domains"] == ["spam.com"]
        assert tool["user_location"] == {"type": "approximate", "country": "US"}

    # ------------------------------------------------------------------
    # PR #28: parity with OpenAIWebSearchBackend (PRs #17/#18/#21/#24).
    # ------------------------------------------------------------------

    def _capturing_client_with_response(self, response_content: list):
        """Helper: build a mock Anthropic client that captures kwargs
        AND returns a configurable response.  Used by the PR #28 tests
        that need to assert on both request shape and response handling.

        PR #28: now exposes BOTH ``messages.create`` and
        ``messages.stream`` because ``AnthropicWebSearchBackend.search()``
        switches to streaming when ``max_tokens > 16384`` (mirrors
        ``AnthropicAdapter._STREAMING_MAX_TOKENS_THRESHOLD``).  Both
        paths route to the same captured kwargs dict so existing
        tests can keep asserting on ``captured["tools"]`` etc.
        regardless of which path was taken.
        """
        captured: dict[str, object] = {}

        class MockResponse:
            def model_dump(self):
                return {"content": response_content}

        class MockStreamCM:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                captured.update(self.kwargs)
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return MockResponse()

        class MockMessages:
            def create(self, **kwargs):
                captured.update(kwargs)
                return MockResponse()

            def stream(self, **kwargs):
                return MockStreamCM(kwargs)

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        return MockClient(), captured

    def test_default_model_is_sonnet_4_6(self):
        """PR #28: default model bumped from claude-opus-4-7 to
        claude-sonnet-4-6 for cost (Sonnet still gets dynamic
        filtering via web_search_20260209)."""
        backend = AnthropicWebSearchBackend(client=None)
        assert backend.model == "claude-sonnet-4-6"

    def test_default_blocked_domains_contains_low_quality_sites(self):
        """PR #28: default blocklist mirrors OpenAIWebSearchBackend
        (PR #18) -- reddit, quora, pinterest blocked by default."""
        backend = AnthropicWebSearchBackend(client=None)
        assert backend.blocked_domains is not None
        assert "reddit.com" in backend.blocked_domains
        assert "quora.com" in backend.blocked_domains
        assert "pinterest.com" in backend.blocked_domains

    def test_search_prompt_contains_source_selection_rules(self):
        """PR #28: rich prompt mirroring OpenAI PR #18 -- prefers
        peer-reviewed / government / international organizations."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query")
        prompt = captured["messages"][0]["content"]
        assert "web research collector" in prompt
        assert "peer-reviewed" in prompt
        assert "government" in prompt
        assert "international organizations" in prompt
        assert "Reddit" in prompt or "reddit" in prompt
        assert "Quora" in prompt or "quora" in prompt

    def test_search_prompt_contains_grounding_rules(self):
        """PR #28: grounding rules forbid invented URLs / titles /
        dates / findings (mirrors OpenAI PR #18)."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query")
        prompt = captured["messages"][0]["content"]
        assert "Do not invent" in prompt
        assert "Grounding rules" in prompt

    def test_search_prompt_requests_200_400_word_summaries(self):
        """PR #28: each model_summary should be 200-400 words
        (Anthropic has no native per-result word-count parameter,
        so the prompt is the only lever)."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query")
        prompt = captured["messages"][0]["content"]
        assert "200-400 words" in prompt or "200-400" in prompt

    def test_search_includes_submit_results_tool(self):
        """PR #28: submit_results user-defined tool with strict=True
        is included in the tools list so Claude can return
        structured JSON via tool_use rather than free-form text."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query")
        tools = captured["tools"]
        submit_tool = next(
            (t for t in tools if t.get("name") == "submit_results"), None,
        )
        assert submit_tool is not None
        assert submit_tool.get("strict") is True
        # Schema must have results -> array of {title, url, model_summary}
        input_schema = submit_tool["input_schema"]
        results_prop = input_schema["properties"]["results"]
        assert results_prop["type"] == "array"
        item_required = set(results_prop["items"]["required"])
        assert item_required == {"title", "url", "model_summary"}

    def test_search_forces_first_turn_with_tool_choice_dynamic_filtering(self):
        """When the caller explicitly opts in to dynamic-filtering
        web_search_20260209, tool_choice must force the
        ``code_execution`` tool -- NOT ``web_search`` directly.
        Anthropic's API rejects tool_choice={'name':'web_search'}
        when web_search_20260209 is paired with code_execution
        because the web_search tool is only callable from inside
        code_execution in that mode (surfaced as 400 "tool_choice
        .name 'web_search' cannot be used because this tool only
        allows calls from ['code_execution_20260120']" during the
        live trace)."""
        client, captured = self._capturing_client_with_response([])
        # Explicit opt-in to dynamic filtering -- the default would
        # otherwise pick basic web_search_20250305.
        backend = AnthropicWebSearchBackend(
            client=client, tool_version="web_search_20260209",
        )
        backend.search("test query")
        assert captured["tool_choice"] == {
            "type": "tool",
            "name": "code_execution",
        }

    def test_search_forces_first_turn_with_tool_choice_basic_search(self):
        """When the older web_search_20250305 (no dynamic filtering)
        is selected, tool_choice forces the web_search tool
        directly -- the basic version doesn't go through
        code_execution."""
        client, captured = self._capturing_client_with_response([])
        # Sonnet 4.5 -> web_search_20250305 -> direct web_search.
        backend = AnthropicWebSearchBackend(
            client=client, model="claude-sonnet-4-5",
        )
        backend.search("test query")
        assert captured["tool_choice"] == {
            "type": "tool",
            "name": "web_search",
        }

    def test_search_scales_max_tokens_with_max_results(self):
        """PR #28: max_tokens scales as max(self.max_tokens,
        max_results * 1000) per call -- same formula as OpenAI
        PR #24.  max_results=25 -> max_tokens >= 25000."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query", max_results=25)
        assert captured["max_tokens"] >= 25000

    def test_search_keeps_default_max_tokens_floor_for_small_max_results(self):
        """Regression guard: max_results=5 -> max_tokens stays at the
        dataclass floor of 12000 (5 * 1000 = 5000 < 12000)."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(client=client)
        backend.search("test query", max_results=5)
        assert captured["max_tokens"] == 12000

    def test_search_includes_code_execution_when_dynamic_tool_explicit(self):
        """PR #28: when the caller explicitly opts in to
        web_search_20260209 (dynamic filtering), the code_execution
        tool MUST also be in the tools list per Anthropic's docs.
        Note: the default path now uses BASIC web_search_20250305
        (see PR #28 design notes), so dynamic filtering is only
        engaged when the user explicitly passes
        tool_version='web_search_20260209'."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(
            client=client,
            model="claude-sonnet-4-6",
            tool_version="web_search_20260209",
        )
        backend.search("test query")
        tools = captured["tools"]
        code_exec = next(
            (t for t in tools if t.get("name") == "code_execution"), None,
        )
        assert code_exec is not None
        assert code_exec["type"].startswith("code_execution_")

    def test_search_default_uses_basic_web_search_no_code_execution(self):
        """PR #28 final design: even on Sonnet 4.6 (which CAN use
        web_search_20260209), the default search() call uses BASIC
        web_search_20250305 and skips code_execution.  Avoids the
        Claude-bypasses-submit_results failure mode observed in the
        live avocado-25 trace."""
        client, captured = self._capturing_client_with_response([])
        backend = AnthropicWebSearchBackend(
            client=client, model="claude-sonnet-4-6",
        )
        backend.search("test query")
        tools = captured["tools"]
        web_search_tool = next(
            (t for t in tools if t.get("name") == "web_search"), None,
        )
        assert web_search_tool["type"] == "web_search_20250305"
        # No code_execution in default path.
        names = {t.get("name") for t in tools}
        assert "code_execution" not in names

    def test_search_omits_code_execution_when_basic_tool_selected(self):
        """Regression guard: when web_search_20250305 (basic, no
        dynamic filtering) is selected, the code_execution tool
        is NOT added -- only needed for the dynamic-filtering
        version."""
        client, captured = self._capturing_client_with_response([])
        # Sonnet 4.5 -> web_search_20250305 -> no code_execution.
        backend = AnthropicWebSearchBackend(
            client=client, model="claude-sonnet-4-5",
        )
        backend.search("test query")
        tools = captured["tools"]
        names = {t.get("name") for t in tools}
        assert "code_execution" not in names

    def test_search_uses_submit_results_when_claude_calls_it(self):
        """PR #28: when Claude calls submit_results with structured
        data, the backend returns those results directly (strict
        JSON path) and DOES NOT fall back to the citation parser."""
        response_content = [
            {
                "type": "tool_use",
                "id": "tu_1",
                "name": "submit_results",
                "input": {
                    "results": [
                        {
                            "title": "Brazil soybean exports",
                            "url": "https://example.com/brazil",
                            "model_summary": (
                                "Brazil exported 100M tons of "
                                "soybeans in 2025."
                            ),
                        },
                    ],
                },
            },
        ]
        client, _ = self._capturing_client_with_response(response_content)
        backend = AnthropicWebSearchBackend(client=client)
        results = backend.search("test query", max_results=5)
        assert results == [{
            "title": "Brazil soybean exports",
            "url": "https://example.com/brazil",
            "model_summary": "Brazil exported 100M tons of soybeans in 2025.",
        }]

    def test_search_always_uses_streaming(self):
        """PR #28: web search ALWAYS streams regardless of
        max_results.  Wall-clock of server-side web_search +
        code_execution sub-calls is unpredictable and can exceed
        10 minutes even with small max_tokens, in which case the
        non-streaming SDK would hang or error mid-call.  Streaming
        is the same price and ``stream(...).get_final_message()``
        returns the same Message shape as ``create()``."""
        captured: dict[str, object] = {}
        stream_used = {"value": False}
        create_used = {"value": False}

        class MockResponse:
            def model_dump(self):
                return {"content": []}

        class MockStreamCM:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                stream_used["value"] = True
                captured.update(self.kwargs)
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return MockResponse()

        class MockMessages:
            @staticmethod
            def create(**kwargs):
                create_used["value"] = True
                captured.update(kwargs)
                return MockResponse()

            @staticmethod
            def stream(**kwargs):
                return MockStreamCM(kwargs)

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        # Large max_results (25) -- streaming path.
        backend = AnthropicWebSearchBackend(client=MockClient())
        backend.search("test", max_results=25)
        assert stream_used["value"] is True
        assert create_used["value"] is False
        assert captured["max_tokens"] >= 25000

        # Also test small max_results (5) -- still streaming.
        captured.clear()
        stream_used["value"] = False
        backend.search("test small", max_results=5)
        assert stream_used["value"] is True
        assert create_used["value"] is False

    def test_search_retries_on_transient_streaming_failure(self, capsys):
        """PR #28: streaming connection failures get up to 2 retries
        before propagating.  Anthropic's SDK doesn't auto-retry
        streaming requests, so a single network blip or server-side
        timeout would otherwise kill the call -- which is exactly
        what the live avocado-25 trace hit with 'peer closed
        connection without sending complete message body'.  The
        5-probe diagnostic confirmed the same config is otherwise
        structurally fine; retrying handles the transient noise."""
        transport = _sdk_transport()

        attempts = {"count": 0}

        class MockResponse:
            def model_dump(self):
                return {"content": []}

        class MockStreamCM:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                attempts["count"] += 1
                # Fail the first two attempts, succeed on the third.
                if attempts["count"] < 3:
                    raise transport.RemoteProtocolError(
                        "peer closed connection without sending "
                        "complete message body"
                    )
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return MockResponse()

        class MockMessages:
            def stream(self, **kwargs):
                return MockStreamCM(kwargs)

            def create(self, **kwargs):
                # Unused -- search() always streams now.
                return MockResponse()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(client=MockClient())
        # Patch time.sleep to keep the test fast.
        import time
        original_sleep = time.sleep
        time.sleep = lambda _: None
        try:
            backend.search("test query", max_results=5)
        finally:
            time.sleep = original_sleep

        # Three attempts total (initial + 2 retries) -- last succeeded.
        assert attempts["count"] == 3
        # Each retry prints a warning.
        out = capsys.readouterr().out
        assert "streaming connection failed" in out
        assert "RemoteProtocolError" in out

    def test_search_raises_after_all_retries_exhausted(self):
        """When all 3 attempts fail with transient errors, the
        exception propagates so the upstream MetacouplingAssistant
        can fall back to DuckDuckGo (existing behaviour)."""
        transport = _sdk_transport()

        class MockStreamCM:
            def __init__(self, kwargs):
                pass

            def __enter__(self):
                raise transport.RemoteProtocolError("persistent failure")

            def __exit__(self, *args):
                return False

        class MockMessages:
            def stream(self, **kwargs):
                return MockStreamCM(kwargs)

            def create(self, **kwargs):
                class _R:
                    def model_dump(self):
                        return {"content": []}
                return _R()

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        backend = AnthropicWebSearchBackend(client=MockClient())
        # Patch time.sleep for speed.
        import time
        original_sleep = time.sleep
        time.sleep = lambda _: None
        try:
            with pytest.raises(transport.RemoteProtocolError):
                backend.search("test query", max_results=5)
        finally:
            time.sleep = original_sleep

    def test_search_retries_when_only_httpx2_is_installed(self, monkeypatch):
        """anthropic 2.x streams over httpx2 and does not install httpx,
        so the transient errors must not depend on importing httpx: a
        dropped stream is retried with httpx unavailable."""
        httpx2 = pytest.importorskip("httpx2")
        monkeypatch.setitem(sys.modules, "httpx", None)  # import httpx fails
        attempts = {"count": 0}

        class MockResponse:
            def model_dump(self):
                return {"content": []}

        class MockStreamCM:
            def __enter__(self):
                attempts["count"] += 1
                if attempts["count"] < 2:
                    raise httpx2.RemoteProtocolError("peer closed connection")
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return MockResponse()

        class MockClient:
            class messages:  # noqa: N801 - mimics client.messages
                @staticmethod
                def stream(**kwargs):
                    return MockStreamCM()

        monkeypatch.setattr("time.sleep", lambda _: None)
        AnthropicWebSearchBackend(client=MockClient()).search("q", max_results=5)
        assert attempts["count"] == 2

    def test_search_warns_when_submit_results_not_called(self, capsys):
        """PR #28: silent-fallback warning when Claude responds but
        doesn't call submit_results.  Catches the 'Claude obeyed
        the search but ignored the structured-output instruction'
        failure mode (mirror of OpenAI PR #24's silent-fallback
        warning)."""
        response_content = [
            # No submit_results tool_use; just a text block with
            # a citation so the fallback parser returns something.
            {
                "type": "text",
                "text": "Brazil exports a lot of soybeans.",
                "citations": [
                    {
                        "type": "web_search_result_location",
                        "url": "https://example.com/brazil",
                        "title": "Brazil exports",
                        "cited_text": "Brazil exported 100M tons.",
                    },
                ],
            },
        ]
        client, _ = self._capturing_client_with_response(response_content)
        backend = AnthropicWebSearchBackend(client=client)
        results = backend.search("test query", max_results=5)
        # Fallback still recovers a result from citations.
        assert len(results) == 1
        assert results[0]["url"] == "https://example.com/brazil"
        # Warning printed on stdout.
        captured = capsys.readouterr()
        assert "did not call submit_results" in captured.out


class TestAnthropicWebSearchBackendToolVersionAutoSelect:
    """Tests for the model -> tool_version lookup helper.

    PR #28 final design: the BACKEND's default path no longer calls
    this helper -- it defaults to basic ``web_search_20250305``
    unconditionally to avoid the Claude-bypasses-submit_results
    failure mode on dynamic-filtering.  The helper is still tested
    here because callers who explicitly opt in to dynamic filtering
    (``tool_version="web_search_20260209"``) can use it to discover
    which version their model supports.
    """

    @staticmethod
    def _capturing_client():
        captured: dict[str, object] = {}

        class MockResponse:
            def model_dump(self):
                return {"content": []}

        class MockStreamCM:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                captured.update(self.kwargs)
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return MockResponse()

        class MockMessages:
            def create(self, **kwargs):
                captured.update(kwargs)
                return MockResponse()

            def stream(self, **kwargs):
                return MockStreamCM(kwargs)

        class MockClient:
            def __init__(self):
                self.messages = MockMessages()

        return MockClient(), captured

    def test_helper_returns_20260209_for_opus_4_7(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-opus-4-7") == (
            "web_search_20260209"
        )

    def test_helper_returns_20260209_for_opus_4_6(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-opus-4-6") == (
            "web_search_20260209"
        )

    def test_helper_returns_20260209_for_sonnet_4_6(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-sonnet-4-6") == (
            "web_search_20260209"
        )

    def test_helper_returns_20250305_for_older_opus(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-opus-4-5") == (
            "web_search_20250305"
        )

    def test_helper_returns_20250305_for_older_sonnet(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-sonnet-4-5") == (
            "web_search_20250305"
        )

    def test_helper_returns_20250305_for_haiku(self):
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version("claude-haiku-4-5") == (
            "web_search_20250305"
        )

    def test_helper_unknown_model_returns_newer_version(self):
        """Forward-compat: unknown model IDs get the newer tool version."""
        from metacouplingllm.knowledge.websearch import (
            _infer_web_search_tool_version,
        )
        assert _infer_web_search_tool_version(
            "claude-opus-5-0-hypothetical"
        ) == "web_search_20260209"

    def test_backend_default_path_skips_helper_uses_basic(self):
        """PR #28 final design: even on Sonnet 4.6 (which the helper
        would map to 20260209), the BACKEND default uses basic
        web_search_20250305.  This is the production-path
        invariant -- callers who want dynamic filtering must opt in
        explicitly via tool_version=..."""
        client, captured = self._capturing_client()
        AnthropicWebSearchBackend(
            client=client, model="claude-sonnet-4-6",
        ).search("x")
        assert captured["tools"][0]["type"] == "web_search_20250305"

    def test_explicit_tool_version_overrides_auto(self):
        """Explicit tool_version wins over the model-based lookup."""
        client, captured = self._capturing_client()
        # Newer model, but explicitly request the older tool version.
        AnthropicWebSearchBackend(
            client=client,
            model="claude-opus-4-7",
            tool_version="web_search_20250305",
        ).search("x")
        assert captured["tools"][0]["type"] == "web_search_20250305"


# ---------------------------------------------------------------------------
# PR #29: GeminiWebSearchBackend parity with OpenAI/Anthropic.
# ---------------------------------------------------------------------------

class TestGeminiWebSearchBackend:
    """Tests for the PR #29-refactored GeminiWebSearchBackend.

    Brings Gemini up to OpenAI (PR #18) / Anthropic (PR #28)
    parity: rich prompt, strict structured output via the
    response_schema + google_search combo, blocklist (post-hoc
    client-side), max_tokens scaling, silent-fallback warning,
    Gemini 3.1 Pro as default, thinking_level=high per user
    preference.
    """

    @staticmethod
    def _capturing_client(text_output: str = ""):
        """Build a mock google.genai-shaped client that captures the
        generate_content kwargs and returns a configurable response."""
        captured: dict[str, object] = {}

        class MockResponse:
            text = text_output
            candidates: list = []

        class MockModels:
            @staticmethod
            def generate_content(**kwargs):
                captured.update(kwargs)
                return MockResponse()

        class MockClient:
            models = MockModels()

        return MockClient(), captured

    def test_default_model_is_gemini_3_1_pro_preview(self):
        """PR #29: default bumped from gemini-2.5-flash to
        gemini-3.1-pro-preview per user request."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        backend = GeminiWebSearchBackend(client=None)
        assert backend.model == "gemini-3.1-pro-preview"

    def test_default_blocked_domains_contains_low_quality_sites(self):
        """PR #29: default blocklist mirrors OpenAI/Anthropic."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        backend = GeminiWebSearchBackend(client=None)
        assert backend.blocked_domains is not None
        assert "reddit.com" in backend.blocked_domains
        assert "quora.com" in backend.blocked_domains
        assert "pinterest.com" in backend.blocked_domains

    def test_default_thinking_level_is_high(self):
        """PR #29: thinking_level defaults to 'high' per user
        memory preference ('cost is not a constraint, optimize
        for quality')."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        backend = GeminiWebSearchBackend(client=None)
        assert backend.thinking_level == "high"

    def test_search_prompt_contains_source_selection_rules(self):
        """PR #29: rich prompt mirroring OpenAI PR #18 -- prefers
        peer-reviewed / government / international organizations."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        prompt = captured["contents"]
        assert "web research collector" in prompt
        assert "peer-reviewed" in prompt
        assert "government" in prompt
        assert "international organizations" in prompt
        assert "Reddit" in prompt or "reddit" in prompt
        assert "Quora" in prompt or "quora" in prompt

    def test_search_prompt_contains_grounding_rules(self):
        """PR #29: grounding rules forbid invented URLs/titles/dates."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        prompt = captured["contents"]
        assert "Do not invent" in prompt
        assert "Grounding rules" in prompt

    def test_search_prompt_requests_200_400_word_summaries(self):
        """PR #29: each model_summary should be 200-400 words."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        prompt = captured["contents"]
        assert "200-400 words" in prompt or "200-400" in prompt

    def test_search_passes_google_search_tool(self):
        """PR #29: tools list includes google_search."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        config = captured["config"]
        assert config["tools"] == [{"google_search": {}}]

    def test_search_passes_response_schema(self):
        """PR #29: response_mime_type + response_schema combined with
        google_search tool (Gemini 3.x supports this combo natively)."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
            _OPENAI_WEB_SEARCH_RESULTS_SCHEMA,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        config = captured["config"]
        assert config["response_mime_type"] == "application/json"
        # Same schema shape as OpenAI/Anthropic so downstream
        # normaliser consumes all three identically.
        assert config["response_schema"] == _OPENAI_WEB_SEARCH_RESULTS_SCHEMA

    def test_search_passes_thinking_config_high_by_default(self):
        """PR #29: thinking_config.thinking_level=high per user pref."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search("test query")
        config = captured["config"]
        assert config["thinking_config"] == {"thinking_level": "high"}

    def test_search_scales_max_tokens_with_max_results(self):
        """PR #29: max_tokens scales to max_results * 1000 (floor
        of 12000), capped at Gemini 3.1 Pro's 64k ceiling."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search(
            "test", max_results=25,
        )
        assert captured["config"]["max_output_tokens"] >= 25000

    def test_search_caps_max_tokens_at_64k(self):
        """Regression guard: even max_results=100 stays under the
        64k Gemini 3.1 Pro output cap."""
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GeminiWebSearchBackend(client=client).search(
            "test", max_results=100,
        )
        assert captured["config"]["max_output_tokens"] == 64000

    def test_search_post_hoc_filters_blocked_domain_urls(self):
        """PR #29: client-side blocklist filter on returned URLs
        (Gemini lacks server-side domain filtering)."""
        import json
        from metacouplingllm.knowledge.websearch import (
            GeminiWebSearchBackend,
        )
        # Mock a structured response with one blocked + one allowed URL.
        text_output = json.dumps({
            "results": [
                {
                    "title": "Reddit thread",
                    "url": "https://reddit.com/r/foo/bar",
                    "model_summary": "should be filtered",
                },
                {
                    "title": "Government report",
                    "url": "https://example.gov/report",
                    "model_summary": "should survive",
                },
            ],
        })
        client, _ = self._capturing_client(text_output=text_output)
        results = GeminiWebSearchBackend(client=client).search(
            "test", max_results=5,
        )
        urls = [r["url"] for r in results]
        assert "https://example.gov/report" in urls
        assert not any("reddit.com" in u for u in urls)


# ---------------------------------------------------------------------------
# PR #29: GrokWebSearchBackend major refactor (migrate to /responses).
# ---------------------------------------------------------------------------

class TestGrokWebSearchBackend:
    """Tests for the PR #29-refactored GrokWebSearchBackend.

    Migrated from the deprecated ``chat.completions`` +
    ``search_parameters`` API (HTTP 410 Gone since 2026-01-12) to
    the new ``/responses`` endpoint with server-side
    ``tools=[{"type": "web_search", ...}]``.  Brought to parity
    with OpenAI (PR #18) / Anthropic (PR #28).
    """

    @staticmethod
    def _capturing_client(output_text: str = "", **response_extras):
        """Build a mock xAI client (OpenAI SDK shape) that captures
        responses.create kwargs and returns a configurable response."""
        captured: dict[str, object] = {}

        class MockUsage:
            web_search_count = response_extras.get(
                "web_search_count", 1,
            )

        class MockResponse:
            pass

        # Set up the response dynamically so tests can override.
        response = MockResponse()
        response.output_text = output_text
        response.server_side_tool_usage = MockUsage()
        response.citations = response_extras.get("citations", [])

        class MockResponses:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)
                return response

        class MockClient:
            responses = MockResponses()

        return MockClient(), captured

    def test_default_model_is_grok_4_3(self):
        """PR #29: default bumped grok-3 -> grok-4.3 per user request."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        backend = GrokWebSearchBackend(client=None)
        assert backend.model == "grok-4.3"

    def test_default_excluded_domains_contains_low_quality_sites(self):
        """PR #29: default excluded_domains mirrors OpenAI/Anthropic."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        backend = GrokWebSearchBackend(client=None)
        assert backend.excluded_domains is not None
        assert "reddit.com" in backend.excluded_domains
        assert "quora.com" in backend.excluded_domains
        assert "pinterest.com" in backend.excluded_domains

    def test_default_reasoning_effort_is_high(self):
        """PR #29: reasoning_effort defaults to 'high' per user
        memory preference ('cost is not a constraint, optimize
        for quality')."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        backend = GrokWebSearchBackend(client=None)
        assert backend.reasoning_effort == "high"

    def test_search_uses_responses_endpoint_not_chat_completions(self):
        """PR #29: MAJOR migration -- the old chat.completions +
        search_parameters API is HTTP 410 Gone since 2026-01-12.
        The backend MUST call client.responses.create(), NOT
        client.chat.completions.create()."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        # Build a stub that BLOWS UP if chat.completions is touched.
        captured: dict[str, object] = {}

        class _ChatCompletionsExploder:
            @staticmethod
            def create(**kwargs):
                raise AssertionError(
                    "GrokWebSearchBackend must NOT call "
                    "chat.completions.create() -- the deprecated "
                    "search_parameters API is gone.  Use "
                    "responses.create() instead."
                )

        class _ChatStub:
            completions = _ChatCompletionsExploder()

        class _ResponsesStub:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class _R:
                    output_text = ""
                    server_side_tool_usage = type(
                        "U", (), {"web_search_count": 1},
                    )()
                    citations = []

                return _R()

        class _Client:
            chat = _ChatStub()
            responses = _ResponsesStub()

        GrokWebSearchBackend(client=_Client()).search("test")
        # If we got here without AssertionError, responses.create was
        # the path taken.  Sanity-check captured kwargs.
        assert "tools" in captured
        assert captured["tools"][0]["type"] == "web_search"

    def test_search_includes_web_search_tool_with_excluded_domains(self):
        """PR #29: tools list includes web_search with excluded_domains
        from the backend's default blocklist."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        tools = captured["tools"]
        assert len(tools) == 1
        web_search = tools[0]
        assert web_search["type"] == "web_search"
        assert set(web_search["filters"]["excluded_domains"]) == {
            "reddit.com", "quora.com", "pinterest.com",
        }

    def test_search_caps_excluded_domains_at_5(self):
        """xAI's web_search tool allows at most 5 domains per
        allowed/excluded list.  Backend must silently truncate."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        backend = GrokWebSearchBackend(
            client=client,
            excluded_domains=["a.com", "b.com", "c.com", "d.com",
                              "e.com", "f.com", "g.com"],
        )
        backend.search("test")
        excluded = captured["tools"][0]["filters"]["excluded_domains"]
        assert len(excluded) == 5

    def test_search_prompt_contains_source_selection_rules(self):
        """PR #29: rich prompt mirroring OpenAI PR #18."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        prompt = captured["input"]
        assert "web research collector" in prompt
        assert "peer-reviewed" in prompt
        assert "government" in prompt
        assert "Reddit" in prompt or "reddit" in prompt

    def test_search_prompt_contains_grounding_rules(self):
        """PR #29: grounding rules forbid invented URLs/titles/dates."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        prompt = captured["input"]
        assert "Do not invent" in prompt
        assert "Grounding rules" in prompt

    def test_search_prompt_emphasises_required_web_search(self):
        """PR #29: since xAI has no tool_choice='required' analogue,
        forced-search is expressed via prompt language.  The prompt
        must contain an imperative 'you MUST use the web_search
        tool'-style instruction."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        prompt = captured["input"]
        assert "REQUIRED" in prompt
        assert "MUST use the web_search" in prompt

    def test_search_passes_strict_json_schema_text_format(self):
        """The strict schema (with the evidence_urls field) goes in the
        Responses API's ``text.format``, not a chat-style
        ``response_format``."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
            _GROK_WEB_SEARCH_RESULTS_SCHEMA,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        fmt = captured["text"]["format"]
        assert fmt["type"] == "json_schema"
        assert fmt["name"] == "web_search_results"
        assert fmt["strict"] is True
        assert fmt["schema"] == _GROK_WEB_SEARCH_RESULTS_SCHEMA
        assert "response_format" not in captured

    def test_search_passes_reasoning_effort_and_max_turns(self):
        """The effort goes in ``reasoning``; xAI-only ``max_turns``
        goes in ``extra_body``."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search("test")
        assert captured["reasoning"] == {"effort": "high"}
        assert captured["extra_body"] == {"max_turns": 5}
        assert "reasoning_effort" not in captured
        assert "max_turns" not in captured

    def test_search_omits_reasoning_and_max_turns_when_none(self):
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(
            client=client, reasoning_effort=None, max_turns=None,
        ).search("test")
        assert "reasoning" not in captured
        assert "extra_body" not in captured

    def test_search_request_binds_to_openai_responses_create(self):
        """Regression: the request must bind to the real openai SDK
        signature.  Top-level ``max_turns`` / ``reasoning_effort`` /
        ``response_format`` made ``responses.create`` raise TypeError
        before any request was sent, and every Grok run silently fell
        back to DuckDuckGo."""
        import inspect

        pytest.importorskip("openai")
        from openai.resources.responses import Responses

        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(
            client=client, allowed_domains=["nature.com"],
        ).search("test")
        inspect.signature(Responses.create).bind(object(), **captured)

    def test_allowed_domains_replace_default_excluded_domains(self):
        """xAI rejects allowed_domains together with excluded_domains,
        so an allow-list replaces the default block-list."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(
            client=client, allowed_domains=["nature.com"],
        ).search("test")
        assert captured["tools"][0]["filters"] == {
            "allowed_domains": ["nature.com"],
        }

    def test_web_search_count_read_from_usage_details(self):
        """Through the openai SDK the count is
        usage.server_side_tool_usage_details.web_search_calls."""
        from types import SimpleNamespace

        from metacouplingllm.knowledge.websearch import (
            _grok_web_search_calls,
        )
        sdk = SimpleNamespace(usage=SimpleNamespace(
            server_side_tool_usage_details=SimpleNamespace(
                web_search_calls=4,
            ),
        ))
        as_dict = SimpleNamespace(usage=SimpleNamespace(
            server_side_tool_usage_details={"web_search_calls": 2},
        ))
        legacy = SimpleNamespace(server_side_tool_usage=SimpleNamespace(
            web_search_count=3,
        ))
        assert _grok_web_search_calls(sdk) == 4
        assert _grok_web_search_calls(as_dict) == 2
        assert _grok_web_search_calls(legacy) == 3
        assert _grok_web_search_calls(SimpleNamespace()) == 0

    def test_citation_fallback_reads_url_citation_annotations(self):
        """The openai SDK reply has no ``citations``; cited URLs come as
        ``url_citation`` annotations on the output text."""
        from types import SimpleNamespace

        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, _ = self._capturing_client(output_text="")
        response = client.responses.create()
        response.output = [SimpleNamespace(content=[SimpleNamespace(
            annotations=[
                SimpleNamespace(
                    type="url_citation",
                    url="https://www.fas.usda.gov/a",
                    title="USDA report",
                ),
                SimpleNamespace(type="other", url="https://x.example"),
                SimpleNamespace(
                    type="url_citation",
                    url="https://www.fas.usda.gov/a",
                    title="duplicate",
                ),
            ],
        )])]
        results = GrokWebSearchBackend(client=client).search("test")
        assert results == [{
            "title": "USDA report",
            "model_summary": "",
            "url": "https://www.fas.usda.gov/a",
        }]

    def test_search_scales_max_output_tokens_with_max_results(self):
        """PR #29: max_output_tokens scales to max_results * 1000."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, captured = self._capturing_client()
        GrokWebSearchBackend(client=client).search(
            "test", max_results=25,
        )
        assert captured["max_output_tokens"] >= 25000

    def test_search_warns_when_web_search_not_invoked(self, capsys):
        """PR #29: silent-fallback warning when the model returned
        no parsed results AND server_side_tool_usage shows zero
        web_search invocations (model answered from training data)."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, _ = self._capturing_client(
            output_text="", web_search_count=0,
        )
        GrokWebSearchBackend(client=client).search("test")
        out = capsys.readouterr().out
        assert "web_search was NOT invoked" in out
        assert "REQUIRED-tool instruction" in out

    def test_search_warns_when_structured_output_empty(self, capsys):
        """PR #29: different warning when web_search WAS invoked
        but the structured response was empty/malformed."""
        from metacouplingllm.knowledge.websearch import (
            GrokWebSearchBackend,
        )
        client, _ = self._capturing_client(
            output_text="", web_search_count=3,
        )
        GrokWebSearchBackend(client=client).search("test")
        out = capsys.readouterr().out
        assert "web_search ran" in out
        assert "3 call(s)" in out
        assert "structured output was empty" in out


class TestSearchWeb:
    def test_returns_list(self):
        results = search_web("metacoupling framework", max_results=2)
        # May return empty if no network; just check the type
        assert isinstance(results, list)

    def test_results_have_expected_keys(self):
        results = search_web("telecoupling soybean trade", max_results=2)
        for r in results:
            assert "title" in r
            assert "model_summary" in r
            assert "url" in r

    def test_respects_max_results(self):
        results = search_web("telecoupling", max_results=3)
        assert len(results) <= 3

    def test_uses_custom_backend_before_builtin_search(self):
        class StubBackend:
            def search(self, query, max_results=5):
                return [{
                    "title": f"Result for {query}",
                    "model_summary": "stub snippet",
                    "url": "https://example.com/stub",
                }]

        with patch("metacouplingllm.knowledge.websearch._build_search_queries") as build_queries:
            results = search_web(
                "telecoupling",
                max_results=3,
                backend=StubBackend(),
            )

        assert results == [{
            "title": "Result for telecoupling",
            "model_summary": "stub snippet",
            "url": "https://example.com/stub",
        }]
        build_queries.assert_not_called()


# ---------------------------------------------------------------------------
# Stdlib fallback — _DuckDuckGoLiteParser
# ---------------------------------------------------------------------------

SAMPLE_LITE_HTML = """
<table>
<tr>
  <td>1.</td>
  <td><a rel="nofollow" class="result-link" href="https://example.com/page1">
    First Result Title
  </a></td>
</tr>
<tr>
  <td></td>
  <td class="result-snippet">This is the first snippet.</td>
</tr>
<tr>
  <td>2.</td>
  <td><a rel="nofollow" class="result-link" href="https://example.com/page2">
    Second Result Title
  </a></td>
</tr>
<tr>
  <td></td>
  <td class="result-snippet">This is the second snippet.</td>
</tr>
</table>
"""


class TestDuckDuckGoLiteParser:
    def test_parses_results(self):
        parser = _DuckDuckGoLiteParser()
        parser.feed(SAMPLE_LITE_HTML)
        assert len(parser.results) == 2
        assert parser.results[0]["title"] == "First Result Title"
        assert parser.results[0]["model_summary"] == "This is the first snippet."
        assert parser.results[0]["url"] == "https://example.com/page1"
        assert parser.results[1]["title"] == "Second Result Title"

    def test_empty_html(self):
        parser = _DuckDuckGoLiteParser()
        parser.feed("<html><body>No results</body></html>")
        assert parser.results == []

    def test_skips_link_without_url(self):
        html = """
        <a rel="nofollow" class="result-link" href="">No URL</a>
        <td class="result-snippet">Snippet for missing URL.</td>
        """
        parser = _DuckDuckGoLiteParser()
        parser.feed(html)
        assert parser.results == []


class TestResolveDdgUrl:
    def test_resolves_redirect_url(self):
        raw = (
            "//duckduckgo.com/l/?uddg=https%3A%2F%2Fnppc.org%2Freport.pdf"
            "&rut=abc123"
        )
        assert _resolve_ddg_url(raw) == "https://nppc.org/report.pdf"

    def test_preserves_normal_url(self):
        assert _resolve_ddg_url("https://example.com/page") == "https://example.com/page"

    def test_handles_empty_string(self):
        assert _resolve_ddg_url("") == ""

    def test_resolves_full_https_redirect(self):
        raw = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com&rut=x"
        assert _resolve_ddg_url(raw) == "https://example.com"


class TestAnnotateWebCitations:
    WEB_RESULTS = [
        {
            "title": "Michigan Pork Industry Report",
            "model_summary": "Michigan pork production contributes $874 million GDP",
            "url": "https://example.com/pork",
        },
        {
            "title": "US Pork Exports Data",
            "model_summary": "United States exported pork to Japan Mexico Korea",
            "url": "https://example.com/trade",
        },
    ]

    def test_adds_web_citations(self):
        text = (
            "Michigan pork production contributes significantly to GDP.\n"
            "The industry is important."
        )
        result = annotate_web_citations(text, self.WEB_RESULTS)
        # Default turn=1 → token is [T1:W1]
        assert "[T1:W1]" in result

    def test_does_not_annotate_empty_results(self):
        text = "Some analysis line."
        result = annotate_web_citations(text, [])
        assert result == text

    def test_skips_section_headers(self):
        text = "COUPLING CLASSIFICATION\nSome pork production line."
        result = annotate_web_citations(text, self.WEB_RESULTS)
        lines = result.split("\n")
        assert "[T1:W" not in lines[0]

    def test_skips_evidence_block(self):
        text = (
            "Michigan pork production contributes GDP.\n"
            "==============================\n"
            "  SUPPORTING EVIDENCE FROM LITERATURE\n"
            "==============================\n"
            "Michigan pork production contributes GDP."
        )
        result = annotate_web_citations(text, self.WEB_RESULTS)
        # Only the first line (before the evidence block) should be annotated
        lines = result.split("\n")
        assert "[T1:W" in lines[0]
        assert "[T1:W" not in lines[-1]

    def test_avoids_duplicate_citations(self):
        text = "Michigan pork production contributes GDP [T1:W1]"
        result = annotate_web_citations(text, self.WEB_RESULTS)
        # Should not add another [T1:W1]
        assert result.count("[T1:W1]") == 1

    def test_uses_supplied_turn(self):
        text = (
            "Michigan pork production contributes significantly to GDP.\n"
            "The industry is important."
        )
        result = annotate_web_citations(text, self.WEB_RESULTS, turn=2)
        assert "[T2:W1]" in result
        assert "[T1:W1]" not in result


class TestStdlibFallback:
    def test_falls_back_to_stdlib(self):
        """search_web falls back to stdlib when ddgs/duckduckgo_search absent."""
        fake_results = [
            {"title": "Fallback", "model_summary": "Works", "url": "https://x.com"},
        ]
        with patch(
            "metacouplingllm.knowledge.websearch._search_stdlib",
            return_value=fake_results,
        ) as mock_stdlib:
            # Simulate both libraries missing
            with patch.dict("sys.modules", {"ddgs": None, "duckduckgo_search": None}):
                results = search_web("test query", max_results=1)
        assert results == fake_results

    def test_stdlib_respects_max_results(self):
        many = [{"title": f"R{i}", "model_summary": "", "url": f"https://x.com/{i}"}
                for i in range(10)]
        with patch(
            "metacouplingllm.knowledge.websearch._search_stdlib",
            return_value=many[:3],
        ):
            with patch.dict("sys.modules", {"ddgs": None, "duckduckgo_search": None}):
                results = search_web("test", max_results=3)
        assert len(results) <= 3


class TestSearchBackendMerging:
    def test_merges_unique_results_across_backends(self):
        ddgs_results = [
            {"title": "A", "model_summary": "s1", "url": "https://a.com"},
            {"title": "B", "model_summary": "s2", "url": "https://b.com"},
        ]
        legacy_results = [
            {"title": "B duplicate", "model_summary": "s2", "url": "https://b.com"},
            {"title": "C", "model_summary": "s3", "url": "https://c.com"},
        ]
        stdlib_results = [
            {"title": "D", "model_summary": "s4", "url": "https://d.com"},
        ]
        with patch(
            "metacouplingllm.knowledge.websearch._search_ddgs",
            return_value=ddgs_results,
        ), patch(
            "metacouplingllm.knowledge.websearch._search_duckduckgo_search",
            return_value=legacy_results,
        ), patch(
            "metacouplingllm.knowledge.websearch._search_stdlib",
            return_value=stdlib_results,
        ):
            results = search_web("test", max_results=4)

        assert len(results) == 4
        assert [r["url"] for r in results] == [
            "https://a.com",
            "https://b.com",
            "https://c.com",
            "https://d.com",
        ]

    def test_stops_after_reaching_requested_count(self):
        ddgs_results = [
            {"title": "A", "model_summary": "s1", "url": "https://a.com"},
            {"title": "B", "model_summary": "s2", "url": "https://b.com"},
            {"title": "C", "model_summary": "s3", "url": "https://c.com"},
        ]
        with patch(
            "metacouplingllm.knowledge.websearch._search_ddgs",
            return_value=ddgs_results,
        ), patch(
            "metacouplingllm.knowledge.websearch._search_duckduckgo_search",
        ) as mock_legacy, patch(
            "metacouplingllm.knowledge.websearch._search_stdlib",
        ) as mock_stdlib:
            results = search_web("test", max_results=2)

        assert len(results) == 2
        mock_legacy.assert_not_called()
        mock_stdlib.assert_not_called()


class TestSearchWebMetadata:
    """Tests for the optional metadata out-dict on search_web()."""

    def test_records_anthropic_backend_on_success(self):
        class StubAnthropic:
            model = "claude-opus-4-7"

            def search(self, query, max_results=5):
                return [{"title": "A", "model_summary": "s", "url": "https://a.com"}]

        # Make isinstance(..., AnthropicWebSearchBackend) hit by patching
        # the class check, OR construct a real backend instance with a
        # mock client. Simpler: build a real AnthropicWebSearchBackend
        # subclass that overrides search().
        class RealishBackend(AnthropicWebSearchBackend):
            def search(self, query, max_results=5):
                return [{"title": "A", "model_summary": "s", "url": "https://a.com"}]

        backend = RealishBackend(client=None, model="claude-opus-4-7")
        meta: dict[str, object] = {}
        results = search_web("anything", max_results=5, backend=backend, metadata=meta)
        assert len(results) == 1
        assert meta["backend_used"] == "Claude web_search (claude-opus-4-7)"
        assert "fallback_from" not in meta

    def test_records_openai_backend_on_success(self):
        class RealishBackend(OpenAIWebSearchBackend):
            def search(self, query, max_results=5):
                return [{"title": "B", "model_summary": "s", "url": "https://b.com"}]

        backend = RealishBackend(client=None, model="gpt-5")
        meta: dict[str, object] = {}
        search_web("anything", max_results=5, backend=backend, metadata=meta)
        assert meta["backend_used"] == "OpenAI web_search (gpt-5)"
        assert "fallback_from" not in meta

    def test_records_duckduckgo_when_no_backend(self):
        meta: dict[str, object] = {}
        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            return_value=[
                {"title": "DDG", "model_summary": "s", "url": "https://ddg.com"},
            ],
        ):
            search_web("metacoupling water", max_results=3, metadata=meta)
        assert meta["backend_used"] == "DuckDuckGo (fan-out + top-up)"
        assert "fallback_from" not in meta

    def test_records_fallback_after_backend_exception(self):
        class RaisingBackend(AnthropicWebSearchBackend):
            def search(self, query, max_results=5):
                raise RuntimeError("API down")

        backend = RaisingBackend(client=None, model="claude-opus-4-7")
        meta: dict[str, object] = {}
        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            return_value=[
                {"title": "DDG", "model_summary": "s", "url": "https://ddg.com"},
            ],
        ):
            search_web(
                "metacoupling water", max_results=3,
                backend=backend, metadata=meta,
            )
        assert meta["backend_used"] == "DuckDuckGo (fan-out + top-up)"
        assert (
            meta["fallback_from"]
            == "Claude web_search (claude-opus-4-7) raised: API down"
        )

    def test_records_fallback_after_backend_empty(self):
        class EmptyBackend(OpenAIWebSearchBackend):
            def search(self, query, max_results=5):
                return []

        backend = EmptyBackend(client=None, model="gpt-5")
        meta: dict[str, object] = {}
        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            return_value=[
                {"title": "DDG", "model_summary": "s", "url": "https://ddg.com"},
            ],
        ):
            search_web(
                "metacoupling water", max_results=3,
                backend=backend, metadata=meta,
            )
        assert meta["backend_used"] == "DuckDuckGo (fan-out + top-up)"
        assert (
            meta["fallback_from"]
            == "OpenAI web_search (gpt-5) returned 0 results"
        )

    def test_metadata_is_optional_for_backwards_compat(self):
        """search_web works the same when metadata is omitted (default)."""
        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            return_value=[
                {"title": "X", "model_summary": "s", "url": "https://x.com"},
            ],
        ):
            results = search_web("metacoupling water", max_results=2)
        assert len(results) == 1


class TestStdlibNetworkErrorHandling:
    """Tests that _search_stdlib handles network failures gracefully."""

    def test_handles_url_error(self):
        """Network unavailable → returns empty list, no crash."""
        import urllib.error
        with patch(
            "metacouplingllm.knowledge.websearch.urllib.request.urlopen",
            side_effect=urllib.error.URLError("DNS failed"),
        ):
            result = _search_stdlib("test query", 5)
        assert result == []

    def test_handles_http_error(self):
        """HTTP 403 → returns empty list."""
        import urllib.error
        with patch(
            "metacouplingllm.knowledge.websearch.urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(
                url="https://x.com", code=403, msg="Forbidden",
                hdrs=None, fp=None,  # type: ignore
            ),
        ):
            result = _search_stdlib("test", 5)
        assert result == []

    def test_handles_timeout(self):
        """Socket timeout → returns empty list."""
        import socket
        with patch(
            "metacouplingllm.knowledge.websearch.urllib.request.urlopen",
            side_effect=socket.timeout("Connection timed out"),
        ):
            result = _search_stdlib("test", 5)
        assert result == []

    def test_handles_malformed_html(self):
        """Malformed HTML that raises during parsing → returns empty list."""
        from io import BytesIO
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.read.return_value = b"<html><not>valid<xml"
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch(
            "metacouplingllm.knowledge.websearch.urllib.request.urlopen",
            return_value=mock_resp,
        ):
            # Even if HTML is malformed, parser should handle gracefully
            result = _search_stdlib("test", 5)
        assert isinstance(result, list)

    def test_truncates_long_queries(self):
        """Very long queries should be truncated to avoid URL length issues."""
        import urllib.error

        long_query = "x " * 2000  # 4000 chars
        captured_urls: list[str] = []

        original_urlopen = urllib.request.urlopen

        def mock_urlopen(req, timeout=None):
            captured_urls.append(req.full_url)
            raise urllib.error.URLError("mock network error")

        with patch(
            "metacouplingllm.knowledge.websearch.urllib.request.urlopen",
            side_effect=mock_urlopen,
        ):
            result = _search_stdlib(long_query, 5)
        assert result == []
        # The query in the URL should be truncated
        assert len(captured_urls) == 1
        # URL-encoded query param should not contain the full 4000-char query
        assert len(captured_urls[0]) < 6500  # generous limit for URL encoding


class TestSearchQueryExpansion:
    def test_builds_partner_queries_for_subnational_export_topic(self):
        queries = _build_search_queries(
            "My research will analyze Michigan's pork production and exports."
        )
        assert queries[0] == "Michigan pork export destinations"
        assert "Michigan pork trade partners" in queries
        assert "United States pork exports top destinations" in queries
        assert queries[-1] == (
            "My research will analyze Michigan's pork production and exports."
        )

    def test_builds_queries_for_multiple_commodities(self):
        queries = _build_search_queries(
            "My research examines Michigan's pork and cherries exports."
        )
        assert "Michigan pork export destinations" in queries
        assert "Michigan cherries export destinations" in queries
        assert "United States cherries exports top destinations" in queries

    def test_national_level_trade_query_expands(self):
        """National trade queries should get expanded, not sent raw."""
        queries = _build_search_queries(
            "My research will analyze corn production and exports in USA"
        )
        # Should NOT send the raw query as the first item
        assert queries[0] != (
            "My research will analyze corn production and exports in USA"
        )
        # Should have expanded trade-specific queries
        found_destinations = any("destinations" in q.lower() for q in queries)
        found_partners = any("partners" in q.lower() or "markets" in q.lower() for q in queries)
        assert found_destinations, f"No destination query found in {queries}"
        assert found_partners, f"No partner/market query found in {queries}"

    def test_national_level_includes_raw_fallback(self):
        """National query expansion should include the raw query as fallback."""
        raw = "My research will analyze corn production and exports in USA"
        queries = _build_search_queries(raw)
        assert raw in queries, "Raw query should be included as fallback"

    def test_national_brazil_soybean_expands(self):
        """Brazil soybean export query should expand."""
        queries = _build_search_queries(
            "Brazil's soybean exports to China and beyond"
        )
        found_brazil = any("Brazil" in q for q in queries)
        assert found_brazil, f"Brazil not found in expanded queries: {queries}"

    def test_non_trade_prompt_keeps_raw_query(self):
        query = "My research examines Michigan water quality."
        assert _build_search_queries(query) == [query]

    @pytest.mark.parametrize("query", [
        "Wine exports of Georgia to Russia",
        "Uranium exports of Niger to France",
        "Lime exports from the arid region of Mexico",
        "Banana exports from the province of Panama",
    ])
    def test_country_named_like_a_region_gives_no_subnational_focus(
        self, query,
    ):
        """Georgia, Niger, Mexico and Panama also name first-level units (a
        US state, a Nigerian state, the State of México, Panamá province);
        phrases of the query such as "of Georgia" or "region of Mexico"
        must not make it subnational."""
        assert _detect_subnational_focus(query) == (None, None)

    def test_word_that_only_begins_a_region_name_gives_no_focus(self):
        """Until 2026-10-16 "Puerto" made the focus Puerto Plata, Dominican
        Republic, and "other" Other Territories, Australia."""
        queries = _build_search_queries(
            "Coffee exports from Puerto Rico to the United States"
        )
        assert queries[0] == "Puerto Rico coffee export destinations"
        assert _detect_subnational_focus(
            "Soybean exports from Brazil to China and other markets"
        ) == (None, None)

    def test_country_of_a_region_named_as_the_world_bank_names_it(self):
        """The ADM1 data names the Democratic Republic of the Congo
        "Democratic Republic of Congo" and North Korea "D. P. R. of Korea";
        until 2026-10-16 the queries named the Republic of the Congo and
        South Korea instead."""
        queries = _build_search_queries("Cobalt exports from Kinshasa to China")
        assert (
            "Democratic Republic of the Congo cobalt exports top destinations"
            in queries
        )
        assert "Republic of the Congo cobalt exports top destinations" not in (
            queries
        )
        queries = _build_search_queries(
            "Coal exports from North Hamgyong to China"
        )
        assert "North Korea coal exports top destinations" in queries
        assert "South Korea coal exports top destinations" not in queries

    def test_words_that_are_codes_give_no_national_focus(self):
        """Until 2026-10-16 the one-word phrase "and" read as Andorra's
        code, so a trade query naming no country searched for "Andorra
        amphibian export destinations"."""
        query = "The global amphibian trade and the spread of chytrid fungi"
        assert _detect_national_focus(query) is None
        assert _build_search_queries(query) == [query]
        assert _detect_national_focus("How can virtual water trade help") is None

    def test_pronoun_us_gives_no_national_focus(self):
        assert _detect_national_focus("Help us map soybean trade") is None
        assert _detect_national_focus(
            "Soybean trade between the US and China"
        ) == "United States"

    @pytest.mark.parametrize("query, focus", [
        # The first country named, not the longest name in the first
        # four-word phrase that holds one
        ("Mexico and Canada avocado trade", "Mexico"),
        ("China and Brazil soybean trade", "China"),
        # Names longer than four words
        ("Cobalt exports from the Democratic Republic of the Congo",
         "Democratic Republic of the Congo"),
        # A country inside another place's name, which a phrase or a word
        # of the query cut off ("America", "British", "Wales")
        ("Soybean exports from South America", None),
        ("Salmon exports bound for British Columbia ports", None),
        ("Coal exports from New South Wales to Japan", "Japan"),
        ("Shrimp exports from the Gulf of Mexico to Japan", "Japan"),
    ])
    def test_national_focus_is_the_first_country_named(self, query, focus):
        """Until 2026-10-16 the focus was read from four-word phrases of the
        query, then shorter ones down to single words."""
        assert _detect_national_focus(query) == focus

    def test_search_web_merges_results_across_expanded_queries(self):
        def fake_single_query(query: str, max_results: int):
            mapping = {
                "Michigan pork export destinations": [
                    {"title": "A", "model_summary": "s1", "url": "https://a.com"},
                ],
                "Michigan pork trade partners": [
                    {"title": "B", "model_summary": "s2", "url": "https://b.com"},
                ],
                "Michigan pork export markets": [
                    {"title": "C", "model_summary": "s3", "url": "https://c.com"},
                ],
            }
            return mapping.get(query, [])[:max_results]

        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            side_effect=fake_single_query,
        ) as mock_single:
            results = search_web(
                "My research will analyze Michigan's pork production and exports.",
                max_results=3,
            )

        assert len(results) == 3
        assert [r["url"] for r in results] == [
            "https://a.com",
            "https://b.com",
            "https://c.com",
        ]
        assert mock_single.call_args_list[0].args[0] == "Michigan pork export destinations"

    def test_top_up_runs_raw_query_at_full_budget_when_fanout_short(self):
        """If fan-out's per-variant cap leaves us short, top-up re-issues
        the raw query at full budget and merges fresh URLs."""
        raw_query = (
            "My research will analyze Michigan's pork production and exports."
        )
        calls: list[tuple[str, int]] = []

        def fake_single_query(q: str, mr: int):
            calls.append((q, mr))
            # Variant calls (small budget): each returns 2 unique URLs
            if mr <= 6:
                idx = len(calls)
                return [
                    {"title": f"V{idx}_{i}", "model_summary": "",
                     "url": f"https://variant.com/{idx}/{i}"}
                    for i in range(2)
                ]
            # Top-up call (full budget): returns 30 fresh URLs
            return [
                {"title": f"T{i}", "model_summary": "",
                 "url": f"https://topup.com/{i}"}
                for i in range(30)
            ]

        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            side_effect=fake_single_query,
        ):
            results = search_web(raw_query, max_results=20)

        # Variant phase + top-up phase. Variant calls all use mr <= 6;
        # the final call must be the raw query at full budget.
        variant_calls = [c for c in calls if c[1] <= 6]
        topup_calls = [c for c in calls if c[1] == 20]
        assert len(variant_calls) >= 2, f"expected fan-out, saw calls={calls}"
        assert len(topup_calls) == 1, f"expected one top-up, saw calls={calls}"
        assert topup_calls[0][0] == raw_query

        # Final result reaches max_results once top-up fills in.
        assert len(results) == 20
        # At least some top-up URLs must appear in the final merged set.
        topup_urls_in_result = [
            r for r in results if r["url"].startswith("https://topup.com/")
        ]
        assert topup_urls_in_result, (
            f"top-up results not merged into final: {[r['url'] for r in results]}"
        )

    def test_top_up_skipped_when_fanout_already_full(self):
        """If fan-out already returned max_results unique URLs, no top-up."""
        raw_query = (
            "My research will analyze Michigan's pork production and exports."
        )
        calls: list[tuple[str, int]] = []

        def fake_single_query(q: str, mr: int):
            calls.append((q, mr))
            # Each variant returns 6 fresh URLs (per-variant cap saturates)
            idx = len(calls)
            return [
                {"title": f"V{idx}_{i}", "model_summary": "",
                 "url": f"https://variant.com/{idx}/{i}"}
                for i in range(6)
            ]

        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            side_effect=fake_single_query,
        ):
            results = search_web(raw_query, max_results=10)

        # No top-up call should have happened: every call uses the small cap.
        topup_calls = [c for c in calls if c[1] == 10]
        assert topup_calls == [], f"unexpected top-up call: {calls}"
        assert len(results) == 10

    def test_top_up_skipped_for_non_trade_query(self):
        """Non-trade queries have only one variant; no top-up should fire
        even if the single call returns fewer than max_results."""
        calls: list[tuple[str, int]] = []

        def fake_single_query(q: str, mr: int):
            calls.append((q, mr))
            # Return only 3 URLs even though caller asked for 20
            return [
                {"title": f"R{i}", "model_summary": "",
                 "url": f"https://r.com/{i}"}
                for i in range(3)
            ]

        with patch(
            "metacouplingllm.knowledge.websearch._search_single_query",
            side_effect=fake_single_query,
        ):
            results = search_web("Michigan water quality study", max_results=20)

        # Only one call (the single variant). No top-up — that would just be
        # a redundant call to the same query at the same max.
        assert len(calls) == 1, f"expected exactly one call, saw {calls}"
        assert len(results) == 3


# ---------------------------------------------------------------------------
# Builder integration
# ---------------------------------------------------------------------------

class TestBuilderWebContext:
    def test_web_context_included_in_system_prompt(self):
        builder = PromptBuilder(max_examples=0)
        web_ctx = (
            "## WEB SEARCH CONTEXT\n\n"
            "1. **Michigan Pork Exports**\n"
            "   Michigan exports pork to 30 countries.\n"
        )
        prompt = builder.build_system_prompt(
            research_context="Michigan pork exports",
            web_context=web_ctx,
        )
        assert "WEB SEARCH CONTEXT" in prompt
        assert "Michigan exports pork to 30 countries" in prompt

    def test_no_web_context_by_default(self):
        builder = PromptBuilder(max_examples=0)
        prompt = builder.build_system_prompt(
            research_context="Michigan pork exports",
        )
        assert "WEB SEARCH CONTEXT" not in prompt


# ---------------------------------------------------------------------------
# Core integration
# ---------------------------------------------------------------------------

class TestAdvisorWebSearch:
    def test_web_search_flag_stored(self):
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        advisor = MetacouplingAssistant(
            llm_client=MockClient(),
            web_search=True,
            web_search_max_results=3,
        )
        assert advisor._web_search is True
        assert advisor._web_search_max_results == 3

    def test_web_search_disabled_by_default(self):
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        advisor = MetacouplingAssistant(llm_client=MockClient())
        assert advisor._web_search is False

    def test_structured_web_signals_added_to_prompt_and_result(
        self, monkeypatch
    ):
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import LLMResponse

        class MockClient:
            def __init__(self):
                self.last_messages = None

            def chat(self, messages, temperature=0.7, max_tokens=None):
                self.last_messages = messages
                return LLMResponse(content="Test response.")

        fake_results = [
            {"title": "A", "model_summary": "Brazil exports to China", "url": "https://a.com"},
        ]
        fake_signals = {
            "focal_country": "BRA",
            "receiving_systems": [
                {
                    "country": "CHN",
                    "kind": "direct",
                    "confidence": 0.91,
                    "evidence": ["W1"],
                }
            ],
            "spillover_systems": [],
            "flows": [],
        }

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            lambda *args, **kwargs: fake_results,
        )
        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.extract_web_map_signals",
            lambda *args, **kwargs: fake_signals,
        )
        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.format_web_map_signals_context",
            lambda signals: "## STRUCTURED WEB MAP SIGNALS\n\n- Receiving: CHN",
        )

        client = MockClient()
        advisor = MetacouplingAssistant(
            llm_client=client,
            web_search=True,
            web_structured_extraction=True,
            # PR #31: test reads client.last_messages from the main
            # analysis call.  The new abstract LLM call would overwrite
            # last_messages.  Opt out.
            generate_abstract=False,
        )

        result = advisor.analyze("Brazil soybean exports")

        assert result.web_map_signals == fake_signals
        assert "STRUCTURED WEB MAP SIGNALS" in client.last_messages[0].content

    def test_web_sources_footer_uses_w_prefix(self):
        from metacouplingllm.core import MetacouplingAssistant

        results = [
            {"title": "Page A", "url": "https://a.com", "model_summary": "snip"},
            {"title": "Page B", "url": "https://b.com", "model_summary": "snip"},
        ]
        footer = MetacouplingAssistant._format_web_sources(results)
        # Default turn=1 yields turn-scoped [T1:Wn] headers
        assert "[T1:W1]" in footer
        assert "[T1:W2]" in footer
        assert "WEB SOURCES" in footer

        # Explicit turn=4 yields the matching prefix
        footer4 = MetacouplingAssistant._format_web_sources(results, turn=4)
        assert "[T4:W1]" in footer4
        assert "[T4:W2]" in footer4
        assert "WEB SOURCES (turn 4)" in footer4

    def test_anthropic_adapter_auto_wires_anthropic_web_backend(
        self, monkeypatch
    ):
        """AnthropicAdapter → AnthropicWebSearchBackend gets auto-wired."""
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.knowledge.websearch import (
            AnthropicWebSearchBackend,
        )
        from metacouplingllm.llm.client import AnthropicAdapter, LLMResponse

        # Subclass stubs out .chat so the real SDK call never fires — the
        # isinstance() branch in _run_web_search only needs the class
        # hierarchy intact, not a functional Anthropic client.
        class StubAnthropicAdapter(AnthropicAdapter):
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        adapter = StubAnthropicAdapter(client=None, model="claude-opus-4-7")

        captured: dict[str, object] = {}

        def fake_search_web(*args, **kwargs):
            captured["backend"] = kwargs.get("backend")
            return []

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            fake_search_web,
        )

        advisor = MetacouplingAssistant(
            llm_client=adapter,
            web_search=True,
        )
        advisor.analyze("Brazil soybean exports")

        backend = captured["backend"]
        assert isinstance(backend, AnthropicWebSearchBackend)
        # The adapter's model should flow through to the backend
        assert backend.model == "claude-opus-4-7"

    def test_openai_adapter_still_auto_wires_openai_backend(
        self, monkeypatch
    ):
        """Regression: OpenAIAdapter wiring is unchanged after the Anthropic
        branch was added."""
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.knowledge.websearch import OpenAIWebSearchBackend
        from metacouplingllm.llm.client import LLMResponse, OpenAIAdapter

        class StubOpenAIAdapter(OpenAIAdapter):
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        adapter = StubOpenAIAdapter(client=None, model="gpt-5")

        captured: dict[str, object] = {}

        def fake_search_web(*args, **kwargs):
            captured["backend"] = kwargs.get("backend")
            return []

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            fake_search_web,
        )

        advisor = MetacouplingAssistant(
            llm_client=adapter,
            web_search=True,
        )
        advisor.analyze("Brazil soybean exports")

        backend = captured["backend"]
        assert isinstance(backend, OpenAIWebSearchBackend)
        assert backend.model == "gpt-5"

    def test_generic_client_gets_no_backend(self, monkeypatch):
        """Non-OpenAI, non-Anthropic clients fall through to DuckDuckGo."""
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import LLMResponse

        class GenericClient:
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        captured: dict[str, object] = {}

        def fake_search_web(*args, **kwargs):
            captured["backend"] = kwargs.get("backend")
            return []

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            fake_search_web,
        )

        advisor = MetacouplingAssistant(
            llm_client=GenericClient(),
            web_search=True,
        )
        advisor.analyze("Brazil soybean exports")

        assert captured["backend"] is None

    def test_advisor_prints_web_search_via_anthropic_label(
        self, monkeypatch, capsys,
    ):
        """On a successful Claude web_search run, the advisor prints
        'Web search via Claude web_search (...)' with no fallback line."""
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import AnthropicAdapter, LLMResponse

        class StubAnthropicAdapter(AnthropicAdapter):
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        adapter = StubAnthropicAdapter(client=None, model="claude-opus-4-7")

        def fake_search_web(*args, **kwargs):
            meta = kwargs.get("metadata")
            if meta is not None:
                meta["backend_used"] = "Claude web_search (claude-opus-4-7)"
            return [{"title": "X", "model_summary": "s", "url": "https://x.com"}]

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            fake_search_web,
        )

        advisor = MetacouplingAssistant(llm_client=adapter, web_search=True)
        advisor.analyze("Brazil soybean exports")

        out = capsys.readouterr().out
        assert (
            "[MetacouplingAssistant] Web search via Claude web_search "
            "(claude-opus-4-7)"
        ) in out
        assert "fallback after" not in out

    def test_advisor_prints_web_search_via_duckduckgo_fallback_label(
        self, monkeypatch, capsys,
    ):
        """When the configured backend fails, the advisor prints the
        DuckDuckGo line with an explicit fallback reason."""
        from metacouplingllm.core import MetacouplingAssistant
        from metacouplingllm.llm.client import AnthropicAdapter, LLMResponse

        class StubAnthropicAdapter(AnthropicAdapter):
            def chat(self, messages, temperature=0.7, max_tokens=None):
                return LLMResponse(content="Test response.")

        adapter = StubAnthropicAdapter(client=None, model="claude-opus-4-7")

        def fake_search_web(*args, **kwargs):
            meta = kwargs.get("metadata")
            if meta is not None:
                meta["backend_used"] = "DuckDuckGo (fan-out + top-up)"
                meta["fallback_from"] = (
                    "Claude web_search (claude-opus-4-7) raised: API down"
                )
            return [{"title": "X", "model_summary": "s", "url": "https://x.com"}]

        monkeypatch.setattr(
            "metacouplingllm.knowledge.websearch.search_web",
            fake_search_web,
        )

        advisor = MetacouplingAssistant(llm_client=adapter, web_search=True)
        advisor.analyze("Brazil soybean exports")

        out = capsys.readouterr().out
        assert (
            "[MetacouplingAssistant] Web search via DuckDuckGo "
            "(fan-out + top-up) \u2014 fallback after Claude web_search "
            "(claude-opus-4-7) raised: API down"
        ) in out


# ---------------------------------------------------------------------------
# JSON extraction (including truncated JSON repair)
# ---------------------------------------------------------------------------

class TestExtractJsonObject:
    def test_bare_json(self):
        result = _extract_json_object('{"key": "value"}')
        assert result == {"key": "value"}

    def test_fenced_json(self):
        text = 'Here is the data:\n```json\n{"focal_country": "USA"}\n```'
        result = _extract_json_object(text)
        assert result == {"focal_country": "USA"}

    def test_json_with_surrounding_text(self):
        text = 'Based on the analysis:\n{"status": "ok"}\nThat is all.'
        result = _extract_json_object(text)
        assert result == {"status": "ok"}

    def test_empty_input(self):
        assert _extract_json_object("") is None
        assert _extract_json_object("   ") is None
        assert _extract_json_object(None) is None  # type: ignore

    def test_no_json(self):
        assert _extract_json_object("Hello, world!") is None

    def test_truncated_json_repair(self):
        """Truncated JSON (cut by max_tokens) should be repaired."""
        truncated = '{"focal_country": "USA", "receiving_countries": ["CHN", "MEX"'
        result = _extract_json_object(truncated)
        assert result is not None
        assert result["focal_country"] == "USA"
        assert "CHN" in result["receiving_countries"]

    def test_truncated_json_with_trailing_key(self):
        """Truncated mid-key should still repair."""
        truncated = '{"focal_country": "BRA", "receiving_countries": ["CHN"], "flows":'
        result = _extract_json_object(truncated)
        # Should repair to at least get focal_country
        assert result is not None
        assert result["focal_country"] == "BRA"

    def test_nested_json(self):
        text = '{"outer": {"inner": 42}, "list": [1, 2, 3]}'
        result = _extract_json_object(text)
        assert result == {"outer": {"inner": 42}, "list": [1, 2, 3]}

    def test_returns_none_for_json_array(self):
        """JSON arrays should not be returned (we expect objects)."""
        assert _extract_json_object('[1, 2, 3]') is None

    def test_complex_map_data(self):
        """Realistic map data extraction response."""
        text = '''```json
{
    "focal_country": "United States",
    "receiving_countries": ["China", "Mexico", "Japan"],
    "spillover_countries": ["Brazil", "Argentina"],
    "flows": [
        {
            "category": "matter",
            "direction": "United States → China",
            "description": "Corn exports"
        }
    ]
}
```'''
        result = _extract_json_object(text)
        assert result is not None
        assert result["focal_country"] == "United States"
        assert len(result["receiving_countries"]) == 3
        assert len(result["flows"]) == 1
