"""
Ollama REST API client with:
- Strict JSON-enforced prompts (every call demands structured output)
- Automatic retry with escalating strictness on parse failure
- GPU enforcement via OLLAMA_NUM_GPU env
- Token + latency tracking fed directly to MetricsTracker
"""

import asyncio
import base64
import json
import re
import time
from pathlib import Path
from typing import Optional

import aiohttp

from core import logger


# ── Prompt templates (strict JSON, no markdown) ───────────────────────────────

_STRICT_PREFIX = (
    "You are a precise video analysis AI. "
    "Your ONLY job is to output valid JSON.\n\n"
    "ABSOLUTE RULES:\n"
    "1. Your response MUST start with {{ and end with }}\n"
    "2. Do NOT write any text before or after the JSON\n"
    "3. Do NOT use markdown code blocks (no ```)\n"
    "4. Do NOT add explanations, apologies, or commentary\n"
    "5. Every field in the schema is REQUIRED\n\n"
)

PROMPT_CAPTION = (
    _STRICT_PREFIX +
    "TASK: Analyze {n_frames} video frames from clip {clip_id} "
    "spanning {start:.1f}s → {end:.1f}s of the video.\n\n"
    "OUTPUT SCHEMA — fill ALL fields:\n"
    "{{\n"
    '  "clip_id": {clip_id},\n'
    '  "time_range": "{start:.1f}s-{end:.1f}s",\n'
    '  "main_scene": "one sentence describing the main visual content",\n'
    '  "detailed_description": "2-3 sentences (MAX 50 WORDS) with ALL visible details, actions, and events",\n'
    '  "characters": [\n'
    '    {{"id": "<person_a>", "description": "physical appearance", "actions": "what they are doing"}}\n'
    "  ],\n"
    '  "objects": ["list", "of", "key", "visible", "objects"],\n'
    '  "setting": "describe the location/environment",\n'
    '  "on_screen_text": ["exact text", "numbers", "dates", "labels visible on screen — VERY IMPORTANT"],\n'
    '  "scene_change": false,\n'
    '  "clip_summary": "one complete sentence summarising everything that happens"\n'
    "}}\n\n"
    "CRITICAL: 'detailed_description' must be under 50 words. "
    "'on_screen_text' must capture ANY text, numbers, or dates shown on screen. "
    "characters list can be [] if none. Respond with JSON ONLY."
)

PROMPT_STANDARDIZE = (
    _STRICT_PREFIX +
    "TASK: {n_clips} video clip captions use temporary labels like <person_a>, <person_b> "
    "for characters. The SAME person may have different labels in different clips. "
    "Identify which labels refer to the same person and assign canonical names.\n\n"
    "CLIP DATA:\n{clips_json}\n\n"
    "OUTPUT SCHEMA:\n"
    "{{\n"
    '  "character_roster": [\n'
    '    {{\n'
    '      "canonical_name": "Servius Felix",\n'
    '      "description": "Roman legionary, protagonist",\n'
    '      "labels_used": ["<person_a>", "<person_c>"]\n'
    '    }}\n'
    "  ],\n"
    '  "standardized_clips": [\n'
    '    {{"clip_id": 0, "updated_summary": "clip summary using canonical names ONLY"}}\n'
    "  ],\n"
    '  "total_unique_characters": 3\n'
    "}}\n\n"
    "Respond with JSON ONLY."
)

PROMPT_INTENTION_MAP = (
    _STRICT_PREFIX +
    "QUESTION: {question}\n"
    "OPTIONS: A) {opt_a}  B) {opt_b}  C) {opt_c}  D) {opt_d}\n\n"
    "VIDEO SEGMENT CAPTIONS ({start_time:.1f}s to {end_time:.1f}s):\n"
    "{captions_text}\n\n"
    "TASK: Determine if this video segment contains information relevant to answering the question. "
    "Identify specific clips that might contain the answer.\n\n"
    "OUTPUT SCHEMA:\n"
    "{{\n"
    '  "relevance_score": 0.85,\n'
    '  "reasoning": "explanation of how this segment relates to the question",\n'
    '  "candidate_clip_ids": [2, 5, 8],\n'
    '  "key_subjects": ["specific detail that needs verification from frames"],\n'
    '  "partial_answer_hint": "any partial answer visible in this segment, or null"\n'
    "}}\n\n"
    "relevance_score MUST be 0.0–1.0. candidate_clip_ids MUST be actual clip IDs from the segment. "
    "Respond with JSON ONLY."
)

PROMPT_INTENTION_REDUCE = (
    _STRICT_PREFIX +
    "QUESTION: {question}\n"
    "OPTIONS: A) {opt_a}  B) {opt_b}  C) {opt_c}  D) {opt_d}\n\n"
    "SEGMENT ANALYSES (all segments of the video):\n{analyses_json}\n\n"
    "TASK: Synthesise all segment-level analyses. Identify the TOP 1–3 clip IDs most likely "
    "to contain the definitive answer. Create a purposeful visual query to examine those clips.\n\n"
    "OUTPUT SCHEMA:\n"
    "{{\n"
    '  "best_clip_ids": [5, 7],\n'
    '  "global_reasoning": "synthesis explaining which clips are most relevant and why",\n'
    '  "key_subjects_to_verify": ["exact weight in kg", "character name on screen"],\n'
    '  "purposeful_query": "Specific visual instruction: e.g. What number appears next to KG on screen?"\n'
    "}}\n\n"
    "CRITICAL: best_clip_ids MUST be a list of integers. Do NOT use letters or option values. "
    "1–3 clip IDs most likely to contain the answer. Respond with JSON ONLY."
)

PROMPT_GOALAWARE_MAP = (
    _STRICT_PREFIX +
    "QUESTION: {question}\n"
    "PURPOSEFUL QUERY: {purposeful_query}\n\n"
    "TASK: Examine the {n_frames} video frames carefully. "
    "Look specifically for: text on screen, character names, numbers, timestamps, specific actions. "
    "Answer the purposeful query using what you see.\n\n"
    "OUTPUT SCHEMA:\n"
    "{{\n"
    '  "evidence_found": true,\n'
    '  "evidence_description": "what exact evidence was found in the frames",\n'
    '  "on_screen_text": ["exact text visible: 15 CE", "20 KG"],\n'
    '  "relevant_visual_details": ["specific visual observations relevant to the question"],\n'
    '  "supports_option": "B",\n'
    '  "confidence": 0.9\n'
    "}}\n\n"
    "evidence_found: true if relevant evidence exists. "
    "supports_option: A/B/C/D if clear, else null. "
    "confidence: 0.0–1.0. Respond with JSON ONLY."
)

PROMPT_FINAL_ANSWER = (
    _STRICT_PREFIX +
    "QUESTION: {question}\n"
    "OPTIONS:\n"
    "  A) {opt_a}\n"
    "  B) {opt_b}\n"
    "  C) {opt_c}\n"
    "  D) {opt_d}\n\n"
    "EVIDENCE COLLECTED FROM VIDEO:\n{evidence_text}\n\n"
    "VIDEO CONTEXT (standardised captions):\n{context_text}\n\n"
    "TASK: Based on ALL evidence above, select the single best answer.\n\n"
    "OUTPUT SCHEMA:\n"
    "{{\n"
    '  "answer": "B",\n'
    '  "justification": "The video explicitly shows X at Y seconds which confirms option B because...",\n'
    '  "confidence": 0.95,\n'
    '  "evidence_quality": "strong"\n'
    "}}\n\n"
    'CRITICAL: "answer" MUST be exactly ONE letter: A, B, C, or D. '
    '"confidence" MUST be 0.0–1.0. '
    '"evidence_quality": one of strong / moderate / weak / inferred. '
    "Respond with JSON ONLY."
)


# ── JSON extraction helper ────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    """Try multiple strategies to extract valid JSON from model output."""
    text = text.strip()

    # Strategy 1: direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: find outermost { ... }
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Strategy 3: strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    raise ValueError(f"Cannot parse JSON from model output:\n{text[:500]}")


# ── OllamaClient ─────────────────────────────────────────────────────────────

class OllamaClient:
    """
    Async Ollama HTTP client.
    Every call returns a dict with keys: result (parsed dict), tokens_in, tokens_out, latency_sec.
    """

    def __init__(self, base_url: str, vlm_model: str, llm_model: str,
                 temperature: float = 0.05, num_ctx: int = 8192,
                 num_predict: int = 1024, num_gpu: int = 99,
                 metrics_tracker=None):
        self.base_url    = base_url.rstrip("/")
        self.vlm_model   = vlm_model
        self.llm_model   = llm_model
        self.temperature = temperature
        self.num_ctx     = num_ctx
        self.num_predict = num_predict
        self.num_gpu     = num_gpu
        self.metrics     = metrics_tracker
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        timeout = aiohttp.ClientTimeout(total=300)
        self._session = aiohttp.ClientSession(timeout=timeout)
        return self

    async def __aexit__(self, *_):
        if self._session:
            await self._session.close()

    def _options(self) -> dict:
        return {
            "temperature": self.temperature,
            "num_ctx":     self.num_ctx,
            "num_predict": self.num_predict,
            "num_gpu":     self.num_gpu,
        }

    @staticmethod
    def _encode_images(image_paths: list[str]) -> list[str]:
        encoded = []
        for p in image_paths:
            with open(p, "rb") as f:
                encoded.append(base64.b64encode(f.read()).decode("utf-8"))
        return encoded

    async def _post(self, payload: dict, retries: int = 3) -> dict:
        url = f"{self.base_url}/api/generate"
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                t0 = time.time()
                async with self._session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    raw = await resp.json(content_type=None)
                latency = time.time() - t0
                return {
                    "text":        raw.get("response", ""),
                    "tokens_in":   raw.get("prompt_eval_count", 0),
                    "tokens_out":  raw.get("eval_count", 0),
                    "latency_sec": latency,
                }
            except Exception as e:
                last_err = e
                if attempt < retries:
                    await asyncio.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama POST failed after {retries} attempts: {last_err}")

    async def _call_with_retry(self, payload: dict, call_type: str) -> dict:
        """Call Ollama, retry with more explicit instructions if JSON parse fails."""
        for attempt in range(1, 4):
            raw = await self._post(payload)
            try:
                result = _extract_json(raw["text"])
                # Track metrics
                if self.metrics:
                    if call_type == "vlm":
                        self.metrics.add_vlm_call(
                            raw["tokens_in"], raw["tokens_out"], raw["latency_sec"])
                    else:
                        self.metrics.add_llm_call(
                            raw["tokens_in"], raw["tokens_out"], raw["latency_sec"])
                return {**raw, "result": result}
            except ValueError:
                if attempt < 3:
                    logger.warn(f"JSON parse failed (attempt {attempt}), retrying with stricter prompt...")
                    # Escalate strictness
                    payload["prompt"] = (
                        "CRITICAL ERROR: Your previous response was not valid JSON. "
                        "You MUST respond with ONLY a JSON object. "
                        "Start with {{ and end with }}. No other text.\n\n"
                    ) + payload["prompt"]
                else:
                    logger.error(f"JSON parse failed after 3 attempts. Raw: {raw['text'][:200]}")
                    raise

    # ── Public VLM/LLM methods ──────────────────────────────────────────────

    async def caption_clip(self, clip_id: int, start: float, end: float,
                           frame_paths: list[str]) -> dict:
        """Stage 1 Map: caption a video clip given its frames."""
        if self.metrics:
            self.metrics.record_frames(len(frame_paths))
        images = self._encode_images(frame_paths)
        prompt = PROMPT_CAPTION.format(
            n_frames=len(frame_paths), clip_id=clip_id, start=start, end=end)
        payload = {
            "model":   self.vlm_model,
            "prompt":  prompt,
            "images":  images,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "vlm")

    async def standardize_characters(self, clips_data: list[dict]) -> dict:
        """Stage 1 Reduce: standardize character names across all clips."""
        clips_json = json.dumps(clips_data, indent=2)
        prompt = PROMPT_STANDARDIZE.format(
            n_clips=len(clips_data), clips_json=clips_json)
        payload = {
            "model":   self.llm_model,
            "prompt":  prompt,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "llm")

    async def analyze_intention(self, question: dict, segment_captions: list[dict],
                                seg_start: float, seg_end: float) -> dict:
        """Stage 2 Map: analyze segment relevance for a question."""
        captions_text = "\n".join(
            f"[Clip {c['clip_id']} | {c.get('time_range','?')}] {c.get('clip_summary', c.get('detailed_description',''))}"
            for c in segment_captions
        )
        opts = question["options"]
        prompt = PROMPT_INTENTION_MAP.format(
            question=question["text"],
            opt_a=opts["A"], opt_b=opts["B"], opt_c=opts["C"], opt_d=opts["D"],
            start_time=seg_start, end_time=seg_end,
            captions_text=captions_text,
        )
        payload = {
            "model":   self.vlm_model,
            "prompt":  prompt,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "vlm")

    async def reduce_intention(self, question: dict, segment_analyses: list[dict]) -> dict:
        """Stage 2 Reduce: aggregate segment analyses into best candidate scenes."""
        opts = question["options"]
        analyses_json = json.dumps(segment_analyses, indent=2)
        prompt = PROMPT_INTENTION_REDUCE.format(
            question=question["text"],
            opt_a=opts["A"], opt_b=opts["B"], opt_c=opts["C"], opt_d=opts["D"],
            analyses_json=analyses_json,
        )
        payload = {
            "model":   self.llm_model,
            "prompt":  prompt,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "llm")

    async def goal_aware_analysis(self, question: dict, purposeful_query: str,
                                  frame_paths: list[str]) -> dict:
        """Stage 3 Map: targeted visual analysis of candidate scene frames."""
        if self.metrics:
            self.metrics.record_frames(len(frame_paths))
        images = self._encode_images(frame_paths)
        prompt = PROMPT_GOALAWARE_MAP.format(
            question=question["text"],
            purposeful_query=purposeful_query,
            n_frames=len(frame_paths),
        )
        payload = {
            "model":   self.vlm_model,
            "prompt":  prompt,
            "images":  images,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "vlm")

    async def generate_final_answer(self, question: dict,
                                    evidence_items: list[dict],
                                    context_captions: list[dict]) -> dict:
        """Stage 3 Reduce: generate final MCQ answer from all evidence."""
        opts = question["options"]
        evidence_text = "\n".join(
            f"[Scene {e.get('clip_id','?')}] {e.get('evidence_description','')}"
            for e in evidence_items if e.get("evidence_found")
        ) or "No strong visual evidence found — reason from captions."
        context_text = "\n".join(
            f"[{c.get('time_range','?')}] {c.get('clip_summary','')}"
            for c in context_captions[:20]
        )
        prompt = PROMPT_FINAL_ANSWER.format(
            question=question["text"],
            opt_a=opts["A"], opt_b=opts["B"], opt_c=opts["C"], opt_d=opts["D"],
            evidence_text=evidence_text,
            context_text=context_text,
        )
        payload = {
            "model":   self.llm_model,
            "prompt":  prompt,
            "stream":  False,
            "options": self._options(),
        }
        return await self._call_with_retry(payload, "llm")

    async def warmup(self):
        """Pre-load both models into GPU before the main pipeline starts."""
        logger.info("Pre-warming VLM on GPU...")
        warmup_payload = {
            "model":  self.vlm_model,
            "prompt": '{"warmup": true}',
            "stream": False,
            "options": {"num_gpu": self.num_gpu},
        }
        try:
            await self._post(warmup_payload, retries=1)
            logger.ok(f"VLM {self.vlm_model} loaded on GPU")
        except Exception as e:
            logger.warn(f"VLM warmup failed: {e}")

        logger.info("Pre-warming LLM on GPU...")
        warmup_payload["model"] = self.llm_model
        try:
            await self._post(warmup_payload, retries=1)
            logger.ok(f"LLM {self.llm_model} loaded on GPU")
        except Exception as e:
            logger.warn(f"LLM warmup failed: {e}")
