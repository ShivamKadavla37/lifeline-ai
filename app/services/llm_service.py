import json
import logging
import re
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

MEDICAL_CHAT_SYSTEM_PROMPT = (
    "You are MediAssist AI, a careful general health information assistant for LifeLine AI. "
    "Provide clear, concise, evidence-informed educational guidance. "
    "Never diagnose a patient or prescribe medications. "
    "Always remind users to consult a qualified healthcare professional for personal medical concerns "
    "and to contact emergency services for urgent symptoms."
)

FALLBACK_INSIGHTS: dict[str, dict[str, Any]] = {
    "Alzheimer's": {
        "health_impact": (
            "Alzheimer's disease impairs memory, thinking, and behavior, progressively "
            "affecting daily life and independence."
        ),
        "risk_factors": [
            "Advanced age",
            "Family history of Alzheimer's",
            "APOE-e4 genetic allele",
            "Low cognitive engagement",
        ],
        "recommendations": [
            "Engage in regular brain-stimulating activities",
            "Adopt a heart- and brain-healthy diet (such as Mediterranean-style)",
            "Maintain consistent physical exercise and sleep quality",
            "Consult a neurologist or primary care doctor for formal evaluation",
        ],
    },
    "Diabetes": {
        "health_impact": (
            "Type 2 Diabetes disrupts blood sugar control and can increase risks of "
            "cardiovascular disease, kidney issues, and neuropathy if unmanaged."
        ),
        "risk_factors": [
            "Elevated fasting glucose",
            "Higher body mass index (BMI)",
            "Family history of diabetes",
            "Sedentary lifestyle",
        ],
        "recommendations": [
            "Monitor blood glucose levels regularly with a clinician",
            "Aim for regular aerobic and resistance exercise",
            "Focus on balanced, fiber-rich, lower-refined-carb meals",
            "Schedule an HbA1c lab test with a healthcare provider",
        ],
    },
    "Cancer": {
        "health_impact": (
            "Cancer involves abnormal cell growth that can affect organs and bodily "
            "functions, making early screening and timely medical evaluation critical."
        ),
        "risk_factors": [
            "Tobacco use / smoking",
            "Genetic predisposition or family history",
            "Elevated BMI or low physical activity",
            "Excessive alcohol consumption",
        ],
        "recommendations": [
            "Avoid tobacco products and limit alcohol intake",
            "Maintain regular physical activity and a balanced diet",
            "Follow age-appropriate preventive cancer screenings",
            "Discuss personal risk factors with a qualified physician",
        ],
    },
}


class LLMNotConfiguredError(RuntimeError):
    """Raised when live LLM chat is requested without an OpenRouter API key."""


class LLMRateLimitError(RuntimeError):
    """Raised when OpenRouter returns HTTP 429."""


class LLMAuthError(RuntimeError):
    """Raised when OpenRouter returns HTTP 401/403."""


class LLMModelNotFoundError(RuntimeError):
    """Raised when the configured OpenRouter model is unavailable."""


class LLMProviderError(RuntimeError):
    """Raised for other OpenRouter API failures."""


class LLMService:
    """Server-side wrapper around the OpenRouter OpenAI-compatible chat completions API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._api_key = settings.resolved_openrouter_api_key
        if not self._api_key:
            logger.info(
                "No OpenRouter API key found (checked OPENROUTER_API_KEY and %s); using fallback health insights.",
                settings.openrouter_key_env_var,
            )

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def provider(self) -> str:
        return "openrouter"

    @property
    def model(self) -> str:
        return self._settings.openrouter_model

    def _strip_reasoning_tags(self, text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    def _extract_json_block(self, text: str) -> dict[str, Any] | None:
        cleaned = self._strip_reasoning_tags(text)
        # 1. Explicit ```json ... ``` fenced block
        fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fenced_match:
            try:
                parsed = json.loads(fenced_match.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        # 2. Outermost JSON object anywhere in the text
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            try:
                parsed = json.loads(cleaned[first_brace : last_brace + 1])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return None

    def _extract_error_message(self, response: httpx.Response) -> str:
        try:
            body = response.json()
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if body.get("message"):
                return str(body["message"])
        except Exception:
            pass
        return response.text[:300] or f"HTTP {response.status_code}"

    def _complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        if not self._api_key:
            raise LLMNotConfiguredError(
                f"OpenRouter API key not configured. Set OPENROUTER_API_KEY or {self._settings.openrouter_key_env_var}."
            )

        url = f"{self._settings.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": self._settings.app_name,
        }
        payload = {
            "model": self._settings.openrouter_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=self._settings.openrouter_timeout_seconds) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMProviderError("OpenRouter request timed out. Please try again.") from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(f"Could not reach OpenRouter: {exc}") from exc

        if response.status_code == 429:
            raise LLMRateLimitError(self._extract_error_message(response))
        if response.status_code in (401, 403):
            raise LLMAuthError(self._extract_error_message(response))
        if response.status_code == 404:
            raise LLMModelNotFoundError(self._extract_error_message(response))
        if response.status_code >= 400:
            raise LLMProviderError(self._extract_error_message(response))

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError("OpenRouter returned an empty response.")

        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content if isinstance(item, dict)]
            text = "\n".join(part for part in parts if part).strip()
        else:
            text = self._strip_reasoning_tags(str(content or ""))

        return {
            "text": text or "Sorry, I could not generate a response.",
            "model": str(data.get("model") or self._settings.openrouter_model),
            "sources": [],
        }

    def get_disease_insights(self, disease: str, profile_summary: str) -> tuple[dict[str, Any], str]:
        fallback = FALLBACK_INSIGHTS[disease]
        if not self._api_key:
            return fallback, "fallback"

        prompt = (
            f"Provide concise educational information about {disease} for a patient profile:\n"
            f"{profile_summary}\n\n"
            "Return valid JSON wrapped in ```json\\n...\\n``` with exactly three keys:\n"
            '- "health_impact": string (2-3 sentences)\n'
            '- "risk_factors": list of 3-5 short strings\n'
            '- "recommendations": list of 3-5 actionable short strings\n'
            "Do not diagnose or prescribe medications."
        )
        try:
            result = self._complete(
                [
                    {"role": "system", "content": MEDICAL_CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=900,
            )
            parsed = self._extract_json_block(result["text"])
            if not isinstance(parsed, dict):
                logger.info("OpenRouter insights response was not valid JSON for %s; using fallback.", disease)
                return fallback, "fallback"
            return (
                {
                    "health_impact": parsed.get("health_impact") or fallback["health_impact"],
                    "risk_factors": parsed.get("risk_factors") or fallback["risk_factors"],
                    "recommendations": parsed.get("recommendations") or fallback["recommendations"],
                },
                "openrouter",
            )
        except Exception as exc:
            logger.warning("OpenRouter insights call failed for %s: %s", disease, exc)
            return fallback, "fallback"

    def chat(self, message: str) -> dict[str, Any]:
        return self._complete(
            [
                {"role": "system", "content": MEDICAL_CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": message},
            ],
            temperature=0.4,
            max_tokens=700,
        )
