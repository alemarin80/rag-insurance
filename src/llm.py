"""Provider-neutral structured LLM calls (Gemini, OpenAI, Azure OpenAI, Anthropic).

Select the provider and model with env vars (or function arguments):

    LLM_PROVIDER=gemini|openai|azure|anthropic   LLM_MODEL=<model id>   # answer generation
    JUDGE_PROVIDER=...                     JUDGE_MODEL=...           # eval LLM judge
    SIM_PROVIDER=...                       SIM_MODEL=...             # eval question + user simulator
                                                                     # (all fall back to LLM_*)
    LLM_EFFORT=minimal|low|medium|high|default   (also JUDGE_EFFORT, SIM_EFFORT)
        Reasoning effort per role. Defaults: llm=low, sim=low, judge=default (provider default).

API keys are read by each SDK: GEMINI_API_KEY (or GOOGLE_API_KEY), OPENAI_API_KEY,
ANTHROPIC_API_KEY (or an `ant auth login` sign-in). Embeddings are NOT handled here and stay on Gemini.

Azure OpenAI (step 17) needs AZURE_OPENAI_ENDPOINT (https://RESOURCE.openai.azure.com) and either
AZURE_OPENAI_API_KEY or an Azure sign-in: the app's managed identity in the cloud, `az login` on a laptop.
LLM_MODEL is the deployment name; infra/azure names each deployment after its model.

# Dictionary with suggested models:
SUGGESTED_MODELS = {
    "gemini": [
        "gemini-4-hydrogen",  # tested; used for generation and judging so far
    ],
    "openai": [
        "gpt-5-nano",  # tested; cheapest and fastest
        "gpt-5-mini",  # tested; good default for generation
        "gpt-5.5",  # untested; DEFAULT_MODELS value
    ],
    "azure": [
        "gpt-5-mini",  # the deployment in infra/azure
    ],
    "anthropic": [
        "claude-haiku-5-5",  # untested; cheapest and fastest
        "claude-sonnet-5-5",  # untested; cheaper than Opus, good judge
        "claude-opus-5-5",  # untested; DEFAULT_MODELS value
    ],
}
"""
import os
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_PROVIDER = "openai"
DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "azure": "gpt-5-mini",
    "gemini": "gemini-4-hydrogen",
    "openai": "gpt-5.5",
}

# Token scope for Azure OpenAI with an Entra ID sign-in (no API key).
AZURE_SCOPE = "https://cognitiveservices.azure.com/.default"

# Embeddings: one source of truth, used by ingest.py and search.py (Gemini only).
# Changing the model or EMBED_DIM requires re-ingesting all chunks, and recreating
# the `chunks` table (db.py builds `vector(EMBED_DIM)` only when the table is new).
EMBED_MODEL = "gemini-embedding-2-preview"
EMBED_DIM = 768  # via Matryoshka truncation

# Reasoning effort per role. Set LLM_EFFORT, JUDGE_EFFORT, SIM_EFFORT or CTX_EFFORT (chunk contexts) in .env to change it.
# "default" means: send no effort setting and use the provider's own default.
EFFORTS = ("minimal", "low", "medium", "high")
DEFAULT_EFFORT = {"llm": "low", "sim": "low", "judge": "default", "ctx": "low"}

# Anthropic effort levels are low, medium, high, xhigh and max; "minimal" maps to "low".
ANTHROPIC_EFFORT = {"minimal": "low"}
# Models whose safety refusals the API can re-run on a fallback model (server-side fallbacks).
ANTHROPIC_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

_clients: dict = {}


def resolve(role: str = "llm", provider: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Return (provider, model). role is 'llm' (generation), 'judge' or 'sim' (evals)."""
    prefix = role.upper()
    provider = (
        provider
        or os.getenv(f"{prefix}_PROVIDER")
        or os.getenv("LLM_PROVIDER")
        or DEFAULT_PROVIDER
    ).lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider {provider!r}. Use one of {list(DEFAULT_MODELS)}.")
    # A judge on a different provider than LLM_* must not inherit LLM_MODEL.
    env_model = os.getenv(f"{prefix}_MODEL")
    if not env_model and provider == (os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).lower():
        env_model = os.getenv("LLM_MODEL")
    return provider, model or env_model or DEFAULT_MODELS[provider]


ROLES = ("llm", "judge", "sim")  # generator, LLM judge, question/user simulator


def _model_family(choice: tuple[str, str]) -> tuple[str, str]:
    """Azure OpenAI serves the OpenAI models, so azure/gpt-5-mini is the same model as openai/gpt-5-mini."""
    provider, model = choice
    return ("openai" if provider == "azure" else provider), model


def check_roles_differ() -> None:
    """Raise if any two roles (generator, judge, simulator) use the same provider and model.

    A model grading its own answers, or writing the questions it later answers or
    grades, is biased toward them. Set ALLOW_SAME_MODELS=1 to override on purpose,
    for example for a cheap local run.
    """
    if os.getenv("ALLOW_SAME_MODELS") == "1":
        return
    chosen = {role: resolve(role) for role in ROLES}
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if _model_family(chosen[a]) == _model_family(chosen[b]):
                raise ValueError(
                    f"Roles '{a}' and '{b}' both use {chosen[a][0]}/{chosen[a][1]}. Set "
                    f"{b.upper()}_PROVIDER and/or {b.upper()}_MODEL to a different model, "
                    "or ALLOW_SAME_MODELS=1 to allow it."
                )


def _client(provider: str):
    """Create each SDK client lazily so unused SDKs need not be installed."""
    if provider not in _clients:
        if provider == "gemini":
            from google import genai

            _clients[provider] = genai.Client()
        elif provider == "openai":
            from openai import OpenAI

            _clients[provider] = OpenAI()
        elif provider == "azure":
            # The Azure v1 endpoint takes the plain OpenAI client, so the Responses API calls are the same.
            from openai import OpenAI

            key = os.getenv("AZURE_OPENAI_API_KEY")
            if not key:
                from azure.identity import DefaultAzureCredential, get_bearer_token_provider

                key = get_bearer_token_provider(DefaultAzureCredential(), AZURE_SCOPE)
            endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
            _clients[provider] = OpenAI(base_url=f"{endpoint}/openai/v1/", api_key=key)
        else:
            from anthropic import Anthropic

            _clients[provider] = Anthropic()
    return _clients[provider]


def resolve_effort(role: str = "llm", effort: str | None = None) -> str | None:
    """Return the reasoning effort for a role, or None to use the provider default."""
    value = (effort or os.getenv(f"{role.upper()}_EFFORT") or DEFAULT_EFFORT[role]).lower()
    if value == "default":
        return None
    if value not in EFFORTS:
        raise ValueError(f"Unknown effort {value!r}. Use one of {list(EFFORTS)} or 'default'.")
    return value


def generate_structured(prompt: str, schema: type[T], **kwargs) -> T:
    """Send prompt, return a validated instance of schema. See generate_structured_usage."""
    return generate_structured_usage(prompt, schema, **kwargs)[0]


def generate_structured_usage(
    prompt: str,
    schema: type[T],
    *,
    role: str = "llm",
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    effort: str | None = None,
) -> tuple[T, int | None, int | None]:
    """Send prompt, return (validated schema instance, input tokens, output tokens).

    effort sets the reasoning effort (see EFFORTS); None reads {ROLE}_EFFORT from the
    environment. Gemini maps it to thinking_level, OpenAI reasoning models to
    reasoning.effort and Anthropic to output_config.effort. gpt-4* ignores it.
    temperature applies to Gemini and gpt-4* only: current Claude and gpt-5 models reject it.
    Output tokens include reasoning tokens.
    """
    provider, model = resolve(role, provider, model)
    effort = resolve_effort(role, effort)
    client = _client(provider)

    if provider == "gemini":
        from google.genai import types

        cfg = dict(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        if effort:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=effort)
        res = client.models.generate_content(
            model=model, contents=prompt, config=types.GenerateContentConfig(**cfg)
        )
        u = res.usage_metadata
        out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else None
        return schema.model_validate_json(res.text), (u.prompt_token_count if u else None), out

    if provider in ("openai", "azure"):
        kwargs = {}
        if model.startswith("gpt-4"):
            kwargs["temperature"] = temperature
        elif effort:
            # Reasoning models (o-series, gpt-5*) reject temperature and accept an effort.
            kwargs["reasoning"] = {"effort": effort}
        res = client.responses.parse(
            model=model, input=prompt, text_format=schema, **kwargs
        )
        if res.output_parsed is None:
            raise RuntimeError(f"{provider} returned no parsed output (model={model}).")
        u = res.usage
        return res.output_parsed, (u.input_tokens if u else None), (u.output_tokens if u else None)

    # anthropic: structured outputs from the Pydantic schema (output_config.format).
    # Current Claude models reject temperature and forced tool calls, so neither is sent.
    kwargs = {}
    if effort:
        kwargs["output_config"] = {"effort": ANTHROPIC_EFFORT.get(effort, effort)}
    if model in ANTHROPIC_FALLBACK_MODELS:
        # On a safety refusal, the API re-runs the request on a fallback model it picks.
        kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    res = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
        **kwargs,
    )
    if res.stop_reason in ("refusal", "max_tokens") or res.parsed_output is None:
        raise RuntimeError(f"Anthropic returned no parsed output (model={model}, stop_reason={res.stop_reason}).")
    u = res.usage
    return res.parsed_output, (u.input_tokens if u else None), (u.output_tokens if u else None)
