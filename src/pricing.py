"""Static token-price estimates shared by the API and offline evaluations."""

# USD per million tokens (input, output). Azure estimates assume Global Standard.
# These are reference rates, not live prices or billing data.
PRICES = {
    ("openai", "gpt-5-mini"): (0.25, 2.00),
    ("openai", "gpt-5-nano"): (0.05, 0.40),
    ("azure", "gpt-5-mini"): (0.25, 2.00),
    ("azure", "gpt-5-nano"): (0.05, 0.40),
}


def cost_usd(provider: str, model: str, tokens_in: int | None, tokens_out: int | None) -> float | None:
    """Estimate uncached token cost, or return None if rates or usage are unavailable."""
    price = PRICES.get((provider, model))
    if price is None or tokens_in is None or tokens_out is None:
        return None
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000
