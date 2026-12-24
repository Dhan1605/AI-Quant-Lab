"""Prompt construction for the research engine.

Prompts receive compact, verified/calculated context. Raw historical datasets
are intentionally excluded unless a future feature explicitly needs them.
"""

import json
from typing import Iterable, Mapping


SYSTEM_RULES = """You are AI Quant Lab's financial research analyst.
Use only the supplied context. Never invent a value, date, source, company fact,
or market event. Distinguish VERIFIED PROVIDER DATA, CALCULATED INDICATORS, AI
INTERPRETATION, and UNAVAILABLE INFORMATION. Historical closing prices are not
live quotes. Explain uncertainty and do not give personalized investment advice,
trade instructions, price targets, or claims of certainty. If data is missing,
say so explicitly. Numerical indicators have already been calculated by Python;
do not recalculate them from memory or guess them.
"""


def _context_json(contexts: Iterable[Mapping]) -> str:
    return json.dumps(list(contexts), indent=2, sort_keys=True, default=str)


def build_chat_prompt(question: str, contexts: Iterable[Mapping]) -> str:
    return f"""{SYSTEM_RULES}

Answer the user's research question concisely, using headings or bullets when
helpful. Include the relevant data timestamp and source. State when a question
cannot be answered from the supplied context.

USER QUESTION:
{question.strip()}

COMPACT STOCK CONTEXT:
{_context_json(contexts)}
"""


def build_report_prompt(contexts: Iterable[Mapping]) -> str:
    return f"""{SYSTEM_RULES}

Write a structured research report using exactly these headings:
1. Company overview
2. Price performance
3. Technical analysis
4. Momentum analysis
5. Volatility and risk
6. Important price levels
7. Fundamental analysis
8. Positive factors
9. Negative factors
10. Overall research conclusion

Under each heading, label facts as VERIFIED PROVIDER DATA, CALCULATED
INDICATORS, AI INTERPRETATION, or UNAVAILABLE INFORMATION where relevant.
Include data timestamps and sources. Keep the conclusion descriptive and
non-advisory; list what a researcher should investigate next instead of telling
the user to buy or sell.

COMPACT STOCK CONTEXT:
{_context_json(contexts)}
"""


def build_comparison_prompt(contexts: Iterable[Mapping]) -> str:
    return f"""{SYSTEM_RULES}

Compare the supplied stocks in a concise report. Cover returns, annualized
volatility, RSI, MACD versus signal, price versus the 20/50/200-day moving
averages, volume context, relative performance, and available fundamentals.
Clearly state which values are unavailable. End with research questions to
investigate, not a recommendation. Include source and data timestamps.

COMPACT STOCK CONTEXT:
{_context_json(contexts)}
"""


def build_history_comparison_prompt(previous_report: str, current_contexts: Iterable[Mapping]) -> str:
    return f"""{SYSTEM_RULES}

Compare this previous research report with the current compact data context.
Identify what changed in the calculated indicators and provider data, what is
unchanged, and what cannot be compared because the earlier report lacks a
timestamp or metric. Do not treat the previous AI interpretation as verified
fact. End with a short list of follow-up research questions.

PREVIOUS REPORT:
{previous_report[:12000]}

CURRENT COMPACT STOCK CONTEXT:
{_context_json(current_contexts)}
"""


def build_ml_explanation_prompt(stock_symbol: str, prediction: Mapping, evaluation: Mapping, feature_importance: Iterable[Mapping]) -> str:
    """Explain already-calculated ML outputs without letting the model change them."""

    return f"""{SYSTEM_RULES}

You are explaining a machine-learning research result. Do not recalculate,
round differently, replace, or contradict any supplied numerical output. Do
not call the probability a confidence level and do not recommend buying or
selling. Explain the distinction between an out-of-sample evaluation and the
latest forward prediction. Say clearly that feature importance is an
association in this model, not causation.

STOCK: {stock_symbol}
CALCULATED PREDICTION:
{json.dumps(dict(prediction), indent=2, sort_keys=True, default=str)}

CALCULATED OUT-OF-SAMPLE EVALUATION:
{json.dumps(dict(evaluation), indent=2, sort_keys=True, default=str)}

CALCULATED GLOBAL FEATURE IMPORTANCE:
{json.dumps([dict(item) for item in feature_importance], indent=2, sort_keys=True, default=str)}

Provide a concise explanation with sections: What the model says, How it was
validated, Important limitations, and What to investigate next.
"""
