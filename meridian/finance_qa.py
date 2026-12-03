"""Finance QA probe set shared by the CPU/CI evaluator and the NPU runner.

Kept free of torch/transformers imports so ``scripts/npu_chat.py`` can use it from a
lightweight onnxruntime-genai environment.
"""

PROMPT_TEMPLATE = "### Instruction:\n{question}\n\n### Response:\n"

# Finance QA accuracy check. Each item is graded by keyword presence:
# every group (inner list) must have at least one of its synonyms in the
# answer. ponytail: keyword grading, not semantic — upgrade to an LLM judge
# if false negatives bite. Greedy decoding keeps scores reproducible.
FINANCE_QA = [
    ("What does the acronym ETF stand for?", [["exchange"], ["traded", "trade"], ["fund"]]),
    ("In the P/E ratio, what do the letters P and E stand for?", [["price"], ["earning"]]),
    ("What does a yield curve inversion historically signal about the economy?", [["recession"]]),
    ("Who developed the Black-Scholes option pricing model?", [["black"], ["scholes"]]),
    (
        "Which U.S. institution sets the federal funds rate?",
        [["federal reserve", "the fed", "fomc"]],
    ),
    ("Is a bond a debt instrument or an equity instrument?", [["debt"]]),
    ("What does the acronym IPO stand for?", [["initial"], ["public"], ["offering"]]),
    ("What does diversification primarily reduce in an investment portfolio?", [["risk"]]),
    ("What is the formula for compound interest?", [["p(1", "(1 +", "(1+", "p (1"]]),
    (
        "In dollar-cost averaging, is the invested amount fixed or variable each period?",
        [["fixed", "constant", "same", "regular"]],
    ),
    ("What does the acronym GDP stand for?", [["gross"], ["domestic"], ["product"]]),
    (
        "Does inflation increase or decrease the purchasing power of money?",
        [["decrease", "erode", "reduce", "lower"]],
    ),
    ("What does the acronym APR stand for?", [["annual"], ["percentage"], ["rate"]]),
    (
        "In stock terms, what does a bull market refer to?",
        [["rising", "rise", "increasing", "upward", "going up"]],
    ),
    (
        "What is the primary purpose of a stock's dividend?",
        [["distribute", "pay", "share", "return", "profit", "earning", "income"]],
    ),
    ("What does the acronym ROI stand for?", [["return"], ["investment"]]),
    (
        "Which is generally considered higher risk: stocks or government bonds?",
        [["stock", "equit"]],
    ),
    ("What does liquidity measure for an asset?", [["convert", "cash", "quick", "easily", "sell"]]),
    ("What does the acronym EPS stand for?", [["earning"], ["per"], ["share"]]),
    ("What is a 401(k) primarily used for?", [["retirement"]]),
    (
        "In bond investing, how do bond prices move when interest rates rise?",
        [["fall", "decrease", "decline", "drop", "lower", "down", "inverse"]],
    ),
    (
        "What does market capitalization measure for a company?",
        [["value", "worth", "size", "price", "outstanding"]],
    ),
    ("What does the acronym CPI stand for?", [["consumer"], ["price"], ["index"]]),
    (
        "What is short selling in the stock market?",
        [["borrow", "sell", "decline", "fall", "drop", "lower price", "betting against"]],
    ),
]


def grade_answer(answer, rubric):
    """True if the answer satisfies every keyword group in the rubric."""
    low = answer.lower()
    return all(any(syn in low for syn in group) for group in rubric)
