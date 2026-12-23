"""Generate exact paired demonstrations and mask tokens outside the response."""

import random

import pairs
from wsp.data import user_message
from wsp.grade import score


def make(seed):
    n = 192
    gen = pairs.examples
    examples = []
    for i, (q, ops, y, reason) in enumerate(gen(seed, n)):
        assert len(set(ops)) == 4 and ops[y] in reason
        let = "ABCD"[y]
        item = {
            "task": "choice",
            "problem": q,
            "options": "\n".join(f"{k}. {s}" for k, s in zip("ABCD", ops)),
            "answer": let,
        }
        stem = reason + "\n"
        ending = f"The answer is {ops[y]}, option {let}.\n</think>\n\n\\boxed{{" + let + "}"
        assert score(item, stem + ending, "stop", True)["correct"]
        examples.append((item, stem, ending))
    assert len({t[0]["problem"] for t in examples}) == n
    random.Random(seed + 29).shuffle(examples)
    return examples


def encode(tok, row, maskseed):
    item, stem, end = row
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user_message(item)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert prompt.rstrip().endswith("<think>")
    text = prompt + stem + end + tok.eos_token
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    ids = enc["input_ids"]
    last = len(prompt + stem + end) - 2
    gold = next(i for i, (a, b) in enumerate(offsets) if a <= last < b)
    assert text[last] == item["answer"] and ids[-1] == tok.eos_token_id
    elig = [k for k, (i, j) in enumerate(offsets) if i >= len(prompt) and i < j]
    r = random.Random(maskseed)
    # Fully supervise the closing span with 1/5 of the weight, the rest on diverse reasoning tokens.
    body = [k for k in elig if offsets[k][0] < len(prompt + stem)]
    tail = [k for k in elig if k not in body]
    assert gold in tail and len(ids) < 512
    w = [0.0] * len(ids)
    if body:
        subset = r.sample(body, min(48, len(body)))
        for k in subset:
            w[k] = 0.8 / len(subset)
    for k in tail:
        w[k] = (0.2 if body else 1.0) / len(tail)
    assert abs(sum(w) - 1) < 1e-6 and w[gold] > 0
    return ids, w, gold
