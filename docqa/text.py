"""Tokenizer shared by BM25 and the local vector index."""
import re

STOP = set("""a an the and or of to in on for at by with from is are was were be been it its this that
these those as do does did can could should would will may might what which who whom how when where why
i you he she we they me my our your their not no if then than so such there here about into over up out
per any all each""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        out.append(stem(t))
    return out


def stem(t: str) -> str:
    """Very small suffix stripper: charging / charges / charge -> charg."""
    if t[0].isdigit() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3 and not t.endswith("ss"):
            t = t[: -len(suf)]
            break
    if t.endswith("e") and len(t) > 3:
        t = t[:-1]
    return t
