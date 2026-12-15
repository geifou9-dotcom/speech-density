"""Meeting claims, directional content coverage and optional local entailment."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import encoder, models, reasoning, value

VERSION = 4
DEFAULT = Path(__file__).with_name("meeting-v1.json")


class Weights(NamedTuple):
    roles: np.ndarray
    pairs: np.ndarray
    conversation: np.ndarray
    entailment: bool = False


@lru_cache(maxsize=4)
def load_weights(path: Path):
    obj = json.loads(path.read_text(encoding="utf8"))
    if isinstance(obj, dict) and obj.get("version") in (value.VERSION, reasoning.VERSION):
        return reasoning.load_weights(path)
    roles, pairs = value.parse_weights(obj, VERSION, Claim, role_features, pair_features)
    head = np.asarray(obj.get("conversation_weights"), dtype=float)
    dummy = Claim("", np.zeros(encoder.DIMENSION))
    if (
        head.shape != conversation_features(dummy, dummy, 1, 1.0).shape
        or not np.isfinite(head).all()
    ):
        raise ValueError("会议复述模型参数无效")
    return Weights(roles, pairs, head)


def with_entailment(weights):
    if not isinstance(weights, Weights):
        raise TypeError("本地蕴含复核需要 v0.6 语义权重")
    if not models.entailment_ready():
        raise ValueError("请先运行 python -m speech_density.models --entailment-only 安装蕴含模型")
    return weights._replace(entailment=True)


# Separate discussion of a task from undertaking it. Embedded questions,
# examples and first-person hedges occur frequently in unedited meetings.
_ORAL = tuple(
    re.compile(pattern)
    for pattern in (
        r"能不能|可不可以|是不是(?:可以|就|要|应该|先)|要不要|可以请|是否(?:能|可)|不晓得能否",
        r"希望|建议|应该要|尽量|务必|应(?:尽|向|先|由)|最好|需要请|请.{0,8}(?:提供|帮忙|协助|负责)",
        r"可以(?:再|考虑|让|把|用|改|去|做|提出|讨论|看看|试)|要麻烦|请大家|需要去",
        r"我(?:个人|自己|们|是|倒是)?(?:觉得|认为|想说|会认为|担心|想问|想请教|的看法)",
        r"是不是|吗[?。]?$|请问|请教|想问|对不对|有没有|[?？]",
        r"如果|否则|除非|假设|要是|才能|才有办法|比较有|相对|困难|麻烦|重要|不太",
        r"可能|恐怕|应该是|大概|似乎|看起来|感觉|猜测|倾向|不一定|不见得|不确定",
        r"原因|因为|所以|因此|以免|为了|这样才|要不然|导致|表示说|关系|意味着",
        r"举例|例如|比方|比如|譬如|举个|像是|以.{1,20}为例",
        r"过去|去年|今年|上次|上个|刚刚|已经|有过|目前|以前|当时|原本|当初|现在",
        r"资料|数字|记录|纪录|报告|有提到|有说|实际|当时|规定|办法|系统|平台|法第",
        r"接下来|等一下|之后会|会再|由.{1,12}来|我们(?:就|会|等)|我们这边|后续|安排|下次|下周",
        r"谢谢|辛苦|不好意思|好不好|了解了|请继续|请说|欢迎|请坐|没有问题|我明白|讲完了|掌声",
        r"^(?:哦|对|嗯|好|是|这样|那个|那|ok|没错|没有|知道了|当然)[啊啦的呀哇喔嘛呢]*[,.。! ]*$",
        r"是因为|是由于|[的其]原因(?:是|在于)|主要原因|之所以|才会导致|这就说明|我推测",
        r"^[^,，]{3,}(?:是因为|的原因|才导致|源于|是由于|造成了)",
        r"我(?:们)?(?:等下|稍后|明天|来|回去|下周|先把|再把|会再|负责|今天就)",
        r"^.{1,6}$",
        r"^.{24,}$",
        r"^.{48,}$",
    )
)
_NEW_DETAIL = re.compile(
    r"另[一外]|再来|补充|同时|除此|还(?:要|有|包括|需要)|第[二三四五六七八九十]|"
    r"例如|像是|举例|比如|比方|譬如|具体来说|特别是|尤其|并且|而且"
)
_RESTATE = re.compile(
    r"简单(?:来)?讲|换句话|我的意思|再说一遍|也就是|刚才(?:说|提)|刚刚(?:说|提)|"
    r"等于(?:是|说)|说穿了|重复一下|简言之|总的来说|总之"
)
_REQUEST = re.compile(
    r"(?:是不是(?:可以|就|先)|能不能|可不可以|要不要).{3,}(?:即可|就好|试试|先|请|提供|改|调整|办理)"
)
_NEG = re.compile(r"不必|不需要|没必要|没有必要|无须|无需|不用|不再")
_ADDED_CLAUSE = re.compile(
    r"[,，。;；](?:再|另外|这样|还要|还得|同时|而且|以便|为了|并且|以免|否则|如果|因为|"
    r"然后|其中|等.{1,15}再|但(?:是)?|不过|除非|具体|包括|尤其|比如|例如|还需要)"
)


def _normalize(text):
    # “上个星期一共” contains no Monday. Preserve “上个星期一” on its own.
    text = re.sub(r"([上下这])个?(?:星期|礼拜|周)一共", r"\1周总共", text)
    return re.sub(r"([上下这])个?(?:星期|礼拜|周)", r"\1周", text)


_CONFIRM = re.compile(
    r"^(?:对[,，]|是的|没错|所以|等于|也就是|简单说|总结|那就|所以说|换言之|"
    r"我(?:再)?确认|那你的意思)|(?:刚才|刚刚).{0,6}(?:讲|提|说)|意思是|可以理解为|换句话"
)
_TAIL = re.compile(r"[,，](?:你知道我的意思吗|对不对|是吧|是不是这样|了解|谢谢|以上)[?.!。]*$")
_TASK = re.compile(r"[,，](?:我们|我|请|后续|接下来|明天|下周|今天|大家).{0,5}(?:会|再|还要|要另)")


class Claim(reasoning.Claim):
    def __init__(self, text, vector, tokens=None):
        super().__init__(_normalize(text), vector)
        self.text = text
        self.tokens = tokens if tokens is not None else vector[None, :]
        self.request = bool(_REQUEST.search(text))
        self.oral = [bool(c.search(text)) for c in _ORAL] + [self.request]
        self.content = re.sub(
            r"我们|你们|他们|就是|这个|那个|一个|其实|的话|[是了在有也就都要的他我你]",
            "",
            self.core,
        )
        self.confirm = bool(_CONFIRM.search(text))
        self.tail = bool(_TAIL.search(text))
        self.parts = bool(re.search(r"[,，]", text))
        self.new_detail = bool(_NEW_DETAIL.search(text))
        self.restate = bool(_RESTATE.search(text))
        self.neg |= bool(_NEG.search(text))
        self.expansion = bool(_ADDED_CLAUSE.search(text) or _TASK.search(text))
        if self.tail and not reasoning._ASK.search(_TAIL.sub("", text)):
            self.ask = False
        if self.request:
            self.suggest = True
            self.ask = False


def encode_claims(texts):
    normalized = [value._canonical(reasoning._normalize(_normalize(t))) for t in texts]
    vectors, tokens = encoder.encode_tokens(normalized)
    return [Claim(t, v, words) for t, v, words in zip(texts, vectors, tokens, strict=True)]


def role_features(unit):
    return np.r_[reasoning.role_features(unit)[:-1], np.asarray(unit.oral) * 0.52, 1.0]


def conflict(previous, current):
    if reasoning.conflict(previous, current):
        return True
    # New conditions and extra clauses are directional. A short recap can
    # omit them, but the reverse link would suppress new information.
    return (
        (current.expansion and not previous.expansion and len(current.key) > len(previous.key))
        or (current.conditional and not previous.conditional)
        or (
            current.new_detail
            and not previous.new_detail
            and len(current.key) > len(previous.key) + 4
        )
        or (bool(current.numbers) and not previous.numbers and bool(current.measures))
    )


def _coverage(a, b):
    # Each incoming token chooses its closest contextual match. The reverse
    # direction has different meaning: a summary may legitimately omit detail.
    sims = np.einsum("ik,jk->ij", a.tokens, b.tokens)
    left = sims.max(axis=1)
    right = sims.max(axis=0)
    weakest = min(len(left), max(1, len(left) // 4))
    lower = np.partition(left, weakest - 1)[:weakest]
    return [
        8 * (float(left.mean()) - 0.65),
        6 * (float(lower.mean()) - 0.5),
        3 * (float(left.min()) - 0.45),
        5 * (float(right.mean()) - 0.65),
        3 * float((left >= 0.8).mean()),
        3 * float((left < 0.55).mean()),
    ]


def pair_features(a, b, role_a, role_b, sim=None, *, coverage=None):
    x = reasoning.pair_features(a, b, role_a, role_b, sim)
    return np.r_[
        x[:-1],
        _coverage(a, b) if coverage is None else coverage,
        a.new_detail and not b.new_detail,
        a.restate,
        a.expansion and not b.expansion,
        bool(a.numbers) and not b.numbers,
        bool(a.periods) and not b.periods,
        min(len(a.key), 64) / 25,
        min(len(set(a.content) - set(b.content)), 24) / 5,
        len(a.content) >= 4 and a.content in b.content,
        len(a.content) >= 4 and set(a.content) <= set(b.content),
        a.ask != b.ask,
        a.fragments >= 1 and b.fragments >= 1,
        a.fragments >= 2,
        (len(a.key) >= 18 or len(b.key) >= 18) * (x[0] - 1.0),
        x[0] * max(0, 1 - len(a.key) / 12),
        len(a.chars - b.chars) / max(len(a.chars), 1),
        1.0,
    ]


def conversation_features(a, b, distance, sim, *, coverage=None):
    # All features are available when the incoming clause arrives. Do not
    # require the role classifier to agree on a tentative oral paraphrase.
    ca, cb = set(a.content), set(b.content)
    size = len(a.content)
    return np.asarray(
        [
            8 * (sim - 0.7),
            2 * len(ca & cb) / max(len(ca), 1),
            2 * len(a.bigrams & b.bigrams) / max(len(a.bigrams), 1),
            min(len(ca - cb), 18) / 8,
            min(len(cb - ca), 18) / 8,
            min(len(a.bigrams & b.bigrams), 8) / 3,
            min(len(a.key), 36) / 18,
            min(len(b.key), 36) / 18,
            min(size / max(len(b.content), 1), 2),
            size >= 4 and a.content in b.content,
            a.confirm or a.restate,
            a.tail,
            a.new_detail,
            a.expansion,
            bool(a.numbers) and not b.numbers,
            bool(a.numbers) and a.numbers == b.numbers,
            a.parts and not b.parts,
            a.ask != b.ask,
            min(distance, 16) / 5,
            1 / distance,
            *(_coverage(a, b) if coverage is None else coverage),
            1.0,
        ],
        dtype=float,
    )


def _select(current, role, history, weights):
    anchor = reasoning.short_recap(current, history)
    candidates = []
    for offset, (idx, prior, prior_role) in enumerate(history):
        if prior_role == "other":
            continue
        similarity = float(current.vector @ prior.vector)
        exact = current.key and current.key == prior.key
        if not exact and similarity < 0.55:
            continue
        root = prior.original or prior
        if conflict(prior, current) or (root is not prior and conflict(root, current)):
            continue
        if role == "other" and not current.tail and prior_role != "proposal":
            continue
        if exact:
            return idx, prior_role, root, "exact"
        if prior is anchor and similarity >= 0.65:
            return idx, prior_role, root, "recap"
        coverage = _coverage(current, prior)
        x = pair_features(current, prior, role, prior_role, similarity, coverage=coverage)
        score = float(x @ weights.pairs)
        # Long oral statements and explicit confirmations behave differently
        # from terse standalone facts. Use the meeting-only head for these.
        if max(len(current.key), len(prior.key)) >= 26 or current.confirm or current.tail:
            x = conversation_features(
                current, prior, len(history) - offset, similarity, coverage=coverage
            )
            public_score = float(x @ weights.conversation)
            score = 0.15 * score + 0.85 * public_score
        if root is not prior and float(current.vector @ root.vector) < 0.55:
            continue
        candidates.append((score, idx, prior_role, root))
    candidates.sort(key=lambda c: -c[0])
    if weights.entailment:
        candidates = _verify(current, candidates)
    for score, idx, prior_role, root in candidates:
        if score > 0:
            return idx, prior_role, root, "semantic"
    return None, role, None, None


def _verify(current, candidates):
    from .entailment import probability

    # Bound CPU time per clause, even for long, topically similar discussions.
    refined = []
    checked = set()
    for score, idx, role, root in candidates:
        if score < -3.0 or len(checked) == 3:
            break
        if idx in checked:
            continue
        checked.add(idx)
        if score > 1.5 and max(len(root.key), len(current.key)) <= 20:
            return [(score, idx, role, root)]
        p = probability(root.text, current.text)
        if (score > 0 and p >= 0.08) or p >= 0.75:
            refined.append((p, idx, role, root))
    return sorted(refined, key=lambda c: -c[0])


def predict(units, weights, history, start=0, *, speaker=None):
    predictions = []
    for i, unit in enumerate(units, start):
        unit.speaker = speaker
        role = value.ROLES[int(np.argmax(role_features(unit) @ weights.roles))]
        match, method, unit.original = None, None, None
        if role != "other" or unit.request or unit.tail:
            match, role, unit.original, method = _select(unit, role, history, weights)
        history.append((i if match is None else match, unit, role))
        item = {
            "id": i,
            "kind": value.KINDS[role],
            "role": role,
            "duplicate_of": match,
            "value_weight": value.VALUES[role] if match is None else 0.0,
        }
        if method:
            item["match_method"] = method
        predictions.append(item)
    return predictions
