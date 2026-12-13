"""Features shared by the trainable utterance and paraphrase classifiers."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

KINDS = ("fact", "opinion", "other")
WINDOW = 128

# Normalize discourse markers before embedding. Always show the original text to users.
_REPHRASE = re.compile(
    r"^(?:换句话说|换个说法|换言之|也就是说|也就是|说白了|简而言之|简单来说|总而言之|"
    r"我的意思是|意思就是|in other words\b|that is to say\b)[\s,，。:：]*",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+")
_DIGITS = dict(zip("零〇一二两三四五六七八九", "001223456789"))
_SCALES = dict(zip("十百千万亿", (10, 100, 1000, 10000, 100000000)))
_NEG = re.compile(
    r"没有|并非|尚未|未能|不再|不[是会用要能足应再需支持赞同推荐建议通过]|未[完通到交发开达收上解启]|没[有能完达交收开从]|\b(?:not|never|no|without)\b|n't\b",
    re.IGNORECASE,
)
_TIME = re.compile(
    r"[昨今明前后]天|[昨今明][早晚]|[上这本下](?:周|月|季度|个月|个季度)|[去今明]年|"
    r"[早上中下晚]午|晚上|早上|凌晨|本月|去年|\b(?:today|tomorrow|yesterday)\b"
)
_UP = re.compile("上涨|增[长加]|升[高至到]|提高|上升|翻倍|涨[了到]|上调|扩大")
_DOWN = re.compile("下[降调跌]|减[少半]|降低|缩短|跌[了到]|减少|缩减|降[了至到]|削减")
_CUES = (
    r"建议|最好|应该|应当|不妨|不如|要不|优先|值得|尽量|务必|可以考虑|应(?!用|聘|付|该|当|答|对|急)|我会选|更合适|更划算|试试看|\b(?:should|recommend|suggest)\b",
    r"我[看想]|觉得|认为|担心|倾向|希望|主张|同意|支持|反对|比如|prefer|i think",
    r"因为|由于|否则|导致|所以|以免|这样[能可]|才能|为了|考虑到|原因|毕竟|because",
    r"^请|咱们|试试|先.{1,25}再|让.{1,12}来|改[为成]|吧[。！!]*$|let's",
    r"[?？]|[吗么呢嘛][。！？!]*$|怎么|为什么|什么|多少|哪[里个些]|是不是|有没有|能否|谁|如何|what|how",
    r"已经|共有|共计|达到|完成|上周|收到|目前|统计|已[经有在于]|发现|昨天|实际|我(?:会(?!选)|负责|来)|截至|今天|明天|\b(?:was|were|has|had)\b",
    r"\d|[二两三四五六七八九十百千万亿]",
    r"^(好的?|嗯+|啊+|行|是的?|谢谢|没问题|挺好|不错|确实|明白|对[的对]?|知道了|收到|ok|great|yes)[。！!]*$",
)
_CUES = tuple(re.compile(s, re.IGNORECASE) for s in _CUES)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return _REPHRASE.sub("", text).strip() or text


def _numeric(match: re.Match) -> str:
    word = match[0]
    if word[0].isdecimal():
        return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in word)
    if not any(c in _SCALES for c in word):
        return "".join(_DIGITS[c] for c in word)
    total = section = digit = 0
    for c in word:
        if c in _DIGITS:
            digit = int(_DIGITS[c])
            continue
        scale = _SCALES[c]
        if scale < 10000:
            section += (digit or 1) * scale
        else:
            total += (section + digit or 1) * scale
            section = 0
        digit = 0
    return str(total + section + digit)


def features(text: str, vector: np.ndarray) -> np.ndarray:
    """A short list of linguistic cues supplements the frozen sentence vector."""
    signals = [bool(cue.search(text)) for cue in _CUES]
    return np.r_[vector, np.array(signals) * 0.34, min(len(text), 30) / 75]


@dataclass
class Unit:
    text: str
    vector: np.ndarray

    def __post_init__(self):
        self.key = re.sub(r"[^\w%+-]|_", "", re.sub(r"(?<=\d)\.(?=\d)", "小数点", self.text))
        self.chars = set(self.key)
        normalized = self.text.replace("半个月", "十五天").replace("这个季度", "本季度")
        normalized = re.sub(
            r"([一二两三四五六七八九])成(?![为本])", lambda m: "%" + _DIGITS[m[1]] + "0", normalized
        )
        normalized = (
            normalized.replace("这季度", "本季度").replace("星期", "周").replace("礼拜", "周")
        )
        normalized = re.sub(r"每一百(?:单|件|人|个)(?:里|中)?(?:就)?有", "%", normalized)
        normalized = (
            normalized.replace("百分之", "%").replace("千分之", "‰").replace("这周", "本周")
        )
        normalized = re.sub(r"([昨今明])早", r"\1天上午", normalized)
        normalized = re.sub(r"([昨今明])晚", r"\1天晚上", normalized)
        normalized = re.sub(r"(?<=周)[日天]", "七", normalized)
        self.numbers = tuple(
            _numeric(m)
            for m in _NUMBER.finditer(normalized)
            if not (m[0] == "两" and normalized[m.end() :].startswith(("边", "者", "侧")))
            and (
                m[0] != "一"
                or re.match(r"[天元件人个台分秒次时点单]", normalized[m.end() :])
                or (m.start() and normalized[m.start() - 1] in "周%‰")
            )
        )
        self.measures = set(
            re.findall(
                r"(?<=[零〇一二两三四五六七八九十百千万亿\d])(?:毫秒|分钟|小时|秒|天|元|人|单|家|件|台|个订单|公里|米|公斤|吨)",
                normalized.replace("个订单", "单"),
            )
        )
        self.range = bool(re.search(r"(?:从|由).+(?:到|至|变成|调整为)", normalized))
        entity = re.match(
            r"^([a-z0-9\u4e00-\u9fff]{1,5}?)(门店|分店|分公司|厂区|校区|支行|车间|小组|店|组)",
            normalized,
        )
        self.entity = entity.groups() if entity else None
        self.neg = bool(_NEG.search(self.text))
        self.periods = set(_TIME.findall(normalized))
        self.slot = self.periods.intersection({"上午", "下午", "早上", "晚上", "中午", "凌晨"})
        self.periods -= self.slot
        self.trend = int(bool(_UP.search(self.text))) - int(bool(_DOWN.search(self.text)))
        self.proposal = bool(_CUES[0].search(self.text))
        self.percentage = set(normalized) & {"%", "‰"}
        self.negative_value = bool(re.search(r"(?:-|负)\s*[\d一二三四五六七八九十]", normalized))
        source = re.match(r"^([\w]{1,6}?)(?:说|表示|称|提到|报告|指出)", normalized)
        self.source = source[1] if source else None
        self.completed = bool(re.search(r"已[经于在]|完成了|实现了|正式上线", normalized))


def incompatible(a: Unit, b: Unit) -> bool:
    """Embedding similarity alone often merges opposing claims and changed amounts."""
    return bool(
        (a.numbers and b.numbers and sorted(a.numbers) != sorted(b.numbers))
        or (a.measures and b.measures and a.measures.isdisjoint(b.measures))
        or (a.range and b.range and a.numbers != b.numbers)
        or (a.entity and b.entity and a.entity[1] == b.entity[1] and a.entity[0] != b.entity[0])
        or (a.numbers and b.numbers and a.percentage != b.percentage)
        or (a.source and b.source and a.source != b.source)
        or (a.completed and not a.proposal and b.proposal)
        or (a.proposal and b.completed and not b.proposal)
        or a.negative_value != b.negative_value
        or a.neg != b.neg
        or (a.slot and b.slot and a.slot.isdisjoint(b.slot))
        or a.trend * b.trend < 0
        or (a.periods and b.periods and a.periods.isdisjoint(b.periods))
    )


def pair_features(a: Unit, b: Unit) -> np.ndarray:
    cosine = float(a.vector @ b.vector)
    overlap = len(a.chars & b.chars) / max(len(a.chars | b.chars), 1)
    size = min(len(a.key), len(b.key)) / max(len(a.key), len(b.key), 1)
    return np.array(
        [
            (cosine - 0.65) * 6,
            overlap * 2,
            size,
            int(a.proposal != b.proposal),
            int(bool(a.numbers) != bool(b.numbers)),
            int(bool(a.numbers) and a.numbers == b.numbers),
            int(incompatible(a, b)),
        ]
    )


def duplicate_of(current: Unit, history, coefficients: np.ndarray) -> int | None:
    """Resolve to the first occurrence via the best matching previous utterance."""
    winner = None
    best = 0.0
    for index, previous in history:
        if incompatible(current, previous):
            continue
        if current.key and current.key == previous.key:
            return index
        values = pair_features(current, previous)
        if values[0] < 0:  # conservative lower bound on sentence cosine
            continue
        logit = float(values @ coefficients[:-1] + coefficients[-1])
        if logit > best:
            winner, best = index, logit
    return winner
