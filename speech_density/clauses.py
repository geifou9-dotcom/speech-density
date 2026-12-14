"""Conservative clause boundaries for punctuation-poor ASR, with original wording."""

import re

_LIMIT = 128
_SENTENCE = re.compile(r"""(?:[。！？!?；;\r\n]+|\.+(?=\s|$|[\u4e00-\u9fff]))[”’"」』]*""")
_TIME = r"(?:[今昨明前后]天|[上本这下]个?(?:周|月|季度)|[今去明]年|上午|下午|晚上)"
_MONTH = r"(?:1[0-2]|[1-9]|十[一二]?|[一二三四五六七八九])月份?"
_MARKER = (
    r"换句话说|换言之|也就是说|换个说法|我的意思是|简单来说|说白了|另一方面|"
    r"除此之外|接下来|然后|同时|但是|但(?!凡)|而且|并且|然而|此外|另外|不过(?!去|来)|"
    r"其次|最后(?!一)|相反|还有(?!吗|什么|没)|其中|集中在|还剩|剩余(?=[零一二两三四五六七八九十\d])|"
    r"\b(?:in other words|that is to say|and|but|while|then|however)\b"
)
_BOUNDARY = re.compile(
    rf"(?P<comma>，|,(?!\d{{3}}(?:\D|$)))|(?P<marker>{_MARKER})|"
    rf"(?P<compare>(?:比|较)(?:{_TIME}|{_MONTH})|同比|环比)|(?P<time>{_TIME}|{_MONTH})|"
    r"(?P<stance>我(?:们)?(?:建议|认为|觉得|不赞成|希望)|[一二三四五]是)",
    re.IGNORECASE,
)
# Unpunctuated switches between completed events and a new subject's status.
_STATUS = re.compile(
    r"(?:结束|完成|上线|通过|取消|启动|生效|发出|送达|提交|恢复|关闭)了?"
    r"(?=[\u4e00-\u9fff]{1,5}(?:已经|尚未|还没|仍未|正在|没有|将于|预计))"
)
_REPEATED = re.compile(r"([\u4e00-\u9fff]{3,40}?)(?:\1)+[。！!]*")
_DIGITS = "零〇一二两三四五六七八九十百千万亿"
_NUMBER = re.compile(
    rf"(?:百分之|千分之)?(?:\d+(?:,\d{{3}})*(?:\.\d+)?[万亿]?|[{_DIGITS}]+(?:点[{_DIGITS}]+)?)"
    r"(?:[%％]|个百分点|美元|元|人次|人|户|倍|成|项|台|件|份|吨|单|次|家|天|小时|分钟|秒|笔)?"
)
# A date, range, fraction or classifier often introduces a noun, not a new assertion.
_CONTINUATION = re.compile(
    r"到|至|前|后|内|的|以上|以下|左右|里|中|多|年|月(?!活)|日(?!活)|号|点|"
    r"个|位|名|和|与|或|分之|至于|余|倍|比|起|以来|之间"
)
# Time/place frames and reporting verbs need their complements. Keep conditions
# and reasons attached, so one proposal with its motivation is scored once.
_DEPENDENT = re.compile(
    rf"(?:{_MARKER}|我(?:们)?(?:认为|觉得|建议)|"
    rf"(?:{_TIME}|[\d{_DIGITS}]+(?:月份?|[年日号点分时]))+(?:前|后|之前|之后)?|"
    r"(?:如果|假如|因为|由于|虽然|只有|为了|要想|只要|除非|想让|想把|在|根据|按照|按|为免|为避免|为防止|考虑到|鉴于)[^，,]{1,30}|"
    r"(?:I|we) (?:think|suggest|believe)|(?:if|because|although|when) [^,]+)",
    re.IGNORECASE,
)
_REASON = re.compile(
    r"(?:这是)?因为|由于|原因是|所以|因此|以便|从而|才能|否则|以免|免得|以防|不然|为了|为的是|好让|毕竟|考虑到|省得|"
    r"(?:because|since|so that|therefore)\b",
    re.IGNORECASE,
)


def _boundaries(text):
    """Consider successive quantities only when they have separate subjects."""
    cuts = {}
    previous = None
    for match in _NUMBER.finditer(text):
        if previous:
            start, end = previous.span()
            gap = text[end : match.start()].strip()
            if (
                1 < len(gap) <= 10
                and gap.isalpha()
                and not _CONTINUATION.match(gap)
                and not _BOUNDARY.search(gap.replace("同比", "").replace("环比", ""))
                and previous[0] not in {"一", "两"}
            ):
                cuts[end] = ("quantity", start)
        previous = match
    for match in _STATUS.finditer(text):
        cuts[match.end()] = ("status", None)
    for match in _BOUNDARY.finditer(text):
        cuts[match.start()] = (match.lastgroup, match.end())
    return sorted(cuts.items())


def _split_sentence(text):
    start = 0
    for pos, (kind, other) in _boundaries(text):
        left = text[start:pos].strip()
        next_start = other if kind == "comma" else pos
        right = text[next_start : next_start + _LIMIT].lstrip()
        if not left or not right or _DEPENDENT.fullmatch(left) or _REASON.match(right):
            continue
        if left.endswith(("的话", "所以", "因此", "因而", "从而")):
            continue
        if kind != "comma" and (len(left) < 3 or left.endswith(("，", ","))):
            continue
        if kind == "quantity":
            if _REASON.search(left):
                continue
            subject = text[start:other].strip()
            if len(subject) < 2 or subject.endswith(
                ("从", "由", "比", "第", "介于", "周", "星期", "每")
            ):
                continue
        if kind == "time":
            if re.search(r"[昨今明前后]天$", left) and re.match("上午|下午|晚上", right):
                continue
            if re.search(r"(?:周|星期|礼拜)[一二三四五六日天末]$", left):
                continue
            if len(left) < 5 or left.endswith(
                ("在", "从", "至", "到", "于", "是", "比", "定", "年", "和", "与")
            ):
                continue
            if not (re.search(_TIME, left) or _NUMBER.search(left) or left.endswith("了")):
                continue
        if kind == "compare" and not _NUMBER.search(left):
            continue
        if kind == "marker":
            if right.startswith("还有") and not (_NUMBER.search(left) or left.endswith("了")):
                continue
            if left.endswith(("不", "没", "并非")):
                continue
            if sum(c.isalnum() for c in text[other : other + 8]) < 2:
                continue
            if right.isascii() and (len(left.split()) < 2 or len(right.split()) < 3):
                continue
        yield left
        start = next_start
    yield text[start:].strip()


def split_units(text: str) -> list[str]:
    """Return contiguous source spans, preserving question marks and negation."""
    units = []
    start = 0
    for end in [m.end() for m in _SENTENCE.finditer(text)] + [len(text)]:
        for span in _split_sentence(text[start:end]):
            repeated = _REPEATED.fullmatch(span)
            if repeated:
                width = len(repeated[1])
                while len(span) >= 2 * width:
                    units.append(span[:width])
                    span = span[width:]
            # Bound occasional long runs with no reliable syntactic boundaries.
            while len(span) > _LIMIT:
                cut = span.rfind(" ", _LIMIT // 2, _LIMIT)
                cut = _LIMIT if cut < 0 else cut
                if any(ch.isalnum() for ch in span[:cut]):
                    units.append(span[:cut])
                span = span[cut:].lstrip()
            if any(ch.isalnum() for ch in span):
                units.append(span)
        start = end
    return units
