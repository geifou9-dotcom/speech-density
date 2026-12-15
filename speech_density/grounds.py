"""Local attribution of Chinese meeting arguments, preserving transcript spans.

An observation describes what somebody reports seeing, not a verified fact.
Keep the v0.5 cue vocabulary shared, but use v0.6's own search and ranking.
"""

from __future__ import annotations

import re

from . import support as cues

_TRIM = cues._TRIM
# Many ASR units begin with "嗯，那我觉得…" or a conjunction left by the splitter.
_PREFIX = re.compile(
    r"^(?:(?:嗯+|呃+|啊+|好[的吧]?(?=[，, ])|对[的啊]?(?=[，, ])|是的|然后|那么|其实|不过|但是|"
    r"还有|另外|就是说|哦+|我们?(?:是)?想说|谢谢[^，,]{0,8}(?=[，,]))[，,\s]*)+"
)
_EXAMPLE = re.compile(
    r"比如(?:说|像)?|例如|举(?:一?个|个实际的)?例(?:子|来说)?|譬如(?:说)?|"
    r"(?:就)?(?:以|拿)[^，,]{2,25}?(?:为例|来说好了|举例)"
)
_REASON = re.compile(
    rf"{_EXAMPLE.pattern}|主要是因为|{cues._REASON.pattern}|考量到|基于(?!此)|既然|"
    r"(?<!原)因(?=[^，,]{3,24}[，,](?:我们?|建议|应该|最好|请))|主要(?:是|考虑)|一个原因|理由(?:就是|在于)|症结(?:是|在于)"
)
_PURPOSE = re.compile(
    rf"{cues._PURPOSE.pattern}|为(?:了)?(?:确保|防范|减少|保障|方便|让)|"
    r"要不然|要不(?=就会)|不然的话|以利|这样(?:一来)?(?:才|就)?(?:能够?|可以|不会)|"
    r"(?:这样|如此)(?:做)?的好处是"
)
_THUS = re.compile(
    rf"{cues._CONCLUSION.pattern}|故(?=我们?|请|要|应)|这(?:个)?(?:就)?代表|"
    r"这(?:样|么)(?:一来|看来)|看样子|这(?:个)?就?是.{1,30}?的原因"
)
_STANCE = re.compile(
    rf"{cues._STANCE.pattern}|我(?:们)?(?:倒|更|是|会)?(?:猜|看(?!到|过|见)|想说|"
    r"建议|判断|估计|主张|觉得|认为|倾向|提议|怀疑|想要|推荐)|"
    r"恐怕|估计|似乎|多半|八成|大概|看起来|看来|难说|比较好|才对|可能比|显然|算[快慢]|还是.{1,12}吧|"
    r"最好|还是要|要不(?!然)|干脆|记得|不要|先别|^别|请(?:大家|你|把)|"
    r"没有必要|没必要|值得|有没有可能|不应该|应当|不太可能|希望|优先|合理|必须|先把|认为|麻烦.{1,8}来"
)
# Include spoken negatives of capabilities ("没法") but exclude denial of the
# relation itself ("并不能证明", "并非因为").
_DENIAL = re.compile(
    r"(?:不|未|没|并非|并不是|不代表|无从|难以|无法|不足以|不能|"
    r"不太(?:能|相信)|不(?:是|足|可能|一定|认为|觉得)|未必|不会|没有|并无)"
    r"(?:是|说|能|可以|足以|会|完全|都|就|直接|主要|真的是|由)?"
    r"(?:因为|由于|为了|导致|造成|引起|证明|说明|表明|意味着|代表|反映|基于|源于|归因于)"
    r"|(?:并非|不是|未必是|不(?:是|认为|觉得|太相信)).{0,36}(?:有关|导致的|造成的|引起的|的缘故)"
)
_EMPTY = re.compile(
    r"^(?:(?:我(?:们)?(?:也)?(?:认为|觉得|感觉)|大家都(?:觉得|认为)|这个|就是|应该|都)?"
    r"(?:对+|是[的啊]?|确实|没错|有道理|好[的啊吧]?|不错|很?好|我也同意|没问题|"
    r"这样(?:子)?|那个|一样的|不知道|不清楚|是这样(?:子)?|没什么|不一定|可以|没有|"
    r"应该的|收到|明白了?|是这样说|同意|了解|[嗯啊哦呃…⋯\s]+)|"
    r"我们?|以上|没错|说得对|好的好的|也可以|完全同意|是的是的|我也这么想|我也这么觉得|没意见|大家都知道|大家都这么说|众所周知|你好|数据(?:显示)?|这说明|我认为|我觉得|我猜|我怀疑|我想|要说.{1,6}|这足以|原来是这样)$"
)
_QUESTION = re.compile(
    r"[?？]|(?:吗|呢|了没|好不好|对不对)$|^(?:请问|为什么|是否|能否|"
    r"是不是|有没有|能不能|可不可以|谁|怎么|什么|会不会|要不要)"
)
_INVALID = re.compile(
    r"谢谢|不好意思|辛苦了|抱歉|请问|大家好|换句话说|换言之|也就是说|"
    r"没(?:有)?(?:任何)?(?:依据|证据|数据)|不清楚原因|原因不明|众所周知|^说白了"
)
# A measurement has to describe an observation. Counts used as specifications,
# numbered agenda items and scheduled times are particularly common in meetings.
_FORECAST = re.compile(
    rf"{cues._FORECAST.pattern}|将于|明年|下个月|希望|争取|预算要|准备(?:把|做|测)|"
    r"我(?:们)?(?:会|负责|答应)|(?:请|麻烦)(?:大家|把|安排)|假设|要安排|要达到|控制在"
)
_REPORT = re.compile(
    r"(?:录[音像]|影片|照片|画面|账单|日志|记录|表格|清单|图录|图|报告|资料|回执|"
    r"表|附件|文件|监控|截[图屏]|文章|合约|简报|网页|统计|调查|数据)"
    r"(?:上|里|中|内|的结果|可以看|有写|写着|发现|指出|出来|来看)|"
    r"(?:根据|依据|按照|查了|看了|对了|从).{0,16}(?:统计|调查|数据|记录|资料|报告)|"
    r"(?:反馈|反映|投诉|访谈|问卷|实测|抽样|调研|查证|亲自|实际操作|实务上|经验上)|"
    r"(?:我们?|我刚|现场|当时|大家)(?:在.{0,12})?(?:有|都|也|曾经|刚才|刚刚|刚)?"
    r"(?:听到|看到|发现|翻到|查到|对了|看见|试过|测过|确认过)|"
    r"眼前|亲身|有写到|看.{0,10}报表|[0-9一二三四五六七八九十]日(?:有|已|就|函)|之前有|过去有|写明|上面写|个人的?.{0,14}经验|实证|你看.{1,18}就是|我看.{2,24}(?:都快|已经|还在|全是)"
)
_PAST = re.compile(
    r"(?:昨天|上次|刚才|之前|当时|上个月|去年|前天|今天早上|昨晚).{0,38}(?:了|过|没|被|是)"
)
_RESULT = re.compile(
    r"只有|超过|[涨降少增短多高低超减]了|有[零一二三四五六七八九十百千万两多来个0-9]{1,8}(?:人|名|位|单|家)|"
    r"一共|合计|就有|占了|占比|收到|已经|总共|每[天月年]|剩下|大约|"
    r"(?:现在|目前|最近|实际|截至|共有|平均|累计|连续|达到|当天|计有|有近)"
)
_LIMIT = re.compile(
    r"难以|很难|不好|容易|没办法|没有办法|不能|无法|不足|不够|不适合|不方便|"
    r"来不及|太[多高低少大深小短长慢快难贵]|会影响|有问题|反而|不一样|"
    r"不清楚|未必|要花|总得|还得|还要|还需要|得先|怕|担心|麻烦|风险|"
    r"别把|不符合|做不到|受限|没时间|不通|缺少|有限|没有时间|比较[难慢贵]|"
    r"会让|就(?:会|能|可以|要|让)|才(?:有办法|能|会|让|可能)|可能会|万一|敏感|不可能|无法|需要|必须|要看|迫使|没有.{1,12}(?:机会|方法|通过)|不需要"
)
_CONNECT = re.compile(
    r"^(?:这样(?:子|一来)?|这样的话|才(?:有办法|能|会)|就(?:可以|会|能)|"
    r"等于|也才|反而|之后还|后面还|否则|要不然|免得|好让|不然|万一|省得|就让|就能|以利|才可能)"
)


_GENERIC = frozenset(
    [
        "这样",
        "现在",
        "人家",
        "那个",
        "个人",
        "上面",
        "这个",
        "那边",
        "没有",
        "这里",
        "这边",
        "自己",
        "部分",
        "好的",
        "都是",
        "就是",
        "时候",
        "所以",
        "其实",
        "的话",
        "觉得",
        "也是",
        "非常",
        "一些",
        "应该",
        "事情",
        "一个",
        "可能",
        "还是",
        "真的",
        "其他",
        "你们",
        "刚刚",
        "比较",
        "可以",
        "我们",
        "也是",
        "机会",
        "麻烦",
        "很好",
        "很多",
        "大家",
        "希望",
    ]
)


def _concrete(span):
    if (
        _FORECAST.search(span)
        or cues._CONDITIONAL.search(span)
        or re.search(
            r"之前就|将要|预计|以后|保证|如果|只要|才可以|会有|希望|将会|只剩下?第|^并不是", span
        )
    ):
        return False
    if (
        _REPORT.search(span)
        or _PAST.search(span)
        or cues._OBSERVATION.search(span)
        or cues._EVENT.search(span)
        or cues._DEMONSTRATION.search(span)
    ):
        return True
    if _RESULT.search(span) and re.search(r"(?:\d|[二两三四五六七八九十百千万亿])", span):
        return True
    return cues._measured(span) and not re.search(
        r"第[一二三四五六七八九十\d]|每[批组班份]|需要|得花|要花|应该|要有|要做|得有|一[个起台项件次]|[两二]个|就好",
        span,
    )


def _empty(text):
    """Finding a report is not reporting its contents."""
    body = _PREFIX.sub("", text.strip(_TRIM))
    return (
        not body
        or _EMPTY.fullmatch(body)
        or re.fullmatch(
            r"(?:我们?)?(?:刚|刚才|刚刚|已经|刚刚才)?(?:翻到|查到|查了|发现|看到|找到|看了|核对了)"
            r"(?:那份|一份|这个|一下)?(?:记录|数据|文件|材料|报告|资料|报表|结果|明细)了?",
            body,
        )
    )


def _link(item, span, method="explicit", *, example=False, purpose=False):
    quote = span.strip(_TRIM)
    if (
        len(quote) < 2
        or _QUESTION.search(quote)
        or _INVALID.search(quote)
        or _empty(quote)
        or cues._conflict(item["text"].replace(quote, "", 1), quote)
        or _DENIAL.search(quote)
        or item["text"].count(quote) != 1
    ):
        return None
    if example and (
        _FORECAST.search(quote)
        or re.match(r"可以|先试|建议|要不要|如果", quote)
        or "你再去" in quote
    ):
        return None
    evidence = not purpose and (example or _concrete(quote))
    return {
        "type": "evidence" if evidence else "reason",
        "source_id": item["id"],
        "quote": quote,
        "method": method,
    }


def _inline(item, text):
    """Resolve explicit grounds first, then try clauses separated by a pause."""
    reason = _REASON.search(text)
    # A turn can begin with a connective carried over from the previous
    # sentence before supplying its own grounds and conclusion.
    for conclusion in _THUS.finditer(text):
        start = reason.end() if reason and reason.end() <= conclusion.start() else 0
        if conclusion.start() <= start:
            continue
        if link := _link(item, text[start : conclusion.start()]):
            return link
    purpose = _PURPOSE.search(text)
    if purpose:
        before, rest = text[: purpose.start()], text[purpose.end() :]
        split = cues._BREAK.search(rest) or _STANCE.search(rest)
        if len(before.strip(_TRIM)) < 3:
            if split:
                return _link(item, rest[: split.start()], purpose=True)
        else:
            return _link(item, rest, purpose=True)
    if reason:
        left = text[: reason.start()].strip(_TRIM)
        rest = text[reason.end() :].strip(_TRIM)
        example = bool(_EXAMPLE.fullmatch(reason[0]))
        if len(left) >= 3 and not re.fullmatch(
            r"(?:我们?|其[实中]|那|目前)?(?:主要|就|也|还)?是?", left
        ):
            return _link(item, rest, example=example)
        # "因为 X，我觉得 Y". An initial "因为" can instead refer back
        # to the previous unit, so require a distinct conclusion here.
        for split in cues._BREAK.finditer(rest):
            right = rest[split.end() :]
            if (
                _STANCE.search(right)
                or _LIMIT.search(right)
                or _CONNECT.match(right)
                or re.search(
                    r"可以|可能|应该|要|还是|已经|这个|这样|我们|其实|这是|就|就会|也会|建议|必须",
                    right,
                )
            ):
                return _link(item, rest[: split.start()], example=example)
        if split := _STANCE.search(rest):
            return _link(item, rest[: split.start()], example=example)
        return None
    if match := cues._REVERSE.search(text):
        return _link(item, match[1])
    if match := cues._ATTRIBUTION.search(text):
        return _link(item, match[1])
    if match := cues._EXPLANATION.search(text):
        return _link(item, match[1])
    if (
        not _THUS.search(text)
        and (match := cues._CAUSE.search(text))
        and not re.search(r"(?:请|来|再|跟大家|去|向大家|想|要)$", text[: match.start()])
    ):
        return _link(item, text[: match.start()])
    if match := re.search(r"[，,](万一.+(?:能|可以|有办法).+)$", text):
        return _link(item, match[1], "inferred", purpose=True)
    if shown := re.search(r"[，,](?:你们?|大家)看[，,]?(.{6,})", text):
        return _link(item, shown[1], "observation", example=True)
    if cues._CONDITIONAL.search(text) and not re.search(
        r"有效|可以减少|就(?:会|可以)|才有办法|能够|也许|或许|助益|所以|反而|避免|没有方法", text
    ):
        return None
    candidate = None
    for split in cues._BREAK.finditer(text):
        a, b = text[: split.start()], text[split.end() :]
        if min(len(a), len(b)) < 3:
            continue
        if cues._conflict(a, b):
            continue
        if (
            _CONNECT.match(b)
            or (_STANCE.search(a) and _LIMIT.search(b) and not b.startswith("需要"))
            or re.search(
                r"^(?:如何让|每.{1,5}都会|.{1,5}不可能|没有.{2,8}就不能|我们比较|怎么让)", b
            )
            or re.search(
                r"^(?:可以|就|也会|会)(?:有效|增加|减少|降低|提高|方便|避免|加强|让|有助|变成)", b
            )
        ):
            candidate = _link(item, b, "inferred", purpose=bool(_CONNECT.match(b)))
        elif (
            (_LIMIT.search(a) and _STANCE.search(b))
            or (re.search(r"太|过于", a) and _LIMIT.search(b))
            or re.search(
                r"才(?:能|让|会)|反而|就(?:能|会|可以)|未必是|这个?合理|这(?:个)?必须|迫使", b
            )
            or (
                len(a) >= 9
                and not re.search(r"也请|我们会|我希望|来汇整|^请", a)
                and re.match(
                    r"(?:我们?|这(?:个|边|部分)|本[项案])?(?:也|都)?(?:建议|应该|希望|必须|要看)", b
                )
            )
            or (re.search(r"如果|的话", a) and re.search(r"有效|可以|能够|助益|或许|可能|避免", b))
            or re.search(
                r"^(?:也许|这(?:个)?(?:就)?是.{1,15}的结果|这(?:个)?就叫|应该可以|才有可能)", b
            )
        ):
            candidate = _link(item, a, "inferred")
        for side, claim in [(b, a), (a, b)]:
            if (
                _concrete(side)
                and (not _STANCE.search(side) or _REPORT.search(side))
                and (_STANCE.search(claim) or _RESULT.search(side) or _REPORT.search(side))
                and not re.search(r"^(?:第.{1,4}(?:个|组|点)|我们?希望|本来)", side)
            ) and (link := _link(item, side, "observation")):
                return link
    return candidate


def _adjacent(item, other, following, distance, bridge):
    """Use a local relation, not the noisy role prediction, to qualify a source."""
    claim = _PREFIX.sub("", item["text"].strip(_TRIM))
    source = _PREFIX.sub("", other["text"].strip(_TRIM))
    if (
        other.get("duplicate_of") is not None
        or (other.get("reviewed") and other.get("role") == "other")
        or _empty(source)
        or _DENIAL.search(source)
        or _QUESTION.search(source)
        or _INVALID.search(source)
        or _THUS.match(source)
        or cues._conflict(claim, source)
    ):
        return None
    marker = _REASON.match(source)
    purpose = _PURPOSE.match(source)
    if following and (marker or purpose):
        if (
            _THUS.search(source)
            or (purpose and _STANCE.search(source))
            or (
                distance == 2
                and not bridge
                and not ((cues._topics(claim) & cues._topics(source)) - _GENERIC)
            )
        ):
            return None
        anchor = marker or purpose
        quote = source[anchor.end() :]
        link = _link(other, quote, example=bool(_EXAMPLE.match(source)), purpose=bool(purpose))
        return (5 - 2 * (distance - 1), link) if link else None
    if (
        _FORECAST.search(source)
        or (_STANCE.search(source) and not _REPORT.search(source))
        or cues._CONDITIONAL.search(source)
    ):
        return None
    show = cues._SHOW.match(source)
    anchor = marker or show
    span = source[anchor.end() :] if anchor else source
    topic = (cues._topics(claim) & cues._topics(span)) - _GENERIC
    observed = _concrete(span)
    if (
        not following
        and (
            _THUS.match(claim)
            or cues._INFERENCE.match(claim)
            or re.match(r"我(?:怀疑|猜|想|觉得)这(?:个)?就是", claim)
        )
        and (distance == 1 or bridge or topic)
    ):
        return 4, _link(other, span, "explicit" if _THUS.match(claim) else "inferred")
    if following and _CONNECT.match(source) and (distance == 1 or bridge or topic):
        return 3, _link(other, source, "inferred", purpose=True)
    if observed and (
        (topic and not _THUS.search(source))
        or (
            distance == 1
            and following
            and (
                show
                or _REPORT.search(span)
                or (re.search(r"从.{1,12}(?:表|记录|数据|资料)看", claim) and _PAST.search(span))
                or (cues._FIRSTHAND.match(span) and not span.startswith("现场"))
                or re.match(r"我.{0,16}(?:对过|比过|测过)", span)
                or cues._DEMONSTRATION.search(span)
            )
        )
    ):
        return 3, _link(other, span, "observation")
    if distance == 1 and topic and _LIMIT.search(span) and not re.search(r"请|麻烦", span):
        return 2, _link(other, span, "inferred")
    return None


def _neighbors(rows, turns, i, j, step):
    gap = 0
    bridge = False
    for distance in (1, 2):
        j += step
        if not 0 <= j < len(rows[i]):
            k = i + step
            if not 0 <= k < len(rows) or not rows[k]:
                return
            first, second = turns[min(i, k)], turns[max(i, k)]
            if first["speaker"] != second["speaker"]:
                return
            gap += max(0, second["start"] - first["end"])
            if gap > 10:
                return
            i = k
            j = 0 if step == 1 else len(rows[k]) - 1
        other = rows[i][j]
        if _QUESTION.search(other["text"]) or _DENIAL.search(other["text"]):
            return
        yield other, distance, bridge
        bridge = _empty(other["text"])


def _find(item, rows, turns, i, j):
    text = _PREFIX.sub("", item["text"].strip(_TRIM))
    text = re.sub(r"[，,](?:以上[，,]?)?(?:非常)?谢谢(?:大家)?$", "", text)
    if _DENIAL.search(text) or _INVALID.search(text) or _empty(text):
        return None
    if _QUESTION.search(text) and not (
        (_PURPOSE.match(text) or _THUS.search(text))
        and _STANCE.search(text)
        or (item.get("role") == "proposal" and re.search(r"是不是可以|是不是要|有没有可能", text))
    ):
        return None
    if link := _inline(item, text):
        return link
    best, rank = None, (0, 0)
    for step in (-1, 1):
        for other, distance, bridge in _neighbors(rows, turns, i, j, step):
            candidate = _adjacent(item, other, step == 1, distance, bridge)
            if candidate:
                strength, link = candidate
                if link and (strength, -distance) > rank:
                    best, rank = link, (strength, -distance)
    return best


def enrich(rows: list[list[dict]], turns: list[dict]) -> list[list[dict]]:
    """Recalculate links on copies, including after live appends and review."""
    result = [[item.copy() for item in row] for row in rows]
    for i, row in enumerate(result):
        for j, item in enumerate(row):
            item.pop("support", None)
            if item.get("role") in {"insight", "proposal"} and item.get("duplicate_of") is None:
                item["support"] = _find(item, rows, turns, i, j) or {
                    "type": "none",
                    "source_id": None,
                    "quote": "",
                }
    return result
