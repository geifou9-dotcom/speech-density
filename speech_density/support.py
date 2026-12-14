"""Trace explicit Chinese arguments back to short spans in the original transcript.

These links describe the speaker's stated grounds. They do not establish whether
a statement is true, or whether the evidence warrants the conclusion.
"""

from __future__ import annotations

import re

from .meaning import _NUMBER, _numeric

_TRIM = " \t\r\n，,。.!！；;：:"
_MAX_GAP = 10  # seconds between two consecutive turns
_BREAK = re.compile(r"[，：]|:(?!\d)|,(?!\d{3}(?:\D|$))")
_REASON = re.compile(
    r"(?:(?:这|我这么说|这么做)(?:主要)?是)?因为|由于|鉴于|考虑到|毕竟|"
    r"(?:主要|根本)?(?:理由|依据|原因|道理)(?:在于|就是|是|很简单|很清楚)|"
    r"源于|归因于|比如说?|例如|举个例子|举例来说"
)
_PURPOSE = re.compile(
    r"为了|为的是|目的(?:是|在于)|要想|为免|为避免|为防止|以便|好让|免得|以免|以防|省得|否则|(?<!要)不然"
)
_CONCLUSION = re.compile(
    r"(?<!之)所以|因此|因而|故而|基于此|为此|由此(?:可见|可知|看来)|可见|难怪|怪不得|"
    r"(?:我们?(?:认为|觉得))?这(?:就|也|足以|就能|恰好|至少|恰恰|已经)?"
    r"(?:说明|意味着|表明|反映出|证明)"
)
_INFERENCE = re.compile(
    r"看来|这么说来|(?:照|按)?(?:这么|这样|那样)(?:来)?看|从这(?:点|里|些).{0,6}看"
)
_CAUSE = re.compile(r"导致|造成|引起|使得|害得|说明了?|表明了?|反映出")
_REVERSE = re.compile(r"是(?:由)?(.+?)(?:导致|造成|引起)的$")
_ATTRIBUTION = re.compile(r"(?:跟|与|和)([^，,]{2,40}?)(?:有关(?:系)?|脱不了干系|分不开)$")
_EXPLANATION = re.compile(r"之所以.{2,36}?[，,](?:主要|就)?是(?:因为|由于)?(.+)")
_STANCE = re.compile(r"我(?:们)?(?:认为|觉得|判断|建议)|应该|最好|建议|不如|不妨|提议|先别")
_CONDITIONAL = re.compile(r"如果|假如|假设|(?<!主)要是(?!因为)|倘若|除非|万一")

# A direct observation can introduce an explanation without "because". A simple
# quantity or yesterday's date alone is too weak to link a following sentence.
_SHOW = re.compile(r"^(?:你们?|大家|您)(?:再|来)?看(?:看)?(?!法|来|上去|起来)")
_FIRSTHAND = re.compile(
    r"^(?:刚才|刚刚|我|我们|现场|本人|亲眼|亲耳|实测|连测)[^，,]{0,15}"
    r"(?:试|抽查|核实|量|测|数|检查|统计|核对|看到|听到|见到|看见|实验)"
)
_OBSERVATION = re.compile(
    r"实测|监测到|观察到|亲眼(?:看|见)|亲耳听|连(?:测|试|查)|抽查|采样|"
    r"(?:核对|对比|检查|测试|走访|测量|称|量|查|测|数|试|对照)(?:了|过|出|得|到)|"
    r"(?:记录|账单|统计|日志|监控|数据|调查|报告|结果|测试|实验|调研|回访|反馈|样本|研究)"
    r"(?:中|里)?(?:显示|表明|发现|可见|看到|记录)|"
    r"(?:我们?|团队).{0,9}(?:发现|看到|测得|查到|统计到|核实过)|"
    r"(?:用户|顾客|客户|乘客)(?:反馈|反映|投诉)"
)
_EVENT = re.compile(
    r"(?:刚刚|刚才|我刚|刚在|昨天|前天|昨晚|上周|上月|去年|这次|上次|上回|现场|当时)"
    r".{0,28}(?:了|过|已经|发生|出现|没能|未能|收到|发现|完成|报告|没[听看找]|被)"
)
_COUNT_RESULT = re.compile(
    r"已有|已经|一共|总共|合计|实际|尚有|剩下|累计|连续|达到|超过|低于|高于|占比|只有|仅有|"
    r"都(?:没|有|已|是)|全都|了[^，,]{0,10}$"
)
_DEMONSTRATION = re.compile(
    r"我(?:们)?(?:刚才|刚刚|刚)?(?:把|拿|用).{2,24}[，,].{1,14}(?:一直|仍然|就|却|还在|了)"
)
_EXAMPLE = re.compile(r"比如说?|例如|举个例子|举例来说")
_FORECAST = re.compile(r"预计|预期|预测|希望|目标|争取|可能|计划|打算|将会|准备要|明天|下周")
_NOT_GROUNDS = re.compile(
    r"[?？]|为什么|是否|假如|假设|如果|建议|不妨|应该|"
    r"谢谢|辛苦了|不好意思|抱歉|麻烦你|拜托|请问|没问题|众所周知|"
    r"换句话说|换言之|也就是说|说白了|原因不明|想当然|没有(?:依据|证据|数据)|"
    r"^(?:我们?(?:觉得|认为|感觉)|大家都(?:觉得|认为))?"
    r"(?:嗯+|哦+|好的?|行吧|收到|确实|明白了?|对的?|是的?|我同意|不知道|不清楚|据统计|"
    r"数据|报告|数据显示|数据表明|我发现|大家好|我也这么想|我也这么觉得|"
    r"就?是这样|就这样|挺好|很好|不错|好[多一点些了]*|(?:这是)?一个很好的选择|"
    r"你好|方便|更好|好一点|没什么|懂了|说得对|大家都好|我们好|"
    r"有道理|很重要|很有必要|必须这样|大家都(?:这么说|知道)|[.…]+)?$"
)
_QUANTITY = re.compile(
    rf"({_NUMBER.pattern})\s*(个百分点|[%％]|[万亿]?元|人次|名|人|位|户|辆|分(?![钟之])|"
    r"笔|单|例|家|台|件|个|次|项|天|小时|分钟|秒|倍|起|公里|公斤|吨|页|份|条|所|票|成|"
    r"张|只|回|处|节|首|场|箱|米|厘米|毫米|度|升|克|套|平方米|千瓦时|毫秒)"
    rf"|百分之({_NUMBER.pattern})"
)
_ENTITY = re.compile(
    r"(?:北京|上海|广州|深圳|杭州|南京|成都|武汉|重庆|天津|[东西南北甲乙丙丁一二三四A-Za-z\d])"
    r"(?:区|城|门店|分店|店|校区|厂区|车间|组|团队|部门|公司|平台|方案|项目|产品|仓|站|线|班|款|方)"
    r"|(?:项目|产品|方案|小组|用户|客户|门店|团队|部门|线路)[甲乙丙丁A-Za-z\d]"
    r"|[小老][王李张赵刘陈周吴黄孙林杨]"
)
_GENERIC = re.compile(
    r"今天|昨天|明天|[本下上这]个?[周月年]|最近|目前|已经|需要|还是|大家|我们|他们|"
    r"我觉得|我建议|我认为|可以|应该|可能|问题|情况|结果|一个|增加|减少|提高|降低|改进|"
    r"这个|那个|发生|出现|发现|进行|处理|及时|调整|继续|重新|提前|完成|超过|达到|开始|结束"
)


def _topics(text):
    """Conservative bigram overlap for an unmarked, adjacent measurement."""
    text = _GENERIC.sub(" ", _ENTITY.sub(" ", _QUANTITY.sub(" ", text)))
    return set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))


def _amounts(text):
    amounts = {}
    for match in _QUANTITY.finditer(text):
        number = match[1] or match[3]
        unit = match[2] or "%"
        if unit in ("名", "位"):
            unit = "人"
        amounts.setdefault(unit.replace("％", "%"), set()).add(_NUMBER.sub(_numeric, number))
    return amounts


def _conflict(claim, source):
    left, right = set(_ENTITY.findall(claim)), set(_ENTITY.findall(source))
    if left and right and left.isdisjoint(right):
        return True
    a, b = _amounts(claim), _amounts(source)
    return any(a[unit].isdisjoint(b[unit]) for unit in a.keys() & b.keys())


def _measured(quote):
    # A classifier inside a noun phrase (e.g. 两个部门) is not a measurement.
    for m in _QUANTITY.finditer(quote):
        if m[2] not in ("个", "条", "张", "只", "处", "节", "首", "场", "箱", "套", "件"):
            return True
        if quote[: m.start()].endswith(("有", "共", "剩", "收到", "达到", "超过", "仅")):
            return True
        if _COUNT_RESULT.search(quote):
            return True
    return False


def _link(item, span, *, example=False, purpose=False):
    quote = span.strip(_TRIM)
    if (
        len(quote) < 2
        or _NOT_GROUNDS.search(quote)
        or _CONDITIONAL.search(quote)
        or item["text"].count(quote) > 1
    ):
        return None
    if example and (quote.startswith(("可以", "要不要", "先试试")) or _FORECAST.search(quote)):
        return None
    # A target or forecast is not a measurement. A numerical observation or
    # a named example can be verified against the transcript, even if untrue.
    concrete = (
        not purpose
        and not _FORECAST.search(quote)
        and (
            example
            or _OBSERVATION.search(quote)
            or _EVENT.search(quote)
            or _DEMONSTRATION.search(quote)
            or _measured(quote)
        )
    )
    return {"type": "evidence" if concrete else "reason", "source_id": item["id"], "quote": quote}


def _juxtaposed(item, text):
    """Handle spoken clauses joined by a pause instead of a conjunction."""
    split = _BREAK.search(text)
    if not split or _CONDITIONAL.search(text):
        return None
    left, right = text[: split.start()], text[split.end() :]
    if not left or not right:
        return None
    # "X，Y 才会..." or "X 太…，Y 容易…". Keep hypothetical if-then clauses out.
    if re.search(r"才(?:会|能|让|导致)|之所以", right) or (
        re.search(r"太|过于|不足|不够", left) and re.search(r"容易|反而|就会|很难|没法|难以", right)
    ):
        return _link(item, left)
    if _STANCE.search(left) and re.match(r"(?:后面|之后|以后|回头)?还(?:得|要|需要)", right):
        return _link(item, right, purpose=True)
    # "我建议 X，刚才实测 Y" or "实测 X，我认为 Y".
    candidate = left if _STANCE.search(right) else right
    # Keep numerical details of the proposed action out of the evidence.
    if not (
        _OBSERVATION.search(candidate)
        or _EVENT.search(candidate)
        or _DEMONSTRATION.search(candidate)
        or _COUNT_RESULT.search(candidate)
    ):
        return None
    link = _link(item, candidate)
    if link and link["type"] == "evidence":
        return link
    return None


def _inline(item):
    text = item["text"].strip(_TRIM)
    if re.search(
        r"[?？]|(?:不是|并非|未必|不一定|不能|不会|没有)(?:是)?(?:因为|由于|为了|导致|说明|表明)",
        text,
    ):
        return None
    if purpose := _PURPOSE.search(text):
        rest = text[purpose.end() :]
        if not purpose.start():
            split = _BREAK.search(rest) or _STANCE.search(rest)
            if not split:
                return None
            rest = rest[: split.start()]
        return _link(item, rest, purpose=True)
    if reverse := _REVERSE.search(text):
        if text[: reverse.start()].endswith(("不", "未必", "并非", "不一定")):
            return None
        return _link(item, reverse[1])
    if related := _ATTRIBUTION.search(text):
        if not re.search(r"不(?:是|认为|觉得)|未必|并非|没|无关", text[: related.start()]):
            return _link(item, related[1])
        return None
    if explanation := _EXPLANATION.search(text):
        return _link(item, explanation[1])
    # "因为 X，所以 Y" / "X，所以 Y" / "X 导致 Y"
    reason = _REASON.search(text)
    conclusion = _CONCLUSION.search(text)
    if conclusion and conclusion.start():
        start = reason.end() if reason and not reason.start() else 0
        return _link(item, text[start : conclusion.start()])
    if reason:
        if reason.start():
            # "我建议 Y，因为 X"
            return _link(item, text[reason.end() :], example=bool(_EXAMPLE.fullmatch(reason[0])))
        # "由于 X，我建议 Y". A standalone "因为 X" only explains its predecessor.
        rest = text[reason.end() :]
        split = _BREAK.search(rest) or _STANCE.search(rest)
        if split and _STANCE.search(rest[split.start() :]):
            return _link(item, rest[: split.start()])
        return None
    if not conclusion and (cause := _CAUSE.search(text)):
        return _link(item, text[: cause.start()])
    return _juxtaposed(item, text)


def _adjacent(item, other, *, following):
    if other.get("role") not in {"evidence", "insight"} or other["duplicate_of"] is not None:
        return None
    claim = item["text"].strip(_TRIM)
    source = other["text"].strip(_TRIM)
    if _conflict(claim, source) or _CONCLUSION.match(source):
        return None
    marker = _REASON.match(source)
    purpose = _PURPOSE.match(source) if following else None
    if following and _CONCLUSION.search(source):
        return None
    show = _SHOW.match(source) if following else None
    anchor = marker or show or purpose
    span = source[anchor.end() :] if anchor else source
    link = _link(other, span, example=bool(_EXAMPLE.match(source)), purpose=bool(purpose))
    if not link:
        return None
    if following:
        if marker or purpose:
            return link
        if link["type"] == "evidence":
            # A second opinion with its own evidence is not a demonstration
            # for the previous claim. Require a deictic or first-hand cue.
            if show or _DEMONSTRATION.search(source):
                return link
            if _OBSERVATION.search(source) and (
                _FIRSTHAND.match(source)
                or (other["role"] == "evidence" and _topics(claim) & _topics(span))
            ):
                return link
        return None
    if _CONCLUSION.match(claim) or _INFERENCE.match(claim):
        return link
    if (
        other["role"] == "evidence"
        and link["type"] == "evidence"
        and _topics(claim) & _topics(span)
    ):
        return link
    return None


def _neighbor(rows, turns, i, j, step):
    if 0 <= j + step < len(rows[i]):
        return rows[i][j + step]
    k = i + step
    if not (0 <= k < len(rows)) or not rows[k]:
        return None
    first, second = turns[min(i, k)], turns[max(i, k)]
    if first["speaker"] != second["speaker"] or second["start"] - first["end"] > _MAX_GAP:
        return None
    return rows[k][0 if step == 1 else -1]


def enrich(rows: list[list[dict]], turns: list[dict]) -> list[list[dict]]:
    """Recompute links on a copy after review or live append, in one pass.

    Check at most one neighbor on each side. Never jump over a correction,
    repeated turn, acknowledgement or change of speaker to find a better match.
    """
    result = [[item.copy() for item in row] for row in rows]
    for i, row in enumerate(result):
        for j, item in enumerate(row):
            item.pop("support", None)
            if item.get("role") not in {"insight", "proposal"} or item["duplicate_of"] is not None:
                continue
            link = _inline(item)
            for step in (-1, 1):
                if link and link["type"] == "evidence":
                    break
                other = _neighbor(rows, turns, i, j, step)
                if other:
                    # Prefer an explicitly offered example over a general rationale.
                    if link and (step < 0 or not _EXAMPLE.match(other["text"])):
                        continue
                    adjacent = _adjacent(item, other, following=step == 1)
                    if adjacent:
                        link = adjacent
            item["support"] = link or {"type": "none", "source_id": None, "quote": ""}
    return result
