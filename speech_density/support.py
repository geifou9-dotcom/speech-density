"""Trace explicit Chinese arguments back to short spans in the original transcript.

These links describe the speaker's stated grounds. They do not establish whether
a statement is true, or whether the evidence warrants the conclusion.
"""

from __future__ import annotations

import re

from .meaning import _NUMBER, _numeric

_TRIM = " \t\r\n，,。.!！；;：:"
_MAX_GAP = 10  # seconds between two consecutive turns
_REASON = re.compile(
    r"(?:这(?:主要)?是)?因为|由于|鉴于|考虑到|毕竟|(?:主要|根本)?(?:理由|依据|原因)(?:在于|就是|是)|"
    r"源于|比如说?|例如|举个例子"
)
_CONCLUSION = re.compile(
    r"所以|因此|因而|故而|基于此|为此|由此可见|可见|"
    r"(?:我们?(?:认为|觉得))?这(?:就|也)?(?:说明|意味着|表明|反映出)"
)
_CAUSE = re.compile(r"导致|造成|引起|使得|说明了?|表明了?|反映出")
_REVERSE = re.compile(r"是(?:由)?(.+?)(?:导致|造成|引起)的$")
_OBSERVATION = re.compile(
    r"实测|监测到|观察到|亲眼看到|(?:记录|账单|统计|日志|监控|数据|调查|报告|结果|测试|实验|"
    r"调研|调查问卷|回访|反馈|样本|研究)(?:中|里)?(?:显示|表明|发现|可见|看到|记录)|"
    r"(?:我们?|团队)(?:发现|看到|测得|查到|统计到)|(?:用户|顾客|客户|乘客)(?:反馈|反映|投诉)|"
    r"(?:昨天|前天|昨晚|上周|上月|去年).{0,24}(?:了|已经|发生|出现|没能|未能|收到|发现|完成|报告)"
)
_EXAMPLE = re.compile(r"比如说?|例如|举个例子")
_NOT_GROUNDS = re.compile(
    r"[?？]|为什么|是否|假如|假设|如果|建议|不妨|应该|"
    r"谢谢|辛苦了|不好意思|抱歉|麻烦你|拜托|请问|没问题|众所周知|"
    r"换句话说|换言之|也就是说|说白了|原因不明|想当然|没有(?:依据|证据|数据)|"
    r"^(?:我们?(?:觉得|认为|感觉)|大家都(?:觉得|认为))?"
    r"(?:嗯+|哦+|好的?|行吧|收到|确实|明白了?|对的?|是的?|我同意|不知道|不清楚|据统计|"
    r"数据|报告|数据显示|数据表明|我发现|大家好|我也这么想|我也这么觉得|"
    r"就?是这样|就这样|挺好|很好|不错|好[多一点些了]*|(?:这是)?一个很好的选择|"
    r"有道理|很重要|很有必要|必须这样|大家都(?:这么说|知道)|[.…]+)?$"
)
_QUANTITY = re.compile(
    rf"({_NUMBER.pattern})\s*(个百分点|[%％]|[万亿]?元|人次|名|人|位|户|辆|分(?![钟之])|"
    r"笔|单|例|家|台|件|个|次|项|天|小时|分钟|秒|倍|起|公里|公斤|吨|页|份|条|所|票|成)"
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


def _link(item, span, *, example=False):
    quote = span.strip(_TRIM)
    if len(quote) < 2 or _NOT_GROUNDS.search(quote) or item["text"].count(quote) > 1:
        return None
    if example and quote.startswith(("可以", "要不要", "先试试")):
        return None
    # A target or forecast is not a measurement. A numerical observation or
    # a named example can be verified against the transcript, even if untrue.
    measured = any(m[0] != "一个" for m in _QUANTITY.finditer(quote))
    concrete = bool(_OBSERVATION.search(quote) or measured or example)
    if re.search(r"预计|预期|预测|希望|目标|争取|可能|计划|打算|将会", quote):
        concrete = False
    return {"type": "evidence" if concrete else "reason", "source_id": item["id"], "quote": quote}


def _inline(item):
    text = item["text"].strip(_TRIM)
    if re.search(
        r"[?？]|(?:不是|并非|未必|不一定|不能|不会|没有)(?:是)?(?:因为|由于|导致|说明|表明)", text
    ):
        return None
    if reverse := _REVERSE.search(text):
        if text[: reverse.start()].endswith(("不", "未必", "并非", "不一定")):
            return None
        return _link(item, reverse[1])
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
        split = re.search(r"[，,]|我(?:们)?(?:建议|认为|觉得)", rest)
        if split:
            return _link(item, rest[: split.start()])
        return None
    if not conclusion and (cause := _CAUSE.search(text)):
        return _link(item, text[: cause.start()])
    return None


def _adjacent(item, other, *, following):
    if other.get("role") not in {"evidence", "insight"} or other["duplicate_of"] is not None:
        return None
    claim = item["text"].strip(_TRIM)
    source = other["text"].strip(_TRIM)
    if _conflict(claim, source) or _CONCLUSION.match(source):
        return None
    marker = _REASON.match(source)
    if following and (not marker or _CONCLUSION.search(source)):
        return None
    span = source[marker.end() :] if marker else source
    link = _link(other, span, example=bool(_EXAMPLE.match(source)))
    if following or _CONCLUSION.match(claim):
        return link
    if (
        other["role"] == "evidence"
        and link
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
                if link:
                    break
                other = _neighbor(rows, turns, i, j, step)
                if other:
                    link = _adjacent(item, other, following=step == 1)
            item["support"] = link or {"type": "none", "source_id": None, "quote": ""}
    return result
