"""Deterministic support extraction from reviewed semantic rows, without an encoder."""

from copy import deepcopy

import pytest

from speech_density.support import enrich

NONE = {"type": "none", "source_id": None, "quote": ""}
TURN = {"speaker": 1, "start": 0, "end": 3}


def unit(text, role="proposal", idx=10, duplicate_of=None):
    return {
        "id": idx,
        "kind": {"evidence": "fact", "action": "fact", "other": "other"}.get(role, "opinion"),
        "role": role,
        "text": text,
        "duplicate_of": duplicate_of,
    }


@pytest.mark.parametrize(
    "text, typ, quote",
    [
        ("我们订单减少是因为价格太高。", "reason", "价格太高"),
        ("公交车晚点是由道路施工造成的。", "reason", "道路施工"),
        ("供货不稳导致订单取消。", "reason", "供货不稳"),
        ("因为大雨封路，所以我建议明天再发货。", "reason", "大雨封路"),
        ("由于大雨封路，我建议明天再发货。", "reason", "大雨封路"),
        ("我建议延期，因为下雨。", "reason", "下雨"),
        ("我建议提前入场，毕竟可能有三百人排队。", "reason", "可能有三百人排队"),
        ("我建议加开夜班车，因为末班车连续三天满载。", "evidence", "末班车连续三天满载"),
        ("最近退款率上升了2.8%，因此需要排查。", "evidence", "最近退款率上升了2.8%"),
        ("满意度只有82分，因此我建议改进服务。", "evidence", "满意度只有82分"),
        ("该换接口，因为日志显示旧接口频繁超时。", "evidence", "日志显示旧接口频繁超时"),
        ("我建议修复闸机，因为昨晚发生了故障。", "evidence", "昨晚发生了故障"),
        ("我建议重排班次，例如清晨乘客挤不上车。", "evidence", "清晨乘客挤不上车"),
    ],
)
def test_inline_ground_is_an_exact_span(text, typ, quote):
    item = enrich([[unit(text)]], [TURN])[0][0]
    assert item["support"] == {"type": typ, "source_id": 10, "quote": quote}
    assert item["support"]["quote"] in text


@pytest.mark.parametrize(
    "text",
    [
        "我建议明天3点安排12个人值班。",
        "我建议上线，因为我觉得很好。",
        "我认为大家应该同意，因为众所周知。",
        "我建议换班，因为……",
        "我觉得挺好的，谢谢大家！",
        "我认为这不是因为交通管制。",
        "我认为这不是交通管制造成的。",
        "我建议调整，因为大家都知道。",
        "我认为这说明我们准备不足。",
        "我认为证据不足，因为证据不足。",
        "我认为这个方案很好，比如大家都觉得不错。",
        "我认为价格上涨不会导致销量下跌。",
        "因为今天下大雨。",
        "因为天气不好所以取消吗？",
        "这说明我们的流程有问题。",
    ],
)
def test_claims_and_empty_explanations_are_not_self_evidence(text):
    assert enrich([[unit(text, "insight")]], [TURN])[0][0]["support"] == NONE


@pytest.mark.parametrize(
    "source, claim, typ",
    [
        ("昨天有四十名乘客没能上车。", "因此我建议增加班次。", "evidence"),
        ("上周有12人退货。", "我建议重做退货流程。", "evidence"),
        ("路面太湿滑。", "所以我建议暂停通车。", "reason"),
        ("甲店有三十人排队。", "这说明甲店容纳不了30名客人。", "evidence"),
        ("退款率达到百分之八。", "我认为8％的退款率太高了。", "evidence"),
    ],
)
def test_previous_ground_with_connective_or_shared_topic(source, claim, typ):
    rows = [[unit(source, "evidence", 9), unit(claim, "insight")]]
    output = enrich(rows, [TURN])[0][1]
    assert output["support"] == {"type": typ, "source_id": 9, "quote": source.rstrip("。")}


@pytest.mark.parametrize(
    "source, claim",
    [
        ("北店有三十名乘客排队。", "所以我建议南店加开窗口。"),
        ("客户A有三次投诉。", "因此我建议联系客户B。"),
        ("东区有30人排队。", "所以我认为东区有四十名客人在等。"),
        ("退货率达到百分之八。", "我认为9%的退货率太高了。"),
        ("昨晚收到十二笔订单。", "我建议调整公交班次。"),
        ("昨天已经提高了12%的营业额。", "我建议提高教师待遇。"),
        ("谢谢你们的帮助。", "因此我建议修改目标。"),
        ("缴费是否已经完成？", "所以我建议检查记录。"),
        ("换句话说有30人到场。", "所以我建议增加座位。"),
    ],
)
def test_no_link_on_conflicting_or_weak_signals(source, claim):
    rows = [[unit(source, "evidence", 9), unit(claim)]]
    assert enrich(rows, [TURN])[0][1]["support"] == NONE


@pytest.mark.parametrize(
    "source",
    [
        unit("昨天有30人迟到。", "evidence", 9, duplicate_of=0),
        unit("昨天有30人迟到。", "other", 9),
        unit("明天登记30位客户。", "action", 9),
        unit("请安排30人到场。", "proposal", 9),
    ],
)
def test_never_skip_an_ineligible_neighbor(source):
    rows = [[unit("上周有10人迟到。", "evidence", 8), source, unit("所以我建议早点出门。")]]
    assert enrich(rows, [TURN])[0][-1]["support"] == NONE


def test_append_explanation_and_revise_without_mutating_cached_or_prior_rows():
    rows = [[unit("我建议推迟发布。")]]
    first = enrich(rows, [TURN])
    rows.append([unit("理由是还有三个严重故障没有修复。", "evidence", 11)])
    turns = [TURN, {"speaker": 1, "start": 4, "end": 7}]
    before = deepcopy(rows)
    updated = enrich(rows, turns)
    assert rows == before
    assert first[0][0]["support"] == NONE
    assert updated[0][0]["support"] == {
        "type": "evidence",
        "source_id": 11,
        "quote": "还有三个严重故障没有修复",
    }
    updated[1][0]["duplicate_of"] = 0
    assert enrich(updated, turns)[0][0]["support"] == NONE
    updated[0][0]["role"] = "other"
    assert "support" not in enrich(updated, turns)[0][0]
    assert enrich(updated, turns) == enrich(enrich(updated, turns), turns)


def test_following_reason_or_example_only_with_marker():
    claim = unit("我建议推迟发车。")
    for text, typ in [
        ("这是因为道路施工。", "reason"),
        ("例如昨天有车辆被堵。", "evidence"),
        ("昨天有五辆车被堵。", "none"),
        ("比如可以先试试看。", "none"),
        ("因为道路施工所以我建议取消。", "none"),
    ]:
        rows = [[claim, unit(text, "insight", 11)]]
        assert enrich(rows, [TURN])[0][0]["support"]["type"] == typ


@pytest.mark.parametrize("speaker,start", [(2, 4), (1, 15)])
def test_speaker_and_time_boundaries_apply_in_both_directions(speaker, start):
    turns = [TURN, {"speaker": speaker, "start": start, "end": start + 2}]
    claim = [unit("所以我建议延时。")]
    grounds = [unit("因为路口发生事故。", "insight", 11)]
    assert enrich([grounds, claim], turns)[1][0]["support"] == NONE
    assert enrich([claim, grounds], turns)[0][0]["support"] == NONE


def test_preserve_shape_and_skip_legacy_repeats_and_non_claims():
    legacy = unit("价格太高导致订单流失。")
    del legacy["role"]
    rows = [
        [],
        [
            legacy,
            unit("因为成本上升所以需要涨价。", "insight", 11, duplicate_of=0),
            unit("我会联系客户。", "action", 12),
            unit("共收到12单。", "evidence", 13),
            unit("谢谢大家。", "other", 14),
        ],
    ]
    copied = enrich(rows, [TURN, TURN])
    assert copied == rows
    assert copied[1][0] is not legacy
