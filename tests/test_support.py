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


@pytest.mark.parametrize(
    "text, quote",
    [
        ("为了减少回声，我建议加块吸音板。", "减少回声"),
        ("为避免认错人，请把名牌别在外套上。", "认错人"),
        ("要想让电池坚持两天，最好调低亮度。", "让电池坚持两天"),
        ("先保存进度吧，免得断电后要重来。", "断电后要重来"),
        ("我建议先把脚本发过去，好让演员提前准备。", "演员提前准备"),
        ("我建议带上备用钥匙，否则没人能开门。", "没人能开门"),
        ("我认为画面模糊跟镜头积灰有关。", "镜头积灰"),
        ("之所以选这个接口，主要是维护成本低。", "维护成本低"),
        ("室内太干，木头容易开裂。", "室内太干"),
        ("排气孔被堵住了，难怪屋里这么闷。", "排气孔被堵住了"),
        ("进水管装反了，水箱才会灌不满。", "进水管装反了"),
        ("原件先别扔，之后还得交给财务。", "之后还得交给财务"),
        ("可能是因为两个团队没有沟通。", "两个团队没有沟通"),
    ],
)
def test_purpose_cause_and_consequences(text, quote):
    link = enrich([[unit(text)]], [TURN])[0][0]["support"]
    assert link == {"type": "reason", "quote": quote, "source_id": 10}


@pytest.mark.parametrize(
    "text, quote",
    [
        ("我建议取消弹窗，刚才操作时它挡住了确认按钮。", "刚才操作时它挡住了确认按钮"),
        ("这块布缩水太多，量过之后短了12厘米。", "量过之后短了12厘米"),
        ("我们测了三回，我认为是接触不良。", "我们测了三回"),
        ("我建议修补围栏，现场抽查的十处接缝全都松了。", "现场抽查的十处接缝全都松了"),
    ],
)
def test_measurement_in_the_same_utterance(text, quote):
    link = enrich([[unit(text)]], [TURN])[0][0]["support"]
    assert link == {"type": "evidence", "quote": quote, "source_id": 10}


@pytest.mark.parametrize(
    "claim",
    [
        "这么看，我们得再招一位客服。",
        "这足以说明客服目前太忙了。",
        "看来夜里也得安排人接电话。",
        "由此可知电话接通率偏低。",
    ],
)
def test_spoken_inference_points_to_previous_observation(claim):
    evidence = unit("抽查的二十通电话里有一半无人接听。", "evidence", 9)
    link = enrich([[evidence, unit(claim, "insight")]], [TURN])[0][1]["support"]
    assert link == {"type": "evidence", "quote": evidence["text"][:-1], "source_id": 9}


@pytest.mark.parametrize(
    "source, quote",
    [
        ("你看，刚才浇水的时候水都流到桌子上了。", "刚才浇水的时候水都流到桌子上了"),
        ("理由很简单，我亲眼看到水从裂缝漏出来了。", "我亲眼看到水从裂缝漏出来了"),
        ("我拿纸巾擦了一下，纸巾立刻就湿了。", "我拿纸巾擦了一下，纸巾立刻就湿了"),
        ("刚刚测了一下，底部湿度超过了80%。", "刚刚测了一下，底部湿度超过了80%"),
    ],
)
def test_direct_demonstration_in_the_following_turn(source, quote):
    rows = [[unit("我建议把花盆换掉。")], [unit(source, "evidence", 11)]]
    link = enrich(rows, [TURN, {**TURN, "start": 4, "end": 8}])[0][0]["support"]
    assert link == {"type": "evidence", "quote": quote, "source_id": 11}


def test_an_explicit_example_supersedes_an_abstract_reason():
    claim = unit("我建议统一插头，因为现有接口不通用。")
    example = unit("比如上周采购的电源线就插不上。", "evidence", 11)
    link = enrich([[claim, example]], [TURN])[0][0]["support"]
    assert link == {"type": "evidence", "source_id": 11, "quote": "上周采购的电源线就插不上"}


@pytest.mark.parametrize(
    "text",
    [
        "我建议拆成两批，每批12人。",
        "我建议做一次演示，演示时间控制在五分钟内。",
        "我建议在12:30开场。",
        "我不认为噪声和电源有关。",
        "我不是为了讨好别人。",
        "要是今天开会，明天才能定稿。",
        "如果明天有空，我建议安排30人参加。",
        "为了你好，我觉得还是算了吧。",
        "因为昨晚下雨，路上有积水。",
        "你看，大家都说了什么？",
    ],
)
def test_conditions_specifications_and_denials_do_not_supply_grounds(text):
    assert enrich([[unit(text)]], [TURN])[0][0]["support"] == NONE


@pytest.mark.parametrize(
    "text, role",
    [
        ("报告显示公司净利润增加了8%。", "evidence"),
        ("新型号的电机有点重，我量过了，整整20公斤。", "insight"),
        ("明天我准备测一下现场的噪声。", "evidence"),
        ("你看，大家好像都这么想。", "insight"),
        ("比如明天可以改成线上会议。", "insight"),
        ("现场检查了三处裂缝。", "action"),
    ],
)
def test_unrelated_following_statement_is_not_a_demonstration(text, role):
    rows = [[unit("我建议延长售票时间。"), unit(text, role, 11)]]
    assert enrich(rows, [TURN])[0][0]["support"] == NONE
