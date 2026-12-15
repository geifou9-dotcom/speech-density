"""Meeting argument links are local and point back to verbatim, stable IDs."""

from copy import deepcopy

import pytest

from speech_density.grounds import enrich

NONE = {"type": "none", "source_id": None, "quote": ""}


def unit(text, role="proposal", idx=12, duplicate_of=None):
    return {"id": idx, "role": role, "text": text, "duplicate_of": duplicate_of}


def analyze(*items):
    return enrich([list(items)], [{"speaker": 1}])[0]


@pytest.mark.parametrize(
    "text,typ,method,span",
    [
        (
            "嗯，其实我们考量到偏远地区搭车的时间很长，因此我觉得会场应该安排在车站附近。",
            "reason",
            "explicit",
            "偏远地区搭车的时间很长",
        ),
        (
            "其实我建议在现场增派人员，主要是因为上周收到了35件投诉。",
            "evidence",
            "explicit",
            "上周收到了35件投诉",
        ),
        (
            "为了避免巡回教学耽误下堂课，最好把这两节课调开。",
            "reason",
            "explicit",
            "避免巡回教学耽误下堂课",
        ),
        (
            "我认为场地有点挤，刚才我们试了两次，轮椅都没办法转弯。",
            "evidence",
            "observation",
            "刚才我们试了两次，轮椅都没办法转弯",
        ),
        (
            "现行制度很难申请，我建议把证件改为选交。",
            "reason",
            "inferred",
            "现行制度很难申请",
        ),
        (
            "这个流程不太合适，譬如上周三位老师的申请都被退回。",
            "evidence",
            "explicit",
            "上周三位老师的申请都被退回",
        ),
        (
            "我建议先不要删掉旧档案，后面还得拿它跟新版本核对。",
            "reason",
            "inferred",
            "后面还得拿它跟新版本核对",
        ),
        (
            "我建议推迟验收，因为供应商还没交文件。",
            "reason",
            "explicit",
            "供应商还没交文件",
        ),
    ],
)
def test_exact_inline_span(text, typ, method, span):
    link = analyze(unit(text))[0]["support"]
    assert link == {"type": typ, "source_id": 12, "quote": span, "method": method}
    assert span in text


@pytest.mark.parametrize(
    "text",
    [
        "打不开网页并不是因为网路不通。",
        "上周只有两单退款，这并不能说明改版成功。",
        "我不认为成本跟包装有关。",
        "这些投诉未必是管理不善导致的。",
        "我建议提早入场，因为大家都觉得不错。",
        "我建议提早入场，因为……",
        "我建议明天上午10点安排20人到场。",
        "请问这个月的投诉数是不是超过了20件？",
        "如果有经费，我建议安排三个人参加。",
        "我建议南店先试，因为北店有12人投诉。",
    ],
)
def test_no_link_for_denials_questions_or_pure_specifications(text):
    assert analyze(unit(text))[0]["support"] == NONE


@pytest.mark.parametrize("role", ["other", "action", "evidence", "insight"])
def test_misclassified_observation_can_support_a_neighbor(role):
    source = unit("昨晚抽查了三十辆车，有九辆车的车灯不亮。", role, 3)
    claim = unit("所以我建议复查车灯。")
    link = analyze(source, claim)[1]["support"]
    assert link == {
        "type": "evidence",
        "source_id": 3,
        "quote": source["text"][:-1],
        "method": "explicit",
    }


@pytest.mark.parametrize(
    "source,claim",
    [
        ("今天已有22人报名。", "我建议更换打印机。"),
        ("甲组上周有12人请假。", "因此建议调整乙组的排班。"),
        ("已收到30笔捐款。", "这说明40笔捐款都到了。"),
        ("去年参加的人有多少？", "所以我建议增加名额。"),
        ("嗯，是的。", "因此我建议延长工时。"),
        ("我也同意。", "所以我建议先办一次。"),
        ("请安排30个人参加。", "这说明场地很紧张。"),
    ],
)
def test_neighbor_requires_compatible_substantive_source(source, claim):
    assert analyze(unit(source, "action", 2), unit(claim))[1]["support"] == NONE


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "speaker,second_gap,success", [(1, 4, True), (1, 4.1, False), (2, 1, False)]
)
def test_two_hops_count_total_silence_and_intervening_speaker(
    reverse, speaker, second_gap, success
):
    claim = unit("我建议增设退票窗口。")
    filler = unit("嗯。", "other", 23)
    source = unit("抽查发现退票平均要等半个小时。", "action", 47)
    rows = [[claim], [filler], [source]]
    if reverse:
        rows.reverse()
    turns = [
        {"start": 0, "end": 4, "speaker": 1},
        {"start": 10, "end": 11, "speaker": speaker},
        {"start": 11 + second_gap, "end": 20, "speaker": 1},
    ]
    link = enrich(rows, turns)[-1 if reverse else 0][0]["support"]
    assert link["source_id"] == (47 if success else None)
    if success:
        assert link["quote"] in source["text"]


def test_limit_recompute_and_local_precedence():
    claim = unit("我建议延长申报时间。")
    detail = unit("因为申报系统还在升级。", "evidence", 29)
    filler = unit("嗯。", "other", 32)
    assert analyze(claim, filler, unit("好。", "other", 33), detail)[0]["support"] == NONE
    previous = analyze(claim)
    updated = analyze(previous[0], detail)
    assert previous[0]["support"] == NONE
    assert updated[0]["support"]["source_id"] == 29
    updated[1]["duplicate_of"] = 1
    assert analyze(*updated)[0]["support"] == NONE
    updated[0]["duplicate_of"] = 2
    before = deepcopy(updated)
    assert "support" not in analyze(*updated)[0]
    assert updated == before
    claim["text"] = "我建议延长申报时间，免得影响大家出行。"
    example = unit("例如上次申报时有30人错过班车。", "evidence", 54)
    assert analyze(claim, example)[0]["support"]["source_id"] == 12


def test_reference_to_an_unread_document_is_not_an_observation():
    source = unit("我们实测了六次，每次都丢失连接。", "evidence", 4)
    filler = unit("我刚翻到记录。", "other", 7)
    claim = unit("因此最好暂停上线。")
    assert analyze(filler, claim)[1]["support"] == NONE
    assert analyze(source, filler, claim)[2]["support"]["source_id"] == 4
