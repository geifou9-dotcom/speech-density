"""Clause boundaries with and without transcript punctuation."""

import re

import pytest

from speech_density.clauses import split_units


@pytest.mark.parametrize(
    ("text", "units"),
    [
        ("挺好的，挺好的。那还有什么问题吗？", ["挺好的", "挺好的。", "那还有什么问题吗？"]),
        ("已关单；请确认！\n还有吗？", ["已关单；", "请确认！", "还有吗？"]),
        ("订单没有减少但是利润没有增加", ["订单没有减少", "但是利润没有增加"]),
        ("收入12.5万元成本8万元利润4.5万元", ["收入12.5万元", "成本8万元", "利润4.5万元"]),
        ("客流增加百分之十均价下降百分之五", ["客流增加百分之十", "均价下降百分之五"]),
        ("收入同比增长10%成本同比下降2%", ["收入同比增长10%", "成本同比下降2%"]),
        ("这周有三百人试用新版比上周多了八十人", ["这周有三百人试用新版", "比上周多了八十人"]),
        ("今天签约三家明天签约两家", ["今天签约三家", "明天签约两家"]),
        ("测试全部通过了我建议下周发版", ["测试全部通过了", "我建议下周发版"]),
        ("明天休息，也就是说，明天不开门。", ["明天休息", "也就是说，明天不开门。"]),
        ("折扣是八折换句话说省了两成", ["折扣是八折", "换句话说省了两成"]),
        ("Sales hit 1,200 and costs fell 3.5%.", ["Sales hit 1,200", "and costs fell 3.5%."]),
        ("接口已经上线页面还没完成", ["接口已经上线", "页面还没完成"]),
        ("挺好的挺好的。", ["挺好的", "挺好的。"]),
        ("销量增长三成利润上升两成", ["销量增长三成", "利润上升两成"]),
        ("三月份交付五套四月份交付七套", ["三月份交付五套", "四月份交付七套"]),
        ("，；...？！\n", []),
        ("   ", []),
    ],
)
def test_boundaries(text, units):
    assert split_units(text) == units


@pytest.mark.parametrize(
    "text",
    [
        "我不赞成投资，因为收入只增加了2%而成本上涨了30%。",
        "我建议先优化登录，因为失败率太高。",
        "我觉得，应该延期，否则测试时间不够。",
        "如果今天没有付款，就暂停发货。",
        "我建议改为明天下午四点开会。",
        "车站只剩最后一趟了。",
        "明天上午十点前，把结果发到群里。",
        "系统显示周四下午已签收。",
        "利率从3.8%降到了3.1%。",
        "注册耗时从两分钟缩短到了四十秒。",
        "2025年3月20日开始试运行。",
        "我们只有五分之一的人报名。",
        "这批订单里每一百单有七单退货。",
        "We should wait, because the tests failed.",
    ],
)
def test_preserve_context(text):
    assert split_units(text) == [text]


def test_bounded_original_spans_without_lexical_loss():
    text = ("未完成" * 150) + "，然后检查。" + ("Original source text " * 25)
    result = split_units(text)
    assert all(0 < len(span) <= 128 and span in text for span in result)
    assert re.sub(r"\W", "", "".join(result)) == re.sub(r"\W", "", text)
