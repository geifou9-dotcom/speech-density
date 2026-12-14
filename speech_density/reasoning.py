"""Conversational stance and scope-aware paraphrases, using the local Chinese encoder."""

from __future__ import annotations

import json
import re
from decimal import Decimal, localcontext
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import encoder, value
from .meaning import _NUMBER, _numeric

# Coefficient schema. The five-role report remains compatible with semantic_version 2.
VERSION = 3
DEFAULT = Path(__file__).with_name("reasoning-v1.json")


class Weights(NamedTuple):
    roles: np.ndarray
    pairs: np.ndarray


@lru_cache(maxsize=4)
def load_weights(path: Path):
    obj = json.loads(path.read_text(encoding="utf8"))
    if isinstance(obj, dict) and obj.get("version") == value.VERSION:
        return value.load_weights(path)
    return Weights(*value.parse_weights(obj, VERSION, Claim, role_features, pair_features))


# Conversational commitments, suggestions and explanations often omit the verb
# "建议" or "决定". Learn their weights with the rest of the five-way head.
_ACCEPT = re.compile(
    r"^(?:行|好[的嘞]?|可以|成|没问题|没意见)[,，! ]+.{4,}|就这么(?:办|定)|"
    r"敲定|说好|拍板|定下来|定在|定于|定为|已经定|最终选|最后定|(?:就|都)按.{1,10}(?:走|办|来|执行)|"
    r"(?<!不)确定(?![吗么呢?]|性)|不再改|不[用再]+商量"
)
_OFFER = re.compile(
    r"我(?:们)?(?:就|先|马上|回去|来|负责|这就)|由.{1,6}(?:交|写|办|接|联系|负责|去)|"
    r"(?:明[天早晚]|周[一二三四五六日]|点)[后前]?[，, ]?我|包在我|交给我|我.{1,5}(?:之前|以前|前就)"
)
_SUGGEST = re.compile(
    r"我的(?:想法|意见|意思)|我(?:还是)?(?:想把|倾向|主张|希望|倒想)|要不|能不能|不如|"
    r"可不可以|你看.{1,18}行不行|会不会.{0,8}(?:好|合适)|能否先|何必|最好|是不是可以|"
    r"试一试|试一下|先.{1,20}(?:看看|试试|怎么样)|[吧呗][。!？?]*$"
)
_INTERPRET = re.compile(
    r"怀疑|怕是|估摸|猜测|猜想|猜是|看起来|看上去|看样子|按理|依我看|我感觉|"
    r"我担心|很可能|不见得|不一定|八成是|看来是|我倒觉得|也许|大概是|恐怕|推测"
)
_CAUSE = re.compile(r"因为|由于|毕竟|鉴于|考虑到|理由是|原因(?:是|在)|为了|以免|免得|否则")
_CONDITION = re.compile(r"如果|假如|除非|只要|只有.{1,20}才|要是(?!因为)|前提是|条件是")
_ASK = re.compile(r"[?？]|请问|想问|能否说明|是不是|有没有|如何|怎么|什么|多少|哪一|吗[,。! ]*$")
_ASSIGN = re.compile(r"由.{1,12}(?:负责|主办|承办|办理|主政|协办|执行)|负责|分工|委托|将会")
_ADDITION = re.compile(
    r"除此之外|另外还|同时还|还(?:要|有|得|需)|而且|并且|以及|也(?:要|有|需|会)|再加"
)
# These words frequently surround a concise recap. Keep content words, units,
# negation and numbers. The unmodified text still goes to the encoder.
_DISCOURSE = re.compile(
    r"^(?:(?:嗯+|哦+|对的?|是的|那(?:么|个)?|这个|所以|就是(?:说)?|"
    r"也就是|等于|大概|差不多|应该是|其实|可能|说真的|我们刚才说的)[,， ]*)+"
)
_PARTICLES = re.compile(r"左右$|而已$|[啊呀喔吧嘛啦呢了的]$")
# A bare amount can summarize a recent result. A lower
# bound is not an exact amount, even when the same digits were spoken.
_LIMIT = r"超过|大于|小于|少于|多于|低于|高于|至多|至少|不足|不超过|不到|接近|将近"
_AMOUNT = re.compile(
    rf"(?:{_LIMIT})?(?:\d+(?:小数点\d+)?)(?:秒|天|度|元|公斤|米|公里|名|人|户|笔|家|辆|次|件|%|个|份|票)"
)
_DATE_DETAIL = re.compile(
    r"(?:\d{1,2}|[一二两三四五六七八九十]+)月(?:\d{1,2}|[一二两三四五六七八九十]+)[日号]"
)
_EXTRA = (
    _ASK,
    _ASSIGN,
    _ADDITION,
    re.compile(r"[,，、]"),
    re.compile(r"[,，]$"),
    re.compile(r"想请|麻烦|请.{1,15}协助|希望|能不能请|能否请|要请|可以让|应由|可否"),
    re.compile(r"(?:就|就是|还是|那么|这里|那边|这样|部分|的话)"),
    re.compile(r"(?:认为|觉得|考量|担忧|在意|理解|顾虑|看法|理由|意思|我的想法)"),
    _ACCEPT,
    _OFFER,
    _SUGGEST,
    _INTERPRET,
    _CAUSE,
    _CONDITION,
    re.compile(r"归.{1,5}(?:做|来|负责|查|办|处理|重新)|负责|分工|由.{1,6}(?:来|负责)|安排给"),
    re.compile(
        r"^(?:所以|因此|因而|可见|这(?:就|也)?(?:说明|意味着))|才(?:会|能|让)|难怪|正是|就会|容易"
    ),
    re.compile(
        r"数据显示|确实有|记录|查了|查过|统计|调查|实测|昨[天晚上]|上(?:个)?(?:星期|周|月)|[了着]呢"
    ),
    re.compile(r"请问|看法|怎么说|能否介绍|[?？]|是不是|到底|对不对|行不行|怎么办"),
    re.compile(
        r"^(?:哎|是啊|嗯|哦|那个|这个|对对|行了|了解|明白|好的|没错|谢谢|辛苦|好像是|说得对)"
    ),
)

# Compare like dimensions only. Presence on just one side is not a contradiction.
_AXES = tuple(
    re.compile(pattern)
    for pattern in (
        r"([东西南北])(?=门|边|坡|区|侧|面|路|座|段|口|岸|楼|校区|仓|站|线|城|郊|端|厂)",
        r"(?<=[江河路桥城山湖街村])([东西南北])",
        r"([红蓝黄绿紫黑白橙灰])(?=色|车|船|灯|线|牌|队|组|箱|袋|票|款|标|本)",
        r"([中英日俄德法韩西])(?=文|语版)",
        r"([甲乙丙丁])(?=方|组|类|厂|区|队|车间|店|级|线|仓|栋|站|方案|公司|项目)",
        r"(?<=方案|产品|项目|客户|合同|订单|线路)([甲乙丙丁])",
        r"([年月季日周])(?=付|租|费|缴|结)",
        r"(上|下|这|本)(?=次|回|轮|批|期|届)",
        r"(活跃|付费|注册|流失|潜在|新|老)(?=用户|访客|客户|会员)",
        r"(收入|成本|利润|支出|预算|结余|亏损|退款额)",
        r"(山顶|山腰|山脚|坡顶|坡底|坡脚)",
        r"(工作日|周末|节假日)",
        r"(片头|片尾|开头|末尾)",
        r"(首|第一|最后一|末)(?=排|行|页|段|场|班|章)",
    )
)
_OPPOSITES = tuple(
    (re.compile(a), re.compile(b))
    for a, b in (
        (r"多了|增加|多出|升高|多收|多卖|涨了|增长", r"少了|减少|少收|少卖|降低|跌了|下降"),
        (r"加宽|宽了?|变宽", r"窄了?|变窄|收窄"),
        (r"增长|延长|长了|加长", r"缩短|变短|短了"),
        (r"调高|更高|高了|偏高", r"调低|更低|低了|偏低"),
        (r"发出|寄出|发货|送出|运出", r"收到|到货|签收|送达|运到"),
        (r"进站|入场|进入", r"出站|离场|离开"),
        (r"线上|网上|在线", r"线下|到店|现场办理"),
        (r"左边|向左|往左|左侧", r"右边|向右|往右|右侧"),
        (r"谷电|低谷|非高峰", r"峰电|高峰|峰值"),
        (r"免收|免费|免票|不收费", r"(?<!不)收费|付费|要付钱|(?<!不)收取"),
    )
)
_QTY = rf"(?:\d+(?:\.\d+)?|{value._NUM})"
_MASS = re.compile(
    rf"({_QTY})吨(?:零?({_QTY})公斤|(半)|([一二两三四五六七八九])(?=$|[,，。!?？！]))?"
)
_FAILED = re.compile(
    r"失败|未能|没能|没[按交发赶来找收做完到过开膨]|没有|尚未|不管用|(?:听|看|认|辨|查|找|算|验)不[清到见出准懂]"
)
_FORECAST = re.compile(r"预计|预期|预测|估计|目标|有望|争取|计划|打算")
_COMPLETED = re.compile(
    r"已经|(?:查|收|到|完|发|交|卖|办|签|寄|做|上)了|实际|还没|尚未|完成|上线了|已[经于]"
)


def _mass(m):
    with localcontext() as ctx:
        ctx.prec = len(m[0]) + 16
        kg = Decimal(value._amount(m[1])) * 1000
        if m[2]:
            kg += Decimal(value._amount(m[2]))
        elif m[3]:
            kg += 500
        elif m[4]:
            kg += Decimal(value._amount(m[4])) * 100
        return format(kg.normalize(), "f") + "公斤"


def _normalize(text):
    # Avoid interpreting a unit prefix as part of the amount, e.g. 十千瓦时.
    text = text.replace("千瓦时", "度").replace("千克", "公斤").replace("半吨", "500公斤")
    text = re.sub(
        rf"({value._NUM})点([零一二三四五六七八九]+)(?=吨)",
        lambda m: value._amount(m[1]) + "." + value._amount(m[2]),
        text,
    )
    text = text.replace("管不管用", "是否管用")
    text = re.sub(r"无需(?:支付|缴纳)|不用(?:付费|掏钱|花钱)", "免收", text)
    text = re.sub(r"(?:一大早|清早|早晨|早间)", "上午", text)
    text = re.sub(r"([昨今明])一早", r"\1天上午", text)
    text = text.replace("没能", "未能").replace("没交上", "未能提交")
    text = re.sub(r"另一(?=台|个|件|人)", "另", text)
    text = re.sub(r"([听看认辨查找算验])得不([清到见出准懂])", r"\1不\2", text)
    return _MASS.sub(_mass, text)


class Claim(value.Claim):
    def __init__(self, text, vector):
        t = _normalize(text)
        super().__init__(t, vector)
        self.text = text
        scope = re.sub("本(?=次|回|轮|批|期|届)", "这", text)
        scope = scope.replace("营收", "收入").replace("销售额", "收入")
        scope = re.sub("末(?=排|行|页|段|场|班|章)", "最后一", scope)
        scope = re.sub("首(?=排|行|页|段|场|班|章)", "第一", scope)
        self.axes = [set(pattern.findall(scope)) for pattern in _AXES]
        self.number_count = len(_NUMBER.findall(self.key))
        self.signs.extend(int(bool(a.search(t))) - int(bool(b.search(t))) for a, b in _OPPOSITES)
        self.accept = bool(_ACCEPT.search(text))
        self.offer = bool(_OFFER.search(text))
        self.suggest = self.planned or bool(_SUGGEST.search(text))
        self.decided = self.resolved or (self.accept and not _SUGGEST.search(text))
        self.explained = bool(_CAUSE.search(text))
        self.conditional = bool(_CONDITION.search(text))
        self.forecast = bool(_FORECAST.search(text))
        self.observed = bool(_COMPLETED.search(text)) and not self.forecast
        if self.decided:
            self.done = False
            self.committed = True
        self.neg |= bool(_FAILED.search(t.replace("有没有", "是否有")))
        self.personal |= self.offer and "我" in text and "我们" not in text and not self.suggest
        self.ask = bool(_ASK.search(text)) and not self.suggest
        self.addition = bool(_ADDITION.search(text))
        self.fragments = len(re.findall(r"[,，][^,，]{3}", text))
        self.core = _PARTICLES.sub("", _DISCOURSE.sub("", self.key))
        self.dated = bool(_DATE_DETAIL.search(text))
        self.amounts = set()
        self.recap = None
        if len(self.numbers) == 1 and len(self.key) <= 128:
            self.amounts = set(_AMOUNT.findall(_NUMBER.sub(_numeric, self.key)))
            core = re.sub(r"^(?:还?是|约有?|共计?|合计|总共|一共|还有|大约|有)+", "", self.core)
            if amount := _AMOUNT.fullmatch(_NUMBER.sub(_numeric, core)):
                self.recap = amount[0]
        self.cues = [bool(cue.search(text)) for cue in _EXTRA]


def encode_claims(texts):
    vectors = encoder.encode([value._canonical(_normalize(t)) for t in texts])
    return [Claim(t, v) for t, v in zip(texts, vectors)]


def role_features(unit):
    return np.r_[value.role_features(unit)[:-1], np.asarray(unit.cues) * 0.45, 1.0]


def conflict(a, b):
    return bool(
        value.conflict(a, b)
        or (a.decided and b.suggest and not b.decided)
        or (b.decided and a.suggest and not a.decided)
        or (a.ask != b.ask and not (a.suggest or b.suggest))
        or (a.dated != b.dated and bool(a.numbers) and bool(b.numbers))
        or (a.forecast and b.observed)
        or (b.forecast and a.observed)
        or any(x and y and x.isdisjoint(y) for x, y in zip(a.axes, b.axes))
        # Do not discard an expanded recommendation with a new condition or grounds.
        or (
            (a.suggest or b.suggest)
            and (a.explained != b.explained or a.conditional != b.conditional)
        )
    )


def pair_features(a, b, role_a, role_b, sim=None):
    x = value.pair_features(a, b, role_a, role_b, sim)
    # The length of a clause should not by itself compensate for weak similarity.
    x[13] *= max(0.0, min(x[0], 1.0))
    # A short restatement can be contained in a more detailed earlier
    # assertion. In the reverse direction the extra material may be new.
    compact = len(a.core) < len(b.core)
    covered = len(a.bigrams & b.bigrams) / max(1, len(a.bigrams))
    return np.r_[
        x[:-1],
        a.suggest != b.suggest,
        a.decided != b.decided,
        a.forecast != b.forecast,
        a.explained != b.explained,
        a.conditional != b.conditional,
        a.offer != b.offer,
        bool(a.codes) != bool(b.codes),
        a.number_count != b.number_count,
        a.addition and not b.addition,
        a.fragments > b.fragments,
        min(max(len(a.core), len(b.core)), 48) / 48,
        compact and len(b.core) >= len(a.core) * 1.5,
        covered if compact else 0,
        len(a.core) >= 4 and a.core in b.core,
        bool(a.numbers) and bool(b.numbers) and a.numbers != b.numbers,
        bool(a.numbers) and a.numbers == b.numbers and compact and len(a.core) <= 8,
        1.0,
    ]


def short_recap(current, history):
    """A brief numerical recap may omit a subject. Require one recent source."""
    if current.recap is None or current.ask or current.suggest:
        return None
    candidate = None
    for _, prior, role in islice(reversed(history), 4):
        if role == "other" or not prior.numbers:
            continue
        if (
            prior.ask
            or prior.suggest
            or prior.conditional
            or prior.trend
            or current.recap not in prior.amounts
            or candidate is not None
        ):
            return None
        candidate = prior
    return candidate


def predict(units, weights, history, start=0, *, speaker=None):
    return value.predict(
        units,
        weights,
        history,
        start,
        speaker=speaker,
        role_design=role_features,
        pair_design=pair_features,
        incompatible_pair=conflict,
        check_origin=True,
        recap=short_recap,
    )
