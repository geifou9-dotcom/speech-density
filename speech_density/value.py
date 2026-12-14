"""Local information type and paraphrase models. Pure NumPy, no teacher at runtime."""

from __future__ import annotations

import json
import re
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import encoder
from .meaning import Unit, _numeric, features, incompatible

VERSION = 2
PREVIOUS = Path(__file__).with_name("semantic-v2.json")
DEFAULT = Path(__file__).with_name("context-v1.json")
ROLES = ("evidence", "action", "insight", "proposal", "other")
KINDS = dict(zip(ROLES, ("fact", "fact", "opinion", "opinion", "other")))
VALUES = dict(zip(ROLES, (1.0, 1.2, 1.1, 0.8, 0.0)))

# These cues are features, not rules assigning a quality score.
_CUES = tuple(
    re.compile(pattern)
    for pattern in (
        r"决定|敲定|确定由|拍板|确认由|说定|就定|定于|定在|已定|定了|定下|安排了|改为|通过了.{0,8}方案",
        r"承诺|答应|我(?:们)?(?:来|负责|会(?!选|觉得)|这就|打算|准备|保证|去|将|马上)|交给我|由我|我管",
        r"负责|归.{1,6}(?:来|管|处理|做)|由.{1,6}(?:来|负责)|分派|由我|归我|将[在于由]|将会|分工|计划|交给",
        r"(?:明天|明[早晚]|下周|周[一二三四五六日])[^。]{0,8}(?:会|我|咱|前|去|要)",
        r"建议|提议|最好|不如|应该|要不|不妨|优先|推荐|不建议|应当|何不|可以(?:先|试|让|把|请|考虑)|试试",
        r"先.{1,15}(再|吧)|吧[!?。]*$|能不能让|咱们|要不要|干脆|比较好",
        r"太.{1,5}才|是怕|才使|主要是|之所以|关键在|原因|导致|造成|引起|源于|因为|由于|所以|说明|意味着|反映|有关|关系|致使|才会|才让|结果是|影响|得益于|多半|很可能|是被|怪不得",
        r"认为|我看|担心|判断|我猜|在我看来|我估计|我觉得|恐怕|容易|可能|看来|更合适|更划算",
        r"已[经于有在]|[了过]。?$|收到|达[到成]|完成|出[现了]|增加|目前|现在|尚未|正在|实际|截至|共计|共有",
        r"怎么样|什么|怎么|多少|几[时点个天次]|谁|哪里|哪儿|有没有|为什么|[吗呢呀嘛啊]\??$|\?$",
        r"很重要|挺好|挺有|真不错|这个事情|就这样|没意见|没问题|我觉得很好|值得.{0,4}聊|回头再说|再看看|以后再说|感谢|谢谢|知道了",
        r"^(嗯+|啊+|好的?|对+|哦+|是的?|这个|那个|不错|收到|行|确实|明白了?|行吧|懂了|没错|同意)[!。]*$",
    )
)


def role_features(unit):
    cues = [bool(pattern.search(unit.text)) for pattern in _CUES]
    return np.r_[features(unit.text, unit.vector), np.array(cues) * 0.48, 1.0]


# Normalize quantities before encoding. The UI and role cues retain the full wording.
_NUM = r"[零一二两三四五六七八九十百千]+"
_DURATION = re.compile(rf"(\d+(?:\.\d+)?|{_NUM})(个?小时|分钟|分(?=半)|秒钟?)(半)?")
_COMPOUND = re.compile(rf"({_NUM}|\d+)个?小时(?:零|又)?({_NUM}|\d+)(?:分钟|分)")
_CLOCK = re.compile(rf"({_NUM}|\d{{1,2}})(?:点(半|(?:{_NUM}|\d{{1,2}})分)|:(\d{{2}})(?!\d))")
_DATE = re.compile(rf"({_NUM}|\d{{1,2}})月({_NUM}|\d{{1,2}})[日号]")
_MAGNITUDE = re.compile(r"(\d+(?:\.\d+)?)(千|万|亿)(?![千万元亿]*[零一二三四五六七八九\d])")
_SCALES = {"千": 1000, "万": 10000, "亿": 100000000}
_DECIMAL = re.compile(
    rf"({_NUM})点([零一二三四五六七八九]+)(?=%|元|万|亿|倍|公斤|公里|小时|分钟|秒)"
)
_SYMBOLS = re.compile(r"[零一二三四五六七八九]")
_HALF = re.compile(rf"(\d+|{_NUM})([个只名位件台家人份][^，。；!?]{{0,6}}?)有一半")
_UNIT = re.compile(
    r"(?<=[零一二两三四五六七八九十百千万亿\d])(?:毫秒|秒|星期|天|美元|元|人|单|家|件|台|公里|米|公斤|吨|度|毫升|升|笔|页|票|辆|套)"
)


def _amount(word):
    return _numeric(re.match(r".+", word))


def _scale(n, factor, half=False):
    # Keep all digits of long identifiers. Rounding could collapse two different claims.
    with localcontext() as ctx:
        ctx.prec = len(n) + 16
        x = (Decimal(n) + (Decimal("0.5") if half else 0)) * factor
        return format(x.normalize(), "f")


def _duration(m):
    scale = 3600 if "时" in m[2] else 60 if "分" in m[2] else 1
    return _scale(_amount(m[1]), scale, bool(m[3])) + "秒"


def _clock(m):
    h = int(_amount(m[1]))
    minute = m[2] or m[3]
    n = 30 if minute == "半" else int(_amount(minute.removesuffix("分")))
    if h > 24 or n > 59:
        return m[0]
    return f"{h}点{n}分" if n else f"{h}点"


def _canonical(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    text = _DECIMAL.sub(lambda m: _amount(m[1]) + "." + _SYMBOLS.sub(_numeric, m[2]), text)
    text = _MAGNITUDE.sub(lambda m: _scale(m[1], _SCALES[m[2]]), text)
    text = re.sub(
        rf"({_NUM}|\d+)个半小时", lambda m: _scale(_amount(m[1]), 3600, True) + "秒", text
    )
    text = re.sub(
        r"((?:周|星期|礼拜)[一二三四五六日天1-7])(?=[\d一二三四五六七八九十])", r"\1 ", text
    )
    text = re.sub(r"不(?:用交|收取)(?=.{0,6}(?:费|钱|款|金|元))", "免收", text)
    text = _CLOCK.sub(_clock, text)
    text = _COMPOUND.sub(
        lambda m: str(int(_amount(m[1])) * 3600 + int(_amount(m[2])) * 60) + "秒", text
    )
    text = text.replace("半小时", "三十分钟").replace("半个小时", "三十分钟")
    text = _DURATION.sub(_duration, text)
    text = re.sub(r"一个月(?=要付|租金|要交|收费|的租金)", "每月", text)
    text = re.sub(r"((?:每|隔).{1,8}(?:天|周|年|月).{1,8})一次(?=。?$)", r"\1", text)
    text = _HALF.sub(lambda m: m[1] + m[2] + "有" + _scale(_amount(m[1]), Decimal("0.5")), text)
    for a, b in (
        ("今儿", "今天"),
        ("昨儿", "昨天"),
        ("明儿", "明天"),
        ("今日", "今天"),
        ("昨日", "昨天"),
        ("明日", "明天"),
        ("早上", "上午"),
        ("午后", "下午"),
        ("夜里", "晚上"),
        ("夜间", "晚上"),
        ("今晚", "今天晚上"),
        ("本星期", "本周"),
        ("上个月", "上月"),
        ("这个月", "本月"),
        ("下个月", "下月"),
        ("免费", "免收"),
        ("不收费", "免收"),
        ("有没有", "是否有"),
        ("能不能", "是否能"),
        ("是不是", "是否是"),
        ("块钱", "元"),
    ):
        text = text.replace(a, b)
    return text


# A change of these slots can reverse a claim while leaving nearly all words intact.
_OPPOSITES = tuple(
    (re.compile(a), re.compile(b))
    for a, b in (
        (r"赞成|支持|同意|批准|接受|允许", r"反对|否决|拒绝|禁止|驳回|不赞成|不同意|不支持|不允许"),
        (r"开放|启用|开启|开通|营业|恢复|启程|解封", r"关闭|停用|停运|暂停|取消|封闭|停业|停航"),
        (r"盈利|赚钱|盈余|赢利", r"亏损|亏了|赔钱"),
        (r"提前|提早", r"推迟|延后|延期|延迟"),
        (r"已经|完成了|收到|通过了|达标了|成功了", r"还没|尚未|仍未|失败|未能|没能|尚缺"),
        (r"之前|以前|早于", r"之后|以后|晚于"),
        (r"超过|高于|大于|多于|至少", r"不足|低于|小于|少于|至多"),
        (r"同比", r"环比"),
        (r"新增|新注册|引入|入职|入库", r"流失|注销|离职|出库"),
        (r"延误|晚到|迟到|晚了", r"准时|正点|准点|按时"),
        (r"早班|早场", r"午班|晚班|午场|晚场"),
        (r"增加|增长|上涨|减少|下降|降低", r"总计|总数|仍是|共计|一共"),
        (r"通过|批准|同意", r"拒批|否决|拒绝|驳回"),
        (r"前面|前头|之前", r"后面|后头|之后"),
        (r"无关|没关系|没有关系|无关联", r"有关|导致|造成|引起|因为|才会"),
        (r"押金|定金|保证金", r"租金|月租|房租|尾款"),
        (
            r"(?:增加|提高|上涨|下降|减少|降低|增长)了",
            r"增至|升至|降至|涨到|降到|(?:增加|提高|上涨|下降|减少|降低|增长)到",
        ),
        (r"收入|营收|销售额", r"利润|净利|支出"),
    )
)
_PERSON = re.compile(
    r"(?:小|老)[赵钱孙李周吴郑王冯陈蒋沈韩杨张刘何许夏林马胡黄郭朱罗宋徐高唐邓谢魏冉杜曹梁方董段江白丁明红华强刚敏勇芳]"
)
_PLACES = re.compile(r"[东西南北](?:门|区|站|口|楼|侧|边|岸|路|线|城)")
_NEGATED = re.compile(
    r"并不|不再|不[做去收发退开换给交派卖安排同赞认提推增减涨降对补签买付修换准愿提停办]|没[收到有完退通做交开发去写]|尚未|拒绝|取消|失败"
)
_RESOLVED = re.compile(r"决定|敲定|承诺|已定|说定|拍板|定下|定了|就定|已确认|正式确定|已安排")
_PROPOSED = re.compile(r"建议|提议|最好|不妨|不如|要不|应该|应当|推荐|试试")
_COMMIT = re.compile(
    r"我(?:们)?(?:会(?!选|认为|觉得)|负责|保证|承诺|来|这就|将|答应|打算)|由我|交给我|归我|负责|分工|将于|承诺|拍板"
)
_DONE = re.compile(
    r"已经|完成了|正式上线|成功了|发出了|发布了|提交了|[已刚](?:经|提交|完成|交付|安排|上[线架]|发布|确认)"
)
_CODES = re.compile(r"(?<![a-z])[a-z](?:[a-z0-9-]{0,15})(?![a-z])")
_DENIAL = re.compile(r"并不|并非|尚未|还没|没有|未能|不|没|未")
_BIGRAM = re.compile(r"(?=(..))")


class Claim(Unit):
    """Precompute the attributes used against the last 128 items, once per clause."""

    def __init__(self, text, vector):
        t = _canonical(text)
        super().__init__(t, vector)
        self.text = text
        self.measures.update(_UNIT.findall(t))
        self.negated_action = set(
            re.findall(
                r"不(安排|同意|赞成|推荐|支持|认可|提交|通过|批准|发放|接受|更新|采用|允许|开放|启动|关闭|增加|减少|延长|推迟|[做去收发退开换给交派卖涨降补签买付修停办])",
                t,
            )
        )
        self.without_denial = _DENIAL.sub("", self.key)
        self.speaker = None
        self.dates = {tuple(int(_amount(x)) for x in m.groups()) for m in _DATE.finditer(t)}
        self.codes = set(_CODES.findall(t))
        self.bigrams = set(_BIGRAM.findall(self.key))
        self.person = set(_PERSON.findall(t))
        self.places = {m[0].replace("边", "侧") for m in _PLACES.finditer(t)}
        self.negated = bool(_NEGATED.search(t))
        self.resolved = bool(_RESOLVED.search(t))
        self.planned = bool(_PROPOSED.search(t))
        self.committed = self.resolved or bool(_COMMIT.search(t))
        self.personal = self.committed and bool(re.search("我(?!们)", t)) and not self.planned
        self.done = bool(_DONE.search(t)) and not self.committed
        self.signs = [int(bool(a.search(t))) - int(bool(b.search(t))) for a, b in _OPPOSITES]


def encode_claims(texts):
    vectors = encoder.encode([_canonical(t) for t in texts])
    return [Claim(t, v) for t, v in zip(texts, vectors)]


def conflict(a, b):
    return bool(
        incompatible(a, b)
        or (a.key != b.key and (a.without_denial == b.key or b.without_denial == a.key))
        or (a.person and b.person and a.person.isdisjoint(b.person))
        or (a.places and b.places and a.places.isdisjoint(b.places))
        or any(x in b.key for x in a.negated_action - b.negated_action)
        or any(x in a.key for x in b.negated_action - a.negated_action)
        or (a.dates and b.dates and a.dates != b.dates)
        or (a.codes and b.codes and a.codes.isdisjoint(b.codes))
        or (a.planned and b.committed and not b.planned)
        or (b.planned and a.committed and not a.planned)
        or (a.committed and b.done)
        or (b.committed and a.done)
        or (a.personal and b.person and not a.person)
        or (b.personal and a.person and not b.person)
        or (a.personal and b.personal and a.speaker != b.speaker)
        or any(x * y < 0 for x, y in zip(a.signs, b.signs))
    )


def _jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def pair_features(a, b, role_a, role_b, sim=None):
    if sim is None:
        sim = float(a.vector @ b.vector)
    short, long = sorted((len(a.key), len(b.key)))
    both_numbers = bool(a.numbers and b.numbers)
    same_numbers = both_numbers and sorted(a.numbers) == sorted(b.numbers)
    return np.asarray(
        [
            6 * (sim - 0.65),
            2 * _jaccard(a.chars, b.chars),
            2 * _jaccard(a.bigrams, b.bigrams),
            short / max(long, 1),
            a.planned != b.planned,
            a.resolved != b.resolved,
            bool(a.numbers) != bool(b.numbers),
            same_numbers,
            bool(a.periods) != bool(b.periods),
            bool(a.slot) != bool(b.slot),
            a.negated != b.negated,
            a.completed != b.completed,
            bool(a.trend) != bool(b.trend),
            min(short, 18) / 18,
            role_a == role_b,
            KINDS[role_a] == KINDS[role_b],
            1.0,
        ]
    )


@lru_cache(maxsize=4)
def load_weights(path: Path):
    obj = json.loads(path.read_text(encoding="utf8"))
    return parse_weights(obj, VERSION, Claim, role_features, pair_features)


def parse_weights(obj, version, claim, role_design, pair_design):
    if (
        not isinstance(obj, dict)
        or obj.get("version") != version
        or obj.get("encoder") != encoder.MODEL_ID
        or obj.get("roles") != list(ROLES)
    ):
        raise ValueError("信息价值模型版本、编码器或类别不匹配")
    role = np.asarray(obj.get("role_weights"), dtype=float)
    pair = np.asarray(obj.get("pair_weights"), dtype=float)
    dummy = claim("", np.zeros(encoder.DIMENSION))
    if (
        role.shape != (len(role_design(dummy)), len(ROLES))
        or pair.shape != pair_design(dummy, dummy, "other", "other").shape
        or not np.isfinite(role).all()
        or not np.isfinite(pair).all()
    ):
        raise ValueError("信息价值模型参数无效")
    return role, pair


def predict(
    units,
    weights,
    history,
    start=0,
    *,
    speaker=None,
    role_design=role_features,
    pair_design=pair_features,
    incompatible_pair=conflict,
    check_origin=False,
    recap=None,
):
    role_weights, pair_weights = weights
    results = []
    for i, u in enumerate(units, start):
        u.speaker = speaker
        role = ROLES[int(np.argmax(role_design(u) @ role_weights))]
        match, origin = None, role
        best = 0.0
        original = None
        anchor = recap(u, history) if recap and role != "other" else None
        if role != "other":
            for idx, v, prior in history:
                if prior == "other":
                    continue
                # An intermediary may have omitted the qualifier that separates
                # two different claims. Keep at most one original per candidate.
                root = getattr(v, "original", None) if check_origin else None
                if root is not None and incompatible_pair(u, root):
                    continue
                if u.key and u.key == v.key and not incompatible_pair(u, v):
                    original = root or v
                    match, origin = idx, prior
                    break
                sim = float(u.vector @ v.vector)
                if sim < 0.55 or incompatible_pair(u, v):
                    continue
                if v is anchor and sim >= 0.65:
                    match, origin, original = idx, prior, root or v
                    break
                score = float(pair_design(u, v, role, prior, sim) @ pair_weights)
                if score > best:
                    best, match, origin = score, idx, prior
                    original = root or v
            role = origin
        if check_origin:
            u.original = original
        history.append((i if match is None else match, u, role))
        results.append(
            {
                "id": i,
                "kind": KINDS[role],
                "role": role,
                "duplicate_of": match,
                "value_weight": VALUES[role] if match is None else 0.0,
            }
        )
    return results
