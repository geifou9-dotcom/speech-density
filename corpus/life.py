"""Synthetic everyday utterance pairs. No recordings or personal details."""

import random
import re

# Topic, completed action, equivalent completion, base verb, objects, two
# synonymous causal conditions and two equivalent consequences.
_SCENES = [
    (
        "出行",
        "订好",
        "预订妥当",
        "预订",
        "返程机票 直达车票 湖边民宿 海景客房 观景包厢 景区门票 往返船票 接送车辆 山顶旅馆 旅游巴士",
        "临出发才订",
        "拖到最后才订",
        "选择会变少",
        "可选的就少了",
    ),
    (
        "网购",
        "退掉",
        "退回商家",
        "退回",
        "春季外套 黑色跑鞋 棒球帽 羊毛围巾 陶瓷茶具 双肩背包 碎花长裙 折叠雨伞 运动手表 蓝牙耳机",
        "拆掉吊牌再退",
        "去掉标签再退",
        "容易被拒收",
        "商家可能不收",
    ),
    (
        "健身",
        "练完",
        "训练完毕",
        "练习",
        "跳绳动作 热身操 平衡动作 瑜伽动作 拉伸动作 核心动作 伸展操 健身操 拳击步法 舞蹈动作",
        "空腹练",
        "饿着肚子练",
        "容易头晕",
        "可能会晕眩",
    ),
    (
        "家居",
        "洗净",
        "清洗干净",
        "清洗",
        "客厅窗帘 床单被套 浴室地垫 沙发罩 棉布桌布 椅子坐垫 靠枕外套 阳台纱帘 门口地毯 儿童床单",
        "没晾干就收",
        "还潮着就收起",
        "容易发霉",
        "可能长霉斑",
    ),
    (
        "园艺",
        "种好",
        "栽种完毕",
        "栽种",
        "薄荷苗 番茄苗 小葱苗 黄瓜苗 月季苗 草莓苗 辣椒苗 生菜苗 茄子苗 迷迭香苗 紫苏苗 罗勒苗",
        "挤在一起种",
        "密密地种上",
        "会影响通风",
        "空气不易流通",
    ),
    (
        "维修",
        "换好",
        "更换完毕",
        "更换",
        "水龙头 浴室花洒 厨房水管 洗手池软管 净水器滤芯 水箱浮球 淋浴软管 水表接头 水槽塞子 水壶密封圈",
        "没装紧",
        "没有拧紧",
        "容易漏水",
        "可能向外渗水",
    ),
    (
        "家庭",
        "收好",
        "收拾妥当",
        "收拾",
        "孩子的绘本 积木玩具 拼图卡片 宝宝衣服 画画用品 过冬衣物 备用毛巾 旅行用品 露营装备 旧相册",
        "混在一起放",
        "不分类存放",
        "找起来费劲",
        "用时很难找",
    ),
    (
        "烹饪",
        "煮好",
        "烹制完成",
        "煮",
        "红豆粥 小米粥 南瓜粥 杂粮粥 八宝粥 燕麦粥 绿豆汤 银耳汤 红枣粥 蔬菜粥 山药粥",
        "开大火煮",
        "火太旺时煮",
        "容易糊锅",
        "锅底容易烧焦",
    ),
    (
        "摄影",
        "拍好",
        "拍摄完毕",
        "拍摄",
        "日落照片 湖边合影 家庭合照 街景照片 毕业合照 旅行纪念照 节日合影 窗边人像 花园全景 海边风景",
        "手抖时拍",
        "拿不稳相机拍",
        "画面容易糊",
        "成像不够清晰",
    ),
    (
        "手作",
        "裁好",
        "裁剪完毕",
        "裁剪",
        "棉布衬里 拼布材料 纸质图样 印花布料 羊毛毡 彩色卡纸 裙子布料 外套里布 亚麻布料 窗帘布",
        "不量尺寸就裁",
        "没量过就剪",
        "容易浪费材料",
        "很可能费料",
    ),
]

# A pattern stores two ways of expressing the same proposition. Counterexamples
# use a different object or time, negate completion, or change speech act.
_EVIDENCE = [
    ("{past}我已经{done}了{obj}", "{obj}是我{past}{done}的"),
    ("{obj}到{past}还没{done}", "截至{past}我仍未{done}{obj}"),
    ("{past}我花了{cost}才{done}{obj}", "{past}{done}{obj}用了我{cost}"),
    ("{past}是姐姐帮我{done}的{obj}", "{obj}是姐姐{past}替我{done}的"),
    ("我{past}就把{obj}{done}了", "{past}{obj}就已经被我{done}了"),
    ("我{past}没来得及{verb}{obj}", "{past}我没赶上{verb}{obj}"),
    ("{past}弟弟一个人{done}了{obj}", "{obj}是弟弟{past}独自{done}的"),
    ("{past}我和家人一起{done}了{obj}", "{obj}是全家人{past}一起{done}的"),
    ("{obj}在{past}就已{alt}", "{past}就已经{done}{obj}了"),
    ("{past}我们没能{done}{obj}", "我们到{past}还没{done}{obj}"),
]
_ACTION = [
    ("我定了{future}亲自{verb}{obj}", "{obj}就由我{future}来{verb}"),
    ("我会在{future}之前{done}{obj}", "{obj}我保证{future}前{done}"),
    ("我们决定{future}一起{verb}{obj}", "{future}共同{verb}{obj}这事已定"),
    ("这次我负责{future}{verb}{obj}", "{future}{verb}{obj}的事我来办"),
    ("我答应{future}帮家里{verb}{obj}", "我答应家人{future}会帮忙{verb}{obj}"),
    ("我决定{future}不{verb}{obj}", "{future}我已经决定不{verb}{obj}了"),
    ("我会提醒姐姐{future}{verb}{obj}", "姐姐{future}{verb}{obj}的事我会提醒她"),
]
_PROPOSAL = [
    ("我建议{future}先{verb}{obj}", "{future}不妨先把{obj}{done}"),
    ("最好等到{future}再{verb}{obj}", "{obj}还是留到{future}再{verb}吧"),
    ("不如{future}一起{verb}{obj}", "建议大家{future}共同{verb}{obj}"),
    ("{future}让家人帮忙{verb}{obj}吧", "我建议请家里人{future}来{verb}{obj}"),
    ("{obj}最好在{future}前{done}", "建议赶在{future}之前{done}{obj}"),
    ("要不{future}就别{verb}{obj}了", "我觉得{future}不该{verb}{obj}"),
    ("{future}可以让姐姐{verb}{obj}", "要不把{future}{verb}{obj}的事交给姐姐"),
    ("咱们应该抽{cost}来{verb}{obj}", "不如留出{cost}专门{verb}{obj}"),
]
_INSIGHT = [
    ("{cause}{obj}{result}", "{obj}{result2}往往是因为{cause2}"),
    ("{obj}要是{cause}就{result}", "{cause2}{obj}的话{result2}"),
    ("我看{cause}{obj}的话{result}", "我猜{obj}{result2}是因为{cause2}"),
    ("{obj}之所以{result}是因为{cause}", "{cause2}{obj}的后果往往是{result2}"),
    ("按经验{cause}{obj}{result}", "从经验看{cause2}{obj}{result2}"),
    ("{cause}{obj}的风险是{result}", "{obj}若是{cause2}就{result2}"),
    ("{obj}一旦{cause}就{result}", "{cause2}{obj}时{result2}"),
]
_OTHER = [
    "说到{obj}我还真不好说",
    "关于{obj}你们怎么看呢",
    "{obj}这事最近怎么样了",
    "我刚才说到{obj}哪儿了",
    "说真的{obj}这事就那样吧",
    "要说{obj}我也说不明白",
    "那个{obj}的事大概就是这样",
    "大家对{obj}还有什么疑问",
    "聊到{obj}我就想到这个",
    "刚才聊的是不是{obj}来着",
    "关于{obj}我没什么可补充的",
    "你刚才提到的{obj}是怎么回事",
    "我觉得{obj}这事挺有意思",
    "反正{obj}这事也就这么回事",
    "我对{obj}这事没什么意见",
    "总之{obj}这事大家心里有数",
    "我也不太清楚{obj}怎么回事",
    "咱们说到{obj}了对不对",
    "那个关于{obj}的事情怎么说呢",
    "你说的{obj}我大概听明白了",
]
_POLARITY = {
    "evidence": [
        ("我{past}已经{done}了{obj}", "我{past}还没{done}{obj}"),
        ("{obj}在{past}就已{alt}", "截至{past}仍未{done}{obj}"),
    ],
    "action": [
        ("我决定{future}去{verb}{obj}", "我决定{future}不去{verb}{obj}"),
        ("我会在{future}{verb}{obj}", "我不会在{future}{verb}{obj}"),
    ],
    "proposal": [
        ("我建议{future}{verb}{obj}", "我不建议{future}{verb}{obj}"),
        ("最好{future}就把{obj}{done}", "最好{future}先别{verb}{obj}"),
    ],
}

_PATTERNS = {
    "evidence": _EVIDENCE,
    "action": _ACTION,
    "insight": _INSIGHT,
    "proposal": _PROPOSAL,
    "other": [(text, text) for text in _OTHER],
}
_PAST = [
    "昨天上午",
    "昨天下午",
    "前天晚上",
    "上周六",
    "上周日",
    "上个月",
    "上个周末",
    "今天早上",
    "今天中午",
    "这周一",
    "上周三",
    "上周五",
    "上周四",
    "昨天傍晚",
    "前天中午",
]
_FUTURE = [
    "明天上午",
    "明天下午",
    "后天傍晚",
    "下个周末",
    "下周三",
    "下周五",
    "本周日",
    "这周六",
    "今天下午",
    "今晚",
    "下个月",
    "下周二",
    "周末",
    "周六上午",
    "周日中午",
]
_COST = ["半小时", "二十分钟", "四十分钟", "一个小时", "十五分钟", "大半天", "两个小时", "十分钟"]


def generate(seed: int):
    """Yield deterministic independent text pairs without recycling either side."""
    rng = random.Random(seed)
    seen = set()
    for _ in range(20000):
        scene, done, alt, verb, items, cause, cause2, result, result2 = rng.choice(_SCENES)
        obj, second = rng.sample(items.split(), 2)
        left_role = rng.choices(list(_PATTERNS), weights=[26, 14, 20, 17, 23])[0]
        repeated = left_role != "other" and rng.random() < 0.44
        right_role = left_role
        if not repeated and rng.random() < 0.28:
            right_role = rng.choice([r for r in _PATTERNS if r != left_role])
        fields = {
            "done": done,
            "alt": alt,
            "verb": verb,
            "obj": obj,
            "cause": cause,
            "cause2": cause2,
            "result": result,
            "result2": result2,
            "past": rng.choice(_PAST),
            "future": rng.choice(_FUTURE),
            "cost": rng.choice(_COST),
        }
        left, right = rng.choice(_PATTERNS[left_role])
        left = left.format(**fields)
        if right_role != left_role:
            right = rng.choice(_PATTERNS[right_role])[1]
        elif not repeated and left_role in _POLARITY and rng.random() < 0.25:
            left, right = rng.choice(_POLARITY[left_role])
            left = left.format(**fields)
        elif not repeated:
            choices = [("obj", [second]), ("past", _PAST), ("future", _FUTURE), ("cost", _COST)]
            key, pool = rng.choice([(k, p) for k, p in choices if "{" + k + "}" in right])
            fields[key] = rng.choice([word for word in pool if word != fields[key]])
        right = right.format(**fields)
        if not (12 <= len(left) <= 21 and 12 <= len(right) <= 21):
            continue
        keys = {re.sub(r"[零一二两三四五六七八九十]+", "#", t) for t in (left, right)}
        if len(keys) < 2 or not seen.isdisjoint(keys):
            continue
        if rng.random() < 0.5:
            left_role, right_role, left, right = right_role, left_role, right, left
        seen.update(keys)
        yield scene, left, left_role, right, right_role, repeated
