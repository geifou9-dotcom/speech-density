"""Synthetic short Chinese utterances for public services and local industry."""

import random
import re

# Each site carries out the listed activities. Terms after / are alternate names.
_DOMAINS = [
    (
        "社区服务",
        "街道服务站 社区中心 邻里驿站 便民大厅 居委会 社区服务点",
        "上门助餐/送餐到家 家政预约/家政预订 旧物回收/废品回收 家电维修/电器修理 养老登记/养老备案 托育报名/托育登记",
    ),
    (
        "公共交通",
        "长途车站 客运中心 汽车总站 客运枢纽 城北车站 旅游客运站",
        "人工售票/窗口卖票 行李寄存/寄放行李 失物招领/遗失物认领 团体购票/集体买票 车票改签/改签车票 余票查验/余票查验",
    ),
    (
        "公益慈善",
        "公益中心 志愿站 慈善协会 爱心驿站 公益服务点 互助中心",
        "旧衣捐赠/旧衣捐献 义工招募/志愿者招募 物资发放/物资分发 旧书捐赠/旧书捐献 爱心义卖/慈善义卖 结对帮扶/结对援助",
    ),
    (
        "仓储物流",
        "中转仓 配送站 物流园 快递网点 分拨中心 集散仓",
        "退货入库/退件入仓 货物分拣/货品分拣 包裹签收/快件签收 异常件处理/问题件处理 大件寄送/大件寄递 货损理赔/货损赔付",
    ),
    (
        "农业生产",
        "农技站 农业合作社 村级服务站 农事中心 农资服务点 农业园区",
        "种苗发放/秧苗分发 农机租赁/农机出租 农技培训/农技教学 农膜回收/地膜回收 土壤检测/土质检验 灌溉预约/浇灌预约",
    ),
    (
        "门店运营",
        "百货商场 连锁超市 社区门店 购物中心 城南分店 商场服务台",
        "会员登记/会员注册 积分兑换/积分换礼 售后维修/售后修理 发票补开/补开发票 到店自提/门店取货 团购下单/团购订货",
    ),
    (
        "景区旅游",
        "景区服务站 游客中心 景区前台 古镇服务点 旅游驿站 景区接待处",
        "讲解预约/预订讲解 团体接待/团队接待 游客咨询/游客问询 门票预售/提前售票 轮椅租赁/轮椅租借 导览报名/导览登记",
    ),
    (
        "公共文化",
        "市图书馆 文化馆 社区书屋 文化中心 区图书馆 阅读空间",
        "讲座报名/讲座登记 读者办证/读者证办理 场地预约/场地预订 新书推介/新书推荐 亲子共读/亲子阅读 书画展览/书画展出",
    ),
]
_CAUSES = [
    ("人手不足", "人员短缺", "办理缓慢", "进度慢"),
    ("步骤过多", "流程繁琐", "排队过长", "等候太久"),
    ("指引不清", "说明模糊", "反复咨询", "重复问询"),
    ("设备老化", "机器老旧", "频繁中断", "多次停摆"),
    ("分工不清", "职责模糊", "互相推诿", "相互推责"),
    ("需求激增", "需求猛增", "业务积压", "任务堆积"),
    ("交接仓促", "交接匆忙", "记录遗漏", "漏记信息"),
    ("培训不足", "训练不够", "操作出错", "操作失误"),
]
_TIMES = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
_E, _A, _I, _P, _O = "evidence", "action", "insight", "proposal", "other"


def _pairs(rng):
    scene, places, tasks = rng.choice(_DOMAINS)
    site, second = rng.sample(places.split(), 2)
    (task, alias), (next_task, _) = (t.split("/") for t in rng.sample(tasks.split(), 2))
    time, later = rng.sample(_TIMES, 2)
    cause, reason, effect, result = rng.choice(_CAUSES)
    other_cause, _, _, _ = rng.choice([row for row in _CAUSES if row[0] != cause])
    amount, diff = rng.sample(
        ["三", "四", "五", "六", "七", "八", "九", "十", "十二", "十五", "二十"], 2
    )
    work = site + "的" + task
    # The first pool consists of paraphrases, the second covers close factual
    # edits, complementary speech acts and topic-related low-content replies.
    if rng.random() < 0.34:
        options = [
            (_E, f"{site}已恢复{task}服务", f"{alias}在{site}重新开放了"),
            (_E, f"{site}暂时停办了{task}", f"{alias}在{site}目前暂停"),
            (_E, f"{site}新增{amount}个{task}窗口", f"{site}多开了{amount}个{alias}柜台"),
            (_E, f"{work}只在上午开放", f"{site}仅限上午办理{alias}"),
            (_E, f"{work}目前免收手续费", f"去{site}办{alias}不用交手续费"),
            (_A, f"我{time}负责检查{work}记录", f"{work}台账由我{time}核查"),
            (_A, f"{site}决定延长{task}时间", f"{site}已定下要加长{alias}时段"),
            (_A, f"我来更新{work}指南", f"{site}那份{alias}说明由我修订"),
            (_I, f"{work}因{cause}而{effect}", f"{site}的{alias}{result}源于{reason}"),
            (_I, f"{task}环节的{cause}导致{effect}", f"{alias}出现{result}是因为{reason}"),
            (_I, f"{site}的{effect}主要源于{cause}", f"{reason}是{site}{result}的主因"),
            (_P, f"建议{site}给{task}加个专窗", f"{site}不妨为{alias}另设柜台"),
            (_P, f"{site}最好简化{task}手续", f"建议精简{site}的{alias}流程"),
            (_P, f"能否请{site}公开{task}进度", f"建议{site}公示{alias}办理进展"),
            (_P, f"我建议{site}公布{task}电话", f"{site}最好公开{alias}热线号码"),
        ]
        role, left, right = rng.choice(options)
        return scene, left, role, right, role, True
    options = [
        (_E, f"{site}有{amount}人负责{task}", _E, f"{site}有{diff}人负责{task}"),
        (_E, f"{work}每周开放{amount}小时", _E, f"{work}每周开放{diff}小时"),
        (_E, f"{site}已取消{task}预约限制", _E, f"{site}尚未取消{task}预约限制"),
        (_E, f"{work}需要本人到场", _E, f"{work}不需要本人到场"),
        (_E, f"{site}已调整{task}时间", _E, f"{second}已调整{task}时间"),
        (_E, f"{site}已公布{task}须知", _E, f"{site}已公布{next_task}须知"),
        (_A, f"我{time}会走访{site}的{task}团队", _A, f"我{later}会走访{site}的{task}团队"),
        (_A, f"我会把{task}反馈交给{site}", _A, f"我会把{task}反馈交给{second}"),
        (_I, f"{site}{effect}是因为{cause}", _I, f"{site}{effect}是因为{other_cause}"),
        (_I, f"{task}的{effect}和{cause}有关", _I, f"{task}的{effect}和{cause}无关"),
        (_P, f"建议{site}增加{task}人手", _P, f"建议{site}减少{task}人手"),
        (_P, f"{site}可以试试线上{task}", _P, f"{site}可以试试线上{next_task}"),
        (_E, f"{work}收到多次投诉", _A, f"我会核实{site}的{task}投诉"),
        (_I, f"{task}时{cause}容易造成{effect}", _P, f"建议{site}复盘{task}环节"),
        (_A, f"{site}已决定改进{task}流程", _P, f"不如先收集{site}的{task}意见"),
        (_E, f"{site}正在试行新版{task}流程", _O, f"说到{site}的{task}我也听说了"),
        (_E, f"{site}尚未发布{task}细则", _O, f"{work}这个事确实挺重要"),
        (_E, f"{work}已经改到二楼", _O, f"{work}最近怎么样了"),
        (_A, f"我会整理{site}这批{task}资料", _O, f"嗯我对{site}的{task}也很关心"),
        (_A, f"{site}决定启用新的{task}系统", _O, f"{work}大家都怎么看呢"),
        (_I, f"{site}的{cause}加重了{effect}问题", _O, f"怎么说呢{site}的情况挺复杂"),
        (_I, f"{work}{effect}多半是{cause}", _O, f"{site}办{task}可真不容易"),
        (_P, f"最好为{site}的{task}安排专人", _O, f"{work}值得好好琢磨"),
        (_P, f"建议{site}按月汇总{task}数据", _O, f"关于{site}的{task}还有人想说吗"),
        (_P, f"能否在{site}试行{task}轮班制", _O, f"反正{site}的{task}是这么回事"),
        (_O, f"那个{site}的{task}怎么说呢", _O, f"咱们还是聊聊{site}的{next_task}吧"),
        (_O, f"大家对{site}的{task}熟悉吗", _O, f"{site}的{next_task}我也不太好说"),
        (_O, f"{work}确实值得关注", _O, f"咱们对{site}的{task}怎么看"),
    ]
    lr, left, rr, right = rng.choice(options)
    if rng.random() < 0.5:
        left, lr, right, rr = right, rr, left, lr
    return scene, left, lr, right, rr, False


def generate(seed: int):
    """Yield distinct pairs in a reproducible random order."""
    rng = random.Random(seed)
    seen = set()
    numeric_pairs = set()
    for _ in range(5000):
        item = _pairs(rng)
        left, right = item[1], item[3]
        if left in seen or right in seen:
            continue
        if any(not 12 <= len(t) <= 21 for t in (left, right)):
            continue
        signature = tuple(sorted(re.sub("[三四五六七八九十二]+", "#", t) for t in (left, right)))
        if signature in numeric_pairs:
            continue
        numeric_pairs.add(signature)
        seen.update((left, right))
        yield item
