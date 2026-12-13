"""Reproducible synthetic workplace utterance pairs. All examples are fictional."""

from __future__ import annotations

import random
import re

# Each domain has its own team names, countable items, activities, documents,
# and bottlenecks with plausible consequences.
_DOMAINS = [
    (
        "软件运维",
        "运维组 开发组 值班组 技术部 平台组",
        "故障工单 超时请求 异常告警 用户投诉 错误报告 访问记录",
        "故障排查 系统升级 机房迁移 日志清理 数据恢复 容量评估 接口联调 服务切换",
        "排障手册 复盘报告 值班表 容灾方案 上线清单 变更记录",
        "日志缺失/定位慢 流量突增/服务超时 缓存失效/查询变慢 配置冲突/启动失败 人手不足/修复慢",
    ),
    (
        "销售跟进",
        "销售部 客户组 渠道部 商务组 区域经理",
        "询价单 试用申请 客户留言 续约申请 采购意向 报价单",
        "客户回访 门店走访 渠道招商 产品路演 商务洽谈 合同续签 样品展示 客户培训",
        "报价表 合同草案 客户名单 走访记录 产品目录 续签方案",
        "报价偏高/丢单 回访太晚/客户流失 预算收紧/订单减少 演示太长/客户分心 样品缺货/签约推迟",
    ),
    (
        "项目管理",
        "项目组 策划组 产品部 交付组 设计组",
        "变更申请 需求单 反馈意见 风险提示 设计提案 修改意见",
        "项目立项 需求评审 进度复盘 方案汇报 交付验收 原型评审 任务拆分 排期协调",
        "进度表 立项书 设计稿 风险清单 需求文档 任务清单",
        "需求反复/项目延期 目标模糊/返工 分工不明/进度落后 范围扩大/成本上升 人员变动/交接慢",
    ),
    (
        "招聘面试",
        "招聘组 人事部 用人部门 面试组 校招组",
        "求职简历 录用通知 面试邀请 入职申请 自荐信 内推申请",
        "简历筛选 校园宣讲 技术面试 入职培训 实习生招募 薪酬沟通 背景核实 招聘复盘",
        "岗位说明 面试提纲 校招简章 录用名单 评分表 入职手册",
        "薪酬偏低/拒签 流程冗长/人才流失 通知太晚/缺席 地点偏远/到场率低 门槛太高/报名少",
    ),
    (
        "财务核算",
        "财务部 核算组 审计组 出纳组 结算组",
        "报销单 付款凭证 采购发票 退款申请 结算单 预算申请",
        "费用核算 年度审计 预算编制 月末结账 账目核对 发票查验 成本分析 资产清查",
        "报销指南 预算表 科目清单 审计报告 费用明细 资产台账",
        "凭证不全/报销被退 科目填错/账目不符 汇率波动/成本增加 录入重复/金额偏高 审批积压/付款慢",
    ),
    (
        "质量检验",
        "品控部 检验组 生产部 质量组 车间主任",
        "检验报告 返修单 不良记录 抽查记录 异常通报 复检申请",
        "来料抽检 成品复检 设备校准 缺陷分析 工艺验证 样品检测 质量复盘 包装检查",
        "检验标准 抽检方案 缺陷清单 质量月报 检查表 操作指南",
        "温度过高/外壳变形 尺寸偏差/装配失败 抽样太少/漏检 设备磨损/精度下降 包装破损/退货",
    ),
    (
        "物流仓储",
        "物流部 仓储组 调度室 配送组 运营部",
        "出库单 签收记录 补发申请 退货单 调拨单 破损报告",
        "仓库盘点 线路调整 库位整理 货物交接 库存核查 车辆调度 运费结算 分拣培训",
        "装箱清单 运输方案 配送路线图 库存表 调度计划 仓储月报",
        "路面积水/配送延误 标签脱落/错发 库位不足/入库慢 地址不详/退件 车辆不足/货物积压",
    ),
    (
        "内容运营",
        "编辑部 运营组 宣传部 策划部 品牌组",
        "读者来信 投稿申请 更正请求 用户反馈 活动报名 合作邀约",
        "选题讨论 直播彩排 栏目改版 专题策划 读者调研 活动预热 短片拍摄 稿件审核",
        "选题表 活动文案 直播脚本 栏目大纲 拍摄计划 宣传海报",
        "标题含糊/点击少 开头拖沓/观众流失 画面卡顿/观看量下降 时间冲突/报名少 审稿太慢/发布推迟",
    ),
]

# Paired roles are shorthand local to the templates below.
_ROLES = {"e": "evidence", "a": "action", "i": "insight", "p": "proposal", "o": "other"}
_PATTERNS = [
    # Matching propositions. Some use reversed perspectives or negation.
    ("ee", True, "{team}{past}收到了{n}份{doc}", "{past}送到{team}的{doc}一共{n}份"),
    ("ee", True, "{task}没能在{past}按时结束", "原定{past}完成的{task}超时了"),
    ("ee", True, "{past}{team}把{doc}退回来了", "{doc}在{past}被{team}打了回来"),
    ("aa", True, "我定了{future}启动{task}", "{task}的开始时间我敲定在{future}"),
    (
        "ii",
        True,
        "{period}的{effect}多半是{cause}造成的",
        "我看{cause}才是{period}{effect}的主要原因",
    ),
    ("pp", True, "能不能让{team}先过一遍{doc}", "{doc}不妨先交给{team}把把关"),
    ("pp", True, "{place}的{task}最好分{n}批进行", "要不把{place}的{task}拆成{n}批来做"),
    # Close negatives differ in quantity, time, source, scope or stance.
    ("ee", False, "{past}一共登记了{n}{unit}{item}", "{past}登记在册的{item}有{m}{unit}"),
    ("ee", False, "{team}{past}已经确认了{doc}", "{peer}{past}也确认过{doc}"),
    ("ee", False, "{task}在{past}还没开始", "到了{later}{task}已经开始了"),
    ("aa", False, "{team}决定{future}暂停{task}", "{team}决定{next}恢复{task}"),
    ("ii", False, "{period}{effect}恐怕跟{cause}关系很大", "我不觉得{cause}能解释{period}{effect}"),
    ("pp", False, "{doc}可以请{team}来起草", "起草{doc}这事还是交给{peer}吧"),
    # Different kinds of information and low-value replies.
    ("io", False, "{cause}可能是{period}{effect}的诱因", "{period}怎么又提起{cause}这个事了"),
    (
        "oi",
        False,
        "对{period}{effect}这事大伙儿怎么看",
        "照我看{period}{effect}和{cause}脱不了干系",
    ),
    ("ao", False, "我保证{future}把{doc}发给{team}", "那{team}对{doc}还有什么想说的吗"),
    ("oa", False, "{place}的{task}这事到底归谁管啊", "{team}已经决定接手{place}的{task}"),
    ("op", False, "{team}说的{task}是什么情况", "搞{task}之前最好先听听{team}的意见"),
    ("po", False, "建议{future}专门开个会讨论{doc}", "{future}讨论{doc}这个事情嘛反正挺重要的"),
    ("oo", False, "说到{place}的{task}我觉得还得重视起来", "{place}的{task}这块大家还有啥要补充的"),
]
_MEASURES = [
    "份条条起份条",
    "份份条份份份",
    "份份条条份条",
    "份份份份封份",
    "份份张份份份",
    "份份条条份份",
    "份条份份份份",
    "封份条条份份",
]
_TIMES = [
    ("昨天", "今天"),
    ("周一", "周二"),
    ("上周", "本周"),
    ("上午", "下午"),
    ("上个月", "这个月"),
    ("周三", "周四"),
    ("上季度", "本季度"),
]
_DEADLINES = [
    ("明早", "后天"),
    ("周二", "周五"),
    ("下周一", "下周三"),
    ("月底", "下月初"),
    ("明年三月", "明年五月"),
    ("明天下午", "下周末"),
    ("今晚", "明天一早"),
]
_PLACES = ["总部", "分部", "华南区", "华东区", "西区", "北区", "新园区"]
_PERIODS = ["本月", "上周", "上季度", "去年底", "最近", "这两天", "今年初", "前阵子"]
_NUMBERS = ["三", "四", "五", "六", "七", "八", "九", "十", "十二", "十五"]


def generate(seed: int):
    """Yield seeded pairs, deduplicating both sides even after deleting numerals."""
    rng = random.Random(seed)
    seen = set()
    for _ in range(450):
        patterns = _PATTERNS.copy()
        rng.shuffle(patterns)
        for roles, same, left, right in patterns:
            domain = rng.randrange(len(_DOMAINS))
            scene, teams, items, tasks, docs, causes = _DOMAINS[domain]
            team, peer = rng.sample(teams.split(), 2)
            item_id = rng.randrange(6)
            cause, effect = rng.choice(causes.split()).split("/")
            past, later = rng.choice(_TIMES)
            future, next_time = rng.choice(_DEADLINES)
            n, m = rng.sample(_NUMBERS, 2)
            slot = {
                "team": team,
                "peer": peer,
                "item": items.split()[item_id],
                "unit": _MEASURES[domain][item_id],
                "task": rng.choice(tasks.split()),
                "doc": rng.choice(docs.split()),
                "cause": cause,
                "effect": effect,
                "past": past,
                "later": later,
                "future": future,
                "next": next_time,
                "n": n,
                "m": m,
                "period": rng.choice(_PERIODS),
                "place": rng.choice(_PLACES),
            }
            a, b = left.format_map(slot), right.format_map(slot)
            keys = {re.sub(r"[一二三四五六七八九十]", "", s) for s in (a, b)}
            if len(keys) != 2 or keys & seen:
                continue
            seen.update(keys)
            yield scene, a, _ROLES[roles[0]], b, _ROLES[roles[1]], same
