"""Synthetic Mandarin teaching and knowledge-sharing pairs. No external dependencies."""

import random
import re

# Topics are short noun phrases that can stand alone as session titles.
_TOPICS = {
    "天文科普": "月球背面 行星轨道 恒星光谱 日食原理 潮汐变化 星系碰撞 彗星轨迹 银河结构 月相变化 太阳黑子 星云成分 流星雨",
    "地理课堂": "沙丘迁移 冰川地貌 季风气候 河口沉积 火山岩 洋流分布 地图投影 地震波 山脉形成 城市热岛 板块运动 峡谷地形",
    "文学读书会": "人物塑造 叙事视角 伏笔设计 诗歌韵律 小说开头 对话节奏 散文意象 结尾留白 寓言结构 戏剧冲突 童话改编 古诗用典",
    "摄影教学": "人像布光 夜景曝光 街头摄影 镜头焦距 构图比例 景深控制 光圈选择 动态抓拍 色温调整 逆光拍摄 画面裁剪 黑白影调",
    "艺术访谈": "版画创作 陶瓷造型 水彩技法 壁画修复 木雕工艺 书法布局 油画肌理 石刻纹样 建筑色彩 剪纸艺术 海报设计 漆器装饰",
    "音乐讲座": "和声编排 节奏训练 民歌采集 戏曲唱腔 乐器音色 弦乐合奏 钢琴伴奏 即兴演奏 鼓点变化 曲式分析 舞台音响 旋律创作",
    "文化播客": "节气习俗 古城保护 园林布局 地方戏曲 民间传说 传统织造 乡土建筑 茶馆文化 方言演变 口述历史 纸张起源 古代交通",
    "职业培训": "会议记录 公开演讲 项目复盘 时间管理 知识整理 简历写作 客户沟通 需求分析 团队协作 合同归档 岗位交接 报表制作",
    "数学公开课": "函数图像 概率分布 分数运算 数列求和 向量运算 平面几何 圆周率 统计误差 单位换算 坐标变换 对称图形 立体几何",
    "自然观察课": "候鸟迁徙 潮间带 森林分层 岩石风化 沙漠植被 海岸侵蚀 雪花形状 河流水位 云层变化 昆虫拟态 湖泊结冰 树木年轮",
    "语言工作坊": "语音重音 连读现象 句型转换 比喻用法 口语表达 朗读停顿 词义辨析 段落衔接 同声传译 字幕翻译 语法纠错 新闻写作",
    "博物馆导览": "青铜器纹饰 唐代服饰 古籍装帧 陶器年代 玉器雕刻 钟表结构 钱币铸造 古船构造 印章篆刻 竹简保存 古代乐器 玻璃工艺",
}
_NUMBERS = ["三", "四", "五", "六", "七", "八", "九", "十", "十二", "十五"]
_DAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
_MATERIAL = ["讲义", "课件", "资料包", "手册", "补充材料", "参考资料", "笔记"]
_VIEWER = ["新手", "初学者", "第一次听的人", "刚入门的人", "新学员"]
_MEDIA = ["视频", "短片", "教学视频", "回放", "录像"]

# The two letters specify the left and right roles. True denotes equal meaning.
_ROLES = {"E": "evidence", "A": "action", "I": "insight", "P": "proposal", "O": "other"}
_PAIRS = [
    ("EE", True, "{t}这期节目有{n}位嘉宾", "参加{t}访谈的嘉宾共{n}人"),
    ("EE", True, "上周参加{t}讲座的有{n}人", "{t}讲座上周的到场人数是{n}人"),
    ("EE", True, "{t}的{m}到现在还没公开", "目前公众还看不到{t}的{m}"),
    ("EE", True, "主讲人把{t}留到了最后讲", "{t}是主讲人最后谈的一个话题"),
    ("EE", False, "{t}的{m}一共印了{n}份", "这次印了{k}份{t}的{m}"),
    ("EE", False, "{t}的{v}在{d}就上线了", "{b}才发布了{t}的{v}"),
    ("EE", False, "这周还没整理完{t}的笔记", "这周已经整理好了{t}的笔记"),
    ("EE", False, "{t}的入门课不收报名费", "{t}的进阶课免收报名费"),
    ("EE", False, "上期节目重点介绍了{t}", "上期节目主要讲的是{u}"),
    ("EE", False, "{t}的{v}已经配好了字幕", "{t}的{v}还缺最后一段字幕"),
    ("AA", True, "我会在{d}交出{t}的初稿", "{t}的第一版稿子由我{d}提交"),
    ("AA", True, "我们决定取消下周的{t}讲座", "我们确定不办下周那场{t}讲座了"),
    ("AA", True, "{t}的答疑环节我来主持", "我负责带大家进行{t}问答"),
    ("AA", False, "我定在{d}录制{t}的短片", "我会在{b}录{t}的短片"),
    ("AA", False, "我们决定保留{t}的现场演示", "我们已经决定取消{t}的现场演示"),
    ("II", True, "{t}术语太多让{a}听不懂", "{a}没听懂{t}是因为专业词太多"),
    ("II", True, "缺少实例让{t}显得太抽象", "{t}不够直观是因为没举例子"),
    ("II", True, "{t}讲得太快导致听众跟不上", "听众跟不上{t}是因为语速过快"),
    ("II", False, "图太小导致{t}的细节看不清", "光线太暗让人看不清{t}的细节"),
    ("II", False, "{t}内容重复才让听众走神", "听众分心是因为{t}的难度过高"),
    ("PP", True, "建议把{t}安排在最后一讲", "不如等到课程收尾再讲{t}"),
    ("PP", True, "{t}最好用一张图做总结", "能否把{t}的要点汇成一幅图"),
    ("PP", True, "建议给{a}单开一场{t}讲座", "不如就{t}专门给{a}讲一次"),
    ("PP", True, "最好删掉{t}里重复的例子", "建议在{t}课上去掉重复举的案例"),
    ("PP", False, "我建议先讲{t}再讲{u}", "不如把{u}放到{t}前面讲"),
    ("PP", False, "{t}的练习最好改为小组完成", "建议让每个人独立做{t}的练习"),
    ("EO", False, "{t}的{m}里有{n}个案例", "{t}的{m}里到底有几个案例？"),
    ("OE", False, "有人听过上次的{t}讲座吗？", "我听完了上次的{t}讲座"),
    ("EO", False, "{t}的线上报名昨天就结束了", "大家对{t}的报名情况怎么看？"),
    ("OE", False, "{t}那期节目现在能回看吗？", "现在可以回看整期{t}节目"),
    ("AO", False, "我会把{t}的问答整理成文", "说起{t}我也没什么要补充的"),
    ("OA", False, "谁负责校对{t}的{m}呢？", "{t}的{m}就由我负责校对"),
    ("IO", False, "{t}的例子太旧容易误导{a}", "反正我觉得{t}还挺有意思的"),
    ("OI", False, "为什么大家都没记住{t}呢？", "重点太散让人记不住{t}"),
    ("PO", False, "不妨把{t}的{v}剪成两段", "关于{t}的{v}还能说点什么呢？"),
    ("OP", False, "嗯那{t}这部分怎么讲好呢？", "我建议用一段动画引出{t}"),
    ("PO", False, "最好在{t}开讲前发放{m}", "这个{t}的安排我觉得挺好的"),
    ("OP", False, "{t}和{u}大家更喜欢哪个？", "我看可以把{t}和{u}放在一起讲"),
    ("OO", False, "{t}这个话题我就随便说说", "要说{t}我也不知道从哪儿说起"),
    ("OO", False, "{t}这方面还有人想问什么吗？", "嗯这个{t}确实值得好好聊聊"),
]


def generate(seed: int):
    """Yield up to 2,400 balanced pairs, unique even after number normalization."""
    rng = random.Random(seed)
    seen = set()
    scenes = list(_TOPICS)
    for _ in range(60):
        patterns = _PAIRS.copy()
        rng.shuffle(patterns)
        for roles, repeated, first, second in patterns:
            for _ in range(100):
                scene = rng.choice(scenes)
                t, u = rng.sample(_TOPICS[scene].split(), 2)
                n, k = rng.sample(_NUMBERS, 2)
                d, b = rng.sample(_DAYS, 2)
                values = {
                    "t": t,
                    "u": u,
                    "n": n,
                    "k": k,
                    "d": d,
                    "b": b,
                    "m": rng.choice(_MATERIAL),
                    "a": rng.choice(_VIEWER),
                    "v": rng.choice(_MEDIA),
                }
                left, right = first.format(**values), second.format(**values)
                keys = [re.sub(r"[\W一二三四五六七八九十]+", "", x) for x in (left, right)]
                if keys[0] != keys[1] and not seen.intersection(keys):
                    seen.update(keys)
                    yield scene, left, _ROLES[roles[0]], right, _ROLES[roles[1]], repeated
                    break
