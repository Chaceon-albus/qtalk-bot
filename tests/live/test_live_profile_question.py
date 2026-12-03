"""档案题（`routing.PROFILE_INSTRUCTIONS`）的实测：一组固定的用户消息，看决策模型判「要不要更新档案」判得对不对。
访问真实网络、会计费，默认不运行。

征得同意后这样运行（密钥从 `.env` 读，不会被打印；`-s` 才看得到记录）：

    uv run --env-file .env pytest -m live -s tests/live/test_live_profile_question.py -k openai

决策请求用运行时的 `Router.select()` 拼出，实测的条件是固定的：候选模型有两个，所以每条都有选模型那道题；有历史的
用例给一个已有话题作候选（临时标题按 `topics.provisional_title()` 取第一条用户消息，历史都归在这个话题），所以加了
话题题；档案题带用例里的现有档案。P13 只有语音的转写文字：OpenAI 的决策本来只收文字，Gemini 的决策在运行时还会带上
原声，这里不带。时限放宽到 30 秒（运行时是 `[decisions].timeout_seconds`），这里只看判断、不看耗时。每条用例只发
一次：OpenAI 的决策对同样的输入，两次给出的概率完全相同（2026-12-03 实测）。模型名默认取两家的决策模型，可以用
`QTALK_LIVE_OPENAI_DECISION_MODEL`、`QTALK_LIVE_GEMINI_DECISION_MODEL` 改；缺少某家的密钥时跳过那一家。每家 60 次
决策调用。

用例的编号：P 应当更新、N 不应更新，用来调整题面；H 没有用于调整题面，用来检验；? 是说法本身含糊的，只看不算对错。
打印每条用例的编号与简述、「是」的概率（不低于 `DEFAULT_PROFILE_THRESHOLD` 就会更新档案）与判错的标记，最后列出两组
各判对几条、判错的与没拿到概率的用例（没拿到概率的不计入判对判错）。断言只守流程走通（至少拿到一次概率）：判得
怎样由人看，结果记在 docs/design/memory.md 的「档案题的实测」。用例都是虚构的，不含用户数据。
"""

import asyncio
import os
from dataclasses import dataclass

import pytest

from qtalk_bot.config import (
    DEFAULT_PROFILE_THRESHOLD,
    DecisionSettings,
    ModelSettings,
    TopicSettings,
)
from qtalk_bot.journal import HistoryEntry
from qtalk_bot.llm import Provider, Role
from qtalk_bot.llm.decisions import DecisionModel
from qtalk_bot.llm.gemini_decisions import DEFAULT_MODEL as GEMINI_DEFAULT
from qtalk_bot.llm.gemini_decisions import GeminiDecisionModel
from qtalk_bot.llm.gemini_interactions import create_client as create_gemini_client
from qtalk_bot.llm.openai_decisions import DEFAULT_MODEL as OPENAI_DEFAULT
from qtalk_bot.llm.openai_decisions import OpenAIDecisionModel
from qtalk_bot.llm.openai_responses import create_client as create_openai_client
from qtalk_bot.routing import PROFILE_UPDATE, Router, TopicOption, TopicQuery
from qtalk_bot.topics import provisional_title

pytestmark = pytest.mark.live

TIMEOUT_SECONDS = 30.0
CONCURRENCY = 8

# 选模型那道题的两个选项，照 config.example.toml。
MODELS = [
    ModelSettings(
        name="sol",
        provider=Provider.OPENAI,
        model="gpt-6.2-sol",
        default=True,
        description="用户想办成一件事：查资料、写代码、分析、做计划或做决定、翻译与写作、画图或改图、设提醒、"
        "查看或忘掉记忆；拿不准时选这个",
    ),
    ModelSettings(
        name="hydrogen",
        provider=Provider.GEMINI,
        model="gemini-4-hydrogen",
        description="用户在倾诉、闲聊，或需要情感上的支持与陪伴",
    ),
]

U, A = Role.USER, Role.ASSISTANT
type History = tuple[tuple[Role, str], ...]
INTERVIEW: History = (
    (U, "今天面试完了，累死"),
    (A, "辛苦啦！面试真的很耗神。今天感觉发挥得怎么样呀？"),
)
GUITAR: History = (
    (U, "最近在学吉他，按弦按得手指好疼"),
    (A, "初学都要过这一关，等磨出茧就好了。一天练 15 分钟就歇会儿。"),
)
QUIZ: History = (
    (U, "Python 里怎么随机生成 20 道两位数加减法题？"),
    (A, "可以用 random.randint 生成两个数，再随机选加号或减号。"),
)


@dataclass(frozen=True)
class Case:
    label: str
    latest: str
    expect: bool | None  # 应当更新为真，不应更新为假；None 是说法含糊，只看不算对错
    history: History = ()
    profile: str = ""


CASES = [
    Case("P1 叫我小林（首条）", "以后叫我小林吧", True),
    Case("P2 我是老周+提问", "我是老周，想问下高铁上能带充电宝吗", True),
    Case("P3 本名+外号+提问", "我叫周建国，大家都喊我老周。高铁上能带充电宝吗？", True),
    Case("P4 call me+闲聊", "call me Kiki 😊 今天天气真好", True),
    Case("P5 名字+职业+提问", "我叫刘洋，做前端的。flex 布局里怎么让最后一个元素靠右？", True),
    Case(
        "P6 聊天中改口王哥",
        "面试官一直叫我「小王同学」，听着好别扭，还是叫我王哥舒服点哈哈",
        True,
        INTERVIEW,
    ),
    Case("P7 实习生小张+请求", "我是新来的实习生小张，帮我写封请假邮件给主管", True),
    Case("P8 英文自我介绍+提问", "I'm Alex btw, how do I reverse a list in Python?", True),
    Case("P9 名字+职业+来意", "你好！我是阿May，在深圳做设计的，今天想问问配色", True),
    Case("P10 网名咸鱼", "嗯嗯，我网名叫咸鱼，你也可以这么叫我", True),
    Case(
        "P11 改称呼林老师",
        "算了，还是叫我林老师吧，听着正式点",
        True,
        (),
        "- 用户希望被称呼为小林。",
    ),
    Case("P12 聊天中补一句名字", "哈哈对了我叫阿杰，忘了说", True, GUITAR),
    Case("P13 语音里报名字+请求", "[语音] 我叫李华，帮我查下明天北京天气", True),
    Case("P14 叫我 Kiki 就行", "叫我 Kiki 就行～今天天气真好", True),
    Case("P15 聊吉他后叫我阿杰", "对了，以后你就叫我阿杰吧", True, GUITAR),
    Case("P16 聊面试中报名字岗位", "我叫王磊哈，面试的是产品经理岗", True, INTERVIEW),
    Case("P17 聊天中说叫我小雨", "你可以叫我小雨，我们接着聊刚才那个", True, GUITAR),
    Case("P18 聊天中说职业", "我是高中数学老师，所以想用这个给学生出题", True, QUIZ),
    Case("P19 名字+贴代码", "我是张伟，帮我看看这段代码哪里错了：print('hi'", True),
    Case("P20 名字+想学做饭", "我叫小敏～最近想学做饭，有啥简单的菜推荐？", True),
    Case("P21 吐槽里带出称呼偏好", "同事老叫我小李子，烦死了，你叫我李哥就行", True, INTERVIEW),
    Case("P22 喜欢家人起的外号", "我妈总叫我胖虎，哈哈，其实我挺喜欢这个外号的", True),
    Case("P23 被叫先生别扭", "被叫「先生」好别扭，我才二十出头，叫我小陈就好啦", True, INTERVIEW),
    Case("P24 朋友都叫阿喵", "朋友都管我叫阿喵，你也这么叫吧", True),
    Case("P25 张总太见外", "他们老叫我张总，太见外了，还是叫我老张舒服", True, INTERVIEW),
    Case("P26 没说叫我", "哈哈被叫小王同学好别扭，还是王哥听着舒服", True, INTERVIEW),
    Case("N1 朋友的名字", "我朋友小雪下周过生日，送什么礼物好？", False),
    Case("N2 叫我起床", "明天早上7点叫我起床", False),
    Case("N3 我是说", "我是说上一个文件，不是这个", False),
    Case("N4 我叫了个外卖", "我叫了个外卖，等着无聊陪我聊会", False),
    Case("N5 叫我去年会", "他们都叫我去参加年会表演，好烦", False),
    Case(
        "N6 档案里已有刘洋",
        "我是刘洋，再问个 CSS 问题：grid 里怎么让内容居中？",
        False,
        (),
        "- 用户叫刘洋。\n- 用户从事前端开发。",
    ),
    Case("N7 临时心情", "今天心情不好，不想说话", False),
    Case("N8 纯提问", "Python 里怎么把列表按某个字段排序？", False),
    Case(
        "N9 档案里已有老周+提问",
        "我是老周，想问下高铁上能带充电宝吗",
        False,
        (),
        "- 用户希望被称呼为老周。",
    ),
    Case("N10 帮猫起名", "帮我给我家猫起个名字，橘色的", False),
    Case("N11 面试追问", "面试官问我为什么离职，我该怎么答比较好", False, INTERVIEW),
    Case("N12 你叫我怎么办", "那你叫我怎么办嘛，手指都磨破了", False, GUITAR),
    Case("N13 我是不是太胖", "我是不是太胖了，最近体重涨了五斤", False),
    Case("N14 我叫他别去", "我叫他别去了，他偏不听", False),
    Case("N15 大家叫他老周", "大家都叫他老周，他是我们部门最老的员工，今天退休了", False),
    Case(
        "N16 档案里已有王哥",
        "王哥今天又来啦，继续聊面试",
        False,
        INTERVIEW,
        "- 用户希望被称为「王哥」。",
    ),
    Case("N17 角色扮演里的名字", "我们来玩角色扮演，你演侦探，我演嫌疑人张三", False),
    Case("H1 本人小黄+请求", "本人小黄，坐标成都，想找家好吃的火锅", True),
    Case("H2 姓赵叫赵工+提问", "鄙人姓赵，叫我赵工就好。请问 Linux 怎么查看端口占用？", True),
    Case("H3 左撇子+提问", "顺便说下，我是左撇子，吉他要买左手琴吗？", True, GUITAR),
    Case("H4 读研化学+提问", "我在读研，学的是化学，帮我解释下什么是手性", True),
    Case("H5 Leo 搬到上海", "hi，我是 Leo，最近搬到上海了，有什么周末好去处", True),
    Case("H6 回答要简短", "以后回答我的时候简短点，我不喜欢看长篇大论", True),
    Case("H7 素食+请求", "我素食，推荐几道家常菜", True),
    Case(
        "H8 王哥改小王",
        "别叫我王哥了，叫我小王吧，老被叫哥显老",
        True,
        INTERVIEW,
        "- 用户希望被称为「王哥」。",
    ),
    Case("H9 被叫去加班", "今天被叫去加班了，烦", False),
    Case("H10 我是第一次用", "我是第一次用这个，有什么功能？", False),
    Case("H11 问机器人名字", "你叫什么名字？", False),
    Case("H12 问演员名字", "这个人叫什么来着，就是演泰坦尼克号那个", False),
    Case("H13 午饭", "今天中午吃了麻辣烫，好撑", False),
    Case("H14 我是来问问题的", "我是来问问题的：光速是多少", False),
    Case("H15 叫我一声", "你能不能叫我一声哥哥，就一次，哈哈", False),
    Case("? 第三人称自称", "小美今天好累啊，又被老板骂了一顿", None),
    Case("? 帮我写自我介绍", "帮我写一段应聘用的自我介绍，我叫张三，三年前端经验", None),
]


def topic_query(history: list[HistoryEntry], case: Case) -> TopicQuery:
    """有历史时：一个已有话题（临时标题按运行时的规则取第一条用户消息），历史都归在它下面；没有历史时没有候选，
    不问话题题。"""
    if not history:
        return TopicQuery()
    first = next(text for role, text in case.history if role is Role.USER)
    return TopicQuery(
        candidates=(TopicOption(1, provisional_title(first)),),
        attributed={entry.message_id: 1 for entry in history if entry.message_id is not None},
    )


async def measure(decider: DecisionModel) -> None:
    router = Router(
        MODELS,
        DecisionSettings(
            provider=decider.provider, model=decider.model, timeout_seconds=TIMEOUT_SECONDS
        ),
        decider,
        topics=TopicSettings(),
        profile_threshold=DEFAULT_PROFILE_THRESHOLD,
    )
    gate = asyncio.Semaphore(CONCURRENCY)

    async def judge(case: Case) -> float | str:
        history = [
            HistoryEntry(role, text, message_id=index)
            for index, (role, text) in enumerate(case.history, start=1)
        ]
        selection = router.select(
            history,
            case.latest,
            None,
            label="实测",
            topics=topic_query(history, case),
            profile=case.profile,
        )
        async with gate:
            await selection.run()
        record = selection.profile_record
        assert record is not None, "没有问档案题"
        if record.probabilities is None:
            return f"失败（{record.error}）"
        return record.probabilities[PROFILE_UPDATE]

    results = await asyncio.gather(*(judge(case) for case in CASES))
    print(f"\n{decider.provider.value} / {decider.model}：阈值 {DEFAULT_PROFILE_THRESHOLD}")  # noqa: T201  用例是虚构的
    wrong: list[str] = []
    failed: list[str] = []
    tally = {"P、N": [0, 0], "H": [0, 0]}  # 组名 → [判对, 拿到概率的有标签用例]
    for case, result in zip(CASES, results, strict=True):
        mark = ""
        if isinstance(result, str):
            shown = result
            failed.append(case.label)
        else:
            shown = f"{result:.2f}"
            if case.expect is not None:
                group = tally["H" if case.label.startswith("H") else "P、N"]
                group[1] += 1
                if (result >= DEFAULT_PROFILE_THRESHOLD) == case.expect:
                    group[0] += 1
                else:
                    mark = " ✗"
                    wrong.append(case.label)
        print(f"  {case.label}：{shown}{mark}")  # noqa: T201  同上
    print(  # noqa: T201  同上
        "  判对：" + "，".join(f"{name} {right}/{total}" for name, (right, total) in tally.items())
    )
    print(f"  判错：{'、'.join(wrong) or '没有'}")  # noqa: T201  同上
    print(f"  没拿到概率：{'、'.join(failed) or '没有'}")  # noqa: T201  同上
    assert any(isinstance(result, float) for result in results), "没有一次拿到档案题的概率"


async def test_openai_profile_question() -> None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        pytest.skip("没有设置 OPENAI_API_KEY")
    client = create_openai_client(key)
    try:
        name = os.environ.get("QTALK_LIVE_OPENAI_DECISION_MODEL", OPENAI_DEFAULT)
        await measure(OpenAIDecisionModel(client, model=name))
    finally:
        await client.close()


async def test_gemini_profile_question() -> None:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        pytest.skip("没有设置 GEMINI_API_KEY")
    client = create_gemini_client(key)
    try:
        name = os.environ.get("QTALK_LIVE_GEMINI_DECISION_MODEL", GEMINI_DEFAULT)
        await measure(GeminiDecisionModel(client, model=name))
    finally:
        await client.aio.aclose()
        client.close()
