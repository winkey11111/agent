from langchain_core.tools import Tool, StructuredTool
from tools.code_interpreter import code_interpreter
from tools.weather_check import weather_check
from tools.web_search import web_search
from tools.knowledge_search import knowledgebas_search
from tools.get_time import get_time

# 将API工具封装成Langchain的Tool对象
tools = [
    Tool(
        name="knowledge search",
        func=knowledgebas_search.run,
        description="【优先使用】搜索本地知识库中的内容。此工具的输入应是一个由 ',' 分隔的两个字符串，第一个字符串表示您需要查询的知识库名称，第二个字符串表示您需要查询的问题。例如，要在 'people' 知识库查询关于 '吴殷琦' 的信息，输入应为 'people,吴殷琦' 。强烈建议：遇到任何可能与知识库相关的问题，都应该先使用此工具进行搜索。"
    ),

    Tool(
        name="web search",
        func=web_search.run,
        description="通过网络搜索获取最新资讯或实时信息。仅在以下情况下使用：①知识库搜索无法获得答案；②需要获取实时信息或最新资讯；③问题涉及当前热点事件或最新数据。"
    ),

    Tool(
        name="weather check",
        func=weather_check.run,
        description="获取当前地点或指定城市的实时天气信息，包括温度、天气状况等。"
    ),

    Tool(
        name="get time",
        func=get_time.run,
        description="获取当前时间。输入应始终为空字符串"
    ),

    Tool(
        name="code interpreter",
        func=code_interpreter.run,
        description="一个Python shell。使用它来执行python代码。输入应该是一个有效的python代码字符串。在与开头引号相同的行开始编写代码。不要以换行开始你的代码。"
    ),
]
