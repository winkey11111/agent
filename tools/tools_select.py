from langchain_core.tools import Tool, StructuredTool
from tools.code_interpreter import code_interpreter
from tools.weather_check import weather_check
from tools.web_search import web_search
from tools.get_time import get_time

# 将API工具封装成Langchain的Tool对象
tools = [
    Tool(
        name="weather check",
        func=weather_check.run,
        description="获取当前地点或指定城市的实时天气信息，包括温度、天气状况等。"
    ),

    Tool(
        name="web search",
        func=web_search.run,
        description="通过网络搜索获取最新资讯、回答问题或查找特定主题的相关内容。"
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
