
import uuid#生成和管理 UUID（通用唯一标识符，Universally Unique Identifier)
import gradio as gr #Gradio 是一个简单易用的 Python 库，能够帮助开发者快速搭建用户友好的 Web 应用
#从webui包下的chat_with_agent_api.py文件下导入chat_with_agent 函数
from webui.chat_with_agent_api import chat_with_agent
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"#用于禁用 Gradio 数据分析功能的环境变量配置代码，强制关闭上述数据分析功能，避免 Gradio 发起网络请求

# 定义一个生成唯一会话 ID 的函数
def generate_session_id():
    print("唯一会话 ID:",str(uuid.uuid4()))
    # uuid.uuid4()是uuid模块提供的用于生成随机UUID（通用唯一标识符） 的函数 4表示版本号

    return str(uuid.uuid4())  #转为字符串进行返回


# 在 Gradio 应用加载时生成新的会话ID
#写一个函数进行封装一下，方便后续调用
def on_app_load():
    session_id = generate_session_id()
    return session_id


with gr.Blocks(fill_width=True, fill_height=True) as demo:
    # 使用 on_load 事件来生成会话ID
    session_state = gr.State(value=on_app_load)
    #当前界面为聊天的表
    with gr.Tab("🤖 聊天机器人"):
        gr.Markdown("## 🤖 聊天机器人")
        # 当前界面为聊天的行
        with gr.Row():
            # 当前界面为聊天的第一列
            #scale=1 表示当前列占当前界面所有列比列
            #variant="panel" 指定为面板样式
            with gr.Column(scale=1, variant="panel") as sidebar_left:
                #sys_prompt 为系统提示词  gr.Textbox 表示用户输入对话的地方 label表示当前Textbox的功能解释，value表示默认值为"You are a helpful assistant. Answer questions in chinese !"
                sys_prompt = gr.Textbox(label="系统提示语", value="You are a helpful assistant. Answer questions in chinese !")
                # history_len 保存对话历史记录长度的变量 gr.Slider用于调整生成参数 minimum表示最小值， maximum表示最大值，value是默认当前值为-1，label表示当前slider的注释
                history_len = gr.Slider(minimum=-1, maximum=10, value=-1, label="保留历史消息的数量")
                #temperature：用于控制生成的多样性，数值越高，生成的文本越随机，step=0.01 表示最小移动步幅
                temperature = gr.Slider(minimum=0.01, maximum=2.0, value=0.5, step=0.1, label="temperature")
                #max_tokens：最大生成文本的长度。
                max_tokens = gr.Slider(minimum=64, maximum=1024, value=512, step=8, label="max_tokens")
                #stream：是否启用流式输出 复选框
                stream = gr.Checkbox(label="stream", value=True)
            # 当前界面为聊天的第二列
            # scale=10 表示当前列占当前界面所有列比列
            with gr.Column(scale=10) as main:
                #Chatbot：用于显示对话历史的组件，height表示对话框的高度
          # type="messages" 表示是消息[
#         {"role": "user", "content": "这是一张图片"
#         {"role": "assistant", "content": "这是图片的分析结果"}
#          ]
                chatbot = gr.Chatbot(height=600, type="messages")
                #创建gr.ChatInterface, 用于处理聊天的逻辑
                gr.ChatInterface(fn=chat_with_agent,#fn表示输入一个函数
                                 multimodal=True,# multimodal 表示多模态
                                 type="messages",#类型消息列表
                                 theme="soft",#theme 主题为柔和风格
                                 chatbot=chatbot,#显示对话历史的组件
                                 #增加输入
                                 additional_inputs=[
                                     sys_prompt,# sys_prompt 为系统提示词
                                     history_len,# history_len 保存对话历史记录长度的变量
                                     temperature, # temperature：用于控制生成的多样性，数值越高，生成的文本越随机
                                     max_tokens,# max_tokens：最大生成文本的长度。
                                     stream,# stream：是否启用流式输出
                                     session_state,# 使用 session_state 组件来传递会话ID
                                 ],
                                 )

# 启动应用
demo.launch()
