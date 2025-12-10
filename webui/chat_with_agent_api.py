# 定义后台 API 的 URL
import json
import requests
#后端网址
chat_with_agent_url = "http://127.0.0.1:6605/agent_chat"

#前端传过来的参数
def chat_with_agent(prompt, history, sys_prompt, history_len, temperature, max_tokens, stream, session_id):
    # 构建文件和表单数据，旧版本
    # files = [('files', (open(file_path, 'rb'))) for file_path in prompt["files"]]
    # 对应新版本
    #从prompt中获得files 打开文件后使用元组接收进行存储，可以上传很多同时处理
    files = [('files', (open(file_path['path'], 'rb'))) for file_path in prompt["files"]]


    if prompt["files"] != []:
        # 提取文件路径并拼接到 query 中
        query = f'{prompt["text"]}\n' + "".join(prompt["files"][0])
    else:
        query = f'{prompt["text"]}\n'
    # 构建请求数据转成json
    data = {
        "query": query,#输入
        "sys_prompt": sys_prompt,# sys_prompt 为系统提示词
        "history_len": history_len,# history_len 保存对话历史记录长度的变量
        "history": [str(h) for h in history],#历史记录
        "temperature": temperature,# temperature：用于控制生成的多样性，数值越高，生成的文本越随机
        "max_tokens": max_tokens,# max_tokens：最大生成文本的长度。
        "session_id": session_id,# 使用 session_state 组件来传递会话ID
    }

    # 发送请求到 FastAPI 后端
    try:
        #使用post请求往后端发送数据 第一个参数为后端网址，第二个参数参数为files 第三个参数为数据，第四个参数为stream
        response = requests.post(chat_with_agent_url, files=files, data=data, stream=stream)
        if response.status_code == 200:
            chunks = ""
            if stream:
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    if chunk:
                        data = json.loads(chunk)
                        chunks += data.get('answer', '')
                        yield chunks

            else:
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    data = json.loads(chunk)
                    chunks += data.get('answer', '')

                yield chunks

        else:
            yield "请求失败，请检查后台服务器是否正常运行。"
    except Exception as e:
        yield f"发生错误：{e}"
