import os, sys, json
# 将项目根目录（apps的上一级）加入 sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.rag.service import RAGService
from dotenv import load_dotenv


load_dotenv()

config_raw = os.getenv("SESSION_CONFIG")
config = None
if config_raw:
    try:
        config = json.loads(config_raw)   
    except json.JSONDecodeError:
        config = {"config_key": config_raw}

st.title("智能客服")
st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "你好，有什么可以帮助你"}]

if "rag" not in st.session_state:
    try:
        st.session_state.rag = RAGService()
    except Exception as e:
        st.error(f"RAG服务初始化失败：{e}")
        st.stop()

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

# 用户输入框
prompt = st.chat_input()

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    ai_res_list = []
    with st.spinner("thinking..."):
        try:
            res_stream = st.session_state.rag.chain.stream({"input": prompt}, config=config)
        except Exception as e:
            res = f"处理请求时出错：{e}"

        def capture(genarator, cache_list):
            for chunk in genarator:
                cache_list.append(chunk)
                yield chunk

        st.chat_message("assistant").write_stream(capture(res_stream, ai_res_list))
        st.session_state.messages.append({"role": "assistant", "content": "".join(ai_res_list)})