
from dotenv import load_dotenv
load_dotenv()

import uuid
from src.graph import app

def run_interactive_chat():
    """
    启动一个支持多轮对话的终端聊天室
    """
    # 1. 生成一个唯一的会话 ID (Thread ID)
    # 只要这个 ID 不变，LangGraph 就会自动加载之前的聊天记录
    thread_id = str(uuid.uuid4())
    
    # 配置 config，这是 LangGraph 识别"你是谁"的身份证
    config = {"configurable": {"thread_id": thread_id}}

    print(f"🚀 ArXiv-MM 启动成功！(会话 ID: {thread_id})")
    print("💡 提示：输入 'q' 或 'quit' 退出")
    print("-" * 50)

    while True:
        # 2. 获取用户输入
        user_input = input("User: ")
        
        if user_input.lower() in ["q", "quit"]:
            print("👋 Bye!")
            break
            
        # 3. 构造输入状态
        # 注意：我们只需要传入"新"的消息，LangGraph 会自动把旧消息拼在前面
        inputs = {"messages": [("user", user_input)]}
        
        # 4. 运行图 (Stream)
        # 这里的 output 包含了每一步的执行结果
        print("🤖 Thinking...", end="", flush=True)
        final_answer = ""
        
        try:
            # 这里的 config 非常关键，它告诉 Agent 去哪里找记忆
            for event in app.stream(inputs, config=config):
                # 我们可以打印中间步骤来 Debug，也可以只看最后结果
                for key, value in event.items():
                    # 如果是 generator 节点生成的，那就是最终答案
                    if "generated_answer" in value:
                        final_answer = value["generated_answer"]
                        
            print(f"\r🤖 Agent: {final_answer}\n")
            
        except Exception as e:
            print(f"\n❌ 出错了: {e}")
            # 如果触发熔断或其他错误，这里会捕获

if __name__ == "__main__":
    run_interactive_chat()