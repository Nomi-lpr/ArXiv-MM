from dotenv import load_dotenv
load_dotenv()
import os
import glob
import re
import uuid
from langchain_core.messages import HumanMessage
from src.graph import app


def build_file_env(workspace_path):
    """扫描工作区生成 file_env；并为 table_N / fig_N 增加 'Table N' / 'Figure N' 别名供多轮对话匹配。"""
    file_env = {}
    csv_files = glob.glob(os.path.join(workspace_path, "tables", "*.csv"))
    for f in csv_files:
        key = os.path.splitext(os.path.basename(f))[0]
        file_env[key] = f
        m = re.match(r"table_(\d+)", key, re.I)
        if m:
            file_env[f"Table {m.group(1)}"] = f
    png_files = glob.glob(os.path.join(workspace_path, "figures", "*.png"))
    for f in png_files:
        key = os.path.splitext(os.path.basename(f))[0]
        file_env[key] = f
        m = re.match(r"fig_(\d+)", key, re.I)
        if m:
            file_env[f"Figure {m.group(1)}"] = f
    fig_data_files = glob.glob(os.path.join(workspace_path, "figures", "*.csv"))
    for f in fig_data_files:
        file_env[os.path.splitext(os.path.basename(f))[0]] = f
    return file_env

if __name__ == "__main__":
    WORKSPACE_DIR = "./workspace/papers/paper_001"
    
    if not os.path.exists(WORKSPACE_DIR):
        print(f"错误: 找不到工作区 {WORKSPACE_DIR}")
        exit(1)

    print("[*] 正在加载环境...")
    file_env = build_file_env(WORKSPACE_DIR)
    
    # ==========================================
    # 会话 ID 配置 (Thread ID)
    # ==========================================
    # 对应 PDF  "实现 thread_id 会话管理"
    # 在实际 Web 应用中，这个 ID 来自前端用户的 session
    thread_id = str(uuid.uuid4()) 
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"\n=== 科研图表 Agent (Session: {thread_id[:8]}) ===")
    print("支持多轮对话！Agent 会记得你之前问过什么。")
    
    # 标记是否是第一轮，用于注入 file_env
    is_first_turn = True
    
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ['q', 'quit', 'exit']:
            break
        
        # ==========================================
        # 状态构建 (State Management)
        # ==========================================
        
        # 构造输入：只包含"增量"信息
        # 之前的 history 都在数据库里，不需要我们手动传
        current_input = {
            "messages": [HumanMessage(content=user_input)]
        }
        
        # 只有在第一轮，我们需要把"书包" (file_env) 递给 Agent
        # 之后 Agent 会把它存在数据库里，不需要再传
        if is_first_turn:
            current_input["file_env"] = file_env
            is_first_turn = False
            
        print("\n--- Agent Thinking (with Memory) ---")
        
        try:
            # stream_mode="updates" 时，每步得到 (节点名 -> 该步状态更新)，便于调试
            last_report = None
            for event in app.stream(current_input, config=config, stream_mode="updates"):
                for node_name, update in event.items():
                    print(f"  -> Node: {node_name}")
                    if update.get("scratchpad"):
                        for entry in update["scratchpad"]:
                            snippet = entry[:200] + "..." if len(entry) > 200 else entry
                            print(f"     [Scratchpad] {snippet}")
                    if update.get("messages"):
                        last_report = update["messages"][-1]

            if last_report and getattr(last_report, "content", None):
                print(f"\n[Lead Scientist Report]:\n{last_report.content}")
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error: {e}")