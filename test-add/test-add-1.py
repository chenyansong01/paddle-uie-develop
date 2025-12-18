import json

# 需处理的文件路径（替换为你的实际路径）
files = [
    "/media/smarket/NVme02/Power/UIE/paddle-uie-develop/data/train.txt",
    "/media/smarket/NVme02/Power/UIE/paddle-uie-develop/data/dev.txt"
]

# 为抽取任务添加默认 prompt
default_prompt = "实体抽取"

for file_path in files:
    new_lines = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                new_lines.append("")
                continue
            json_line = json.loads(line)
            # 添加 prompt 字段（无则补，有则保留）
            json_line["prompt"] = json_line.get("prompt", default_prompt)
            new_lines.append(json.dumps(json_line, ensure_ascii=False))
    
    # 覆盖保存文件
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")
    print(f"已为 {file_path} 添加 prompt 字段，共处理 {len(new_lines)} 行")