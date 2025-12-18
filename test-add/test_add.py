import json

dev_path = "/media/smarket/NVme02/Power/UIE/paddle-uie-develop/data/dev.txt"

total = 0
has_result = 0
valid_result = 0

with open(dev_path, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        total += 1
        try:
            data = json.loads(line.strip())
            result = data.get("result", [])
            if result is not None:
                has_result += 1
                if len(result) > 0:
                    valid_result += 1
                    # 打印第一条有效样本
                    if idx == 0:
                        print("转换后的有效样本示例：")
                        print(json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as e:
            print(f"第{idx+1}行解析错误：{e}")

print(f"\ndev.txt 总行数：{total}")
print(f"有 result 字段的行数：{has_result}")
print(f"有有效实体标注的行数：{valid_result}")