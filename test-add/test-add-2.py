import json
import numpy as np
import paddle
from paddlenlp.transformers import ErnieTokenizer, UIE

# 1. 加载官方UIE-base模型（确保权重完整）
model_name = "uie-base"
tokenizer = ErnieTokenizer.from_pretrained(model_name)
model = UIE.from_pretrained(model_name)
model.eval()

# 2. 零样本实体抽取核心函数（无需训练，直接指定schema）
def zero_shot_entity_extract(text, schema=["地点", "时间", "日期"], max_seq_len=256):
    """
    零样本抽取：仅需指定schema，无需微调模型
    """
    results = {}
    for entity_type in schema:
        # UIE零样本核心：用「实体类型+文本」作为输入
        input_text = f"{entity_type}：{text}"
        
        # 分词（适配新版tokenizer参数，无弃用警告）
        encoded_inputs = tokenizer(
            input_text,
            max_length=max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pd"
        )
        
        # 模型预测（无梯度）
        with paddle.no_grad():
            start_logits, end_logits = model(
                input_ids=encoded_inputs["input_ids"],
                token_type_ids=encoded_inputs["token_type_ids"],
                attention_mask=encoded_inputs["attention_mask"]
            )
        
        # 解析预测结果（核心：将logits转为实体区间）
        start_probs = paddle.nn.functional.softmax(start_logits, axis=-1).numpy()[0]
        end_probs = paddle.nn.functional.softmax(end_logits, axis=-1).numpy()[0]
        
        # 筛选概率>0.5的start/end位置（跳过schema前缀）
        schema_prefix = f"{entity_type}："
        prefix_len = len(tokenizer.encode(schema_prefix, add_special_tokens=False))
        valid_start = np.where(start_probs[prefix_len:] > 0.5)[0] + prefix_len
        valid_end = np.where(end_probs[prefix_len:] > 0.5)[0] + prefix_len
        
        # 匹配start-end对，提取实体
        entities = []
        for s in valid_start:
            for e in valid_end:
                if s <= e:
                    # 转换为原始文本的索引
                    token_start = s - prefix_len
                    token_end = e - prefix_len + 1
                    if token_start < len(text) and token_end <= len(text):
                        entity_text = text[token_start:token_end]
                        entities.append({
                            "text": entity_text,
                            "start": token_start,
                            "end": token_end,
                            "prob": float((start_probs[s] + end_probs[e])/2)
                        })
        # 去重（同一实体可能被多次匹配）
        unique_entities = []
        seen = set()
        for ent in entities:
            key = (ent["text"], ent["start"], ent["end"])
            if key not in seen:
                seen.add(key)
                unique_entities.append(ent)
        results[entity_type] = unique_entities
    return results

# 3. 测试零样本抽取（无需任何训练，直接预测）
test_text = "现住：顺义区李桥镇后桥村 4月6日8:00到裕龙六区33号楼改水电"
extract_result = zero_shot_entity_extract(
    text=test_text,
    schema=["地点", "时间", "日期"]  # 可自定义抽取的实体类型
)

# 格式化输出
print("零样本实体抽取结果：")
print(json.dumps(extract_result, ensure_ascii=False, indent=2))