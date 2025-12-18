import paddle
import paddle.nn as nn
from paddlenlp.transformers import ErnieModel, PretrainedModel, ErnieConfig

# 继承 PretrainedModel 以兼容 from_pretrained 接口
class UIE(PretrainedModel):
    # 定义配置类（兼容 from_pretrained 加载）
    config_class = ErnieConfig
    # 定义默认预训练模型（可选）
    pretrained_init_configuration = {
        "uie-base": ErnieConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="gelu",
            vocab_size=40000
        )
    }

    def __init__(self, config=None, encoding_model=None):
        # 兼容 from_pretrained 传入的 config 参数
        if config is None:
            config = ErnieConfig(**self.pretrained_init_configuration["uie-base"])
        super(UIE, self).__init__(config)  # 必须调用父类 __init__ 并传入 config

        # 加载编码模型
        if encoding_model is None:
            self.encoder = ErnieModel(config)
        else:
            self.encoder = encoding_model
        
        # UIE 预测头（保持原有逻辑）
        self.dropout = nn.Dropout(0.1)
        self.start_fc = nn.Linear(config.hidden_size, 1)
        self.end_fc = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids, token_type_ids, attention_mask, pos_ids):
        # 保持原有 forward 逻辑不变
        outputs = self.encoder(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        
        start_logits = self.start_fc(sequence_output)
        end_logits = self.end_fc(sequence_output)
        
        start_prob = paddle.nn.functional.sigmoid(start_logits)
        end_prob = paddle.nn.functional.sigmoid(end_logits)
        
        return start_prob, end_prob