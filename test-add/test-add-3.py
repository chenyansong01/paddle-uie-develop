from pprint import pprint
from paddlenlp import Taskflow

# 初始化 UIE 小模型（适配低版本 Paddle）
uie = Taskflow('information_extraction', model='uie-mini', device='gpu:1')  # 用 GPU 1

# 测试实体抽取
result = uie('北京市海淀区中关村南大街5号院')
pprint(result)