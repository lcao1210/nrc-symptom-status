"""症状知识缓存读取（KNSE复现）。

原论文（Chen et al., Findings of ACL 2023, KNSE）使用ChatGPT对问题模板
"Please briefly describe the {} symptom" 的回答缓存为症状知识，并说明知识
来源不限于LLM（也可以是百科、医学网站条目）。本实现将知识文本缓存在
knowledge_cache.json中，由build_knowledge.py通过本地LLM服务批量生成；
缺失条目按空知识处理，等价于论文中的w/o knowledge消融设置。
"""

import json
import os


def load_knowledge_cache(path):
    """读取知识缓存；文件不存在时返回空表，运行时退化为空知识。"""
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fr:
        cache = json.load(fr)
    return {str(key): str(value).strip() for key, value in cache.items()}


