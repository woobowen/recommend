# Beauty 编码器几何与类目–SID 前缀

维护人 Jingchen Yin（Justin-hub-coder）。原运行 20261128_235127 对同一 title/categories 输入比较 Qwen 与 LLM2Vec 表示几何，并在 Beauty 的 12,101 件商品上统计类目路径深度与 SID 共享前缀。几何比较保留共同有效输入、长度筛选和抽样分母。

- [方案](run/source/实验说明.md) · [实验前独立审核](run/source/independent_review.md) · [冻结源码](run/source)
- [几何结果](run/geometry_result.json) · [类目统计](run/categories/result.json) · [输入与映射](run/inputs)
- [复用 LLM2Vec 原件身份](run/historical_reuse.json) · [运行记录](run/launch.json) · [终态](run/status.json)

类目重算入口是 run/source/category_sid.py --run，使用独立输出副本。几何重算按 run/geometry_job/command.json 恢复环境，配套数组见本页 Release。既有 LLM2Vec Beauty 向量取自 sid-title-categories-20261127 Release，再按 historical_reuse.json 核对。Qwen 重编码入口为 run/source/qwen_encode.py，原权重和输入身份见运行记录。

## 共用 LLM2Vec 向量

配套的 [已发布 Beauty LLM2Vec 向量 ZIP](https://github.com/woobowen/recommend/releases/download/sid-title-categories-20261127/fusion-beauty-vectors.zip) 按 [历史复用清单](run/historical_reuse.json) 核配矩阵文件和商品映射。

## 原始载荷

- [beauty-geometry-arrays.zip](https://github.com/woobowen/recommend/releases/download/beauty-encoder-categories-20261208/beauty-geometry-arrays.zip)

下载后按 [资产清单](assets.json) 核对大小和 SHA-256。权重分片按 checkpoint 清单的顺序作二进制连接，再核对完整权重的 SHA-256。
