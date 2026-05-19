
项目简介

本项目为基于深度学习的时空轨迹预测与分析系统，主要用于处理和分析视频与轨迹数据，支持多模态输入（如RGB图像和位置信息），并可灵活配置模型结构和训练参数。项目采用PyTorch实现，包含数据集处理、模型定义、训练与推理等完整流程，适用于如EgoPAT3D、H2O等数据集。

主要模块说明

config/：存放各类模型和实验的配置文件（YAML格式），便于灵活调整参数。
src/datasets/：包含不同数据集（如egopat3d、h2o）的数据加载与预处理脚本。
src/models/：实现了核心模型，包括视觉Transformer（ViT）、轨迹编码器、融合模块等，支持多模态特征融合与不确定性建模。
src/trainer/：训练与验证流程的实现，支持多种训练策略和评估指标。
src/utils/：提供数据处理、可视化、输入输出等辅助工具函数。
tools/：包含演示、可视化和数据分析脚本，便于模型效果展示和数据理解。
运行方式











数据集构建参考USST论文



训练
python  main_h2o.py   --config config\h2o\usst_3d_h2o_v3.yml --gpus "0" --tag test12 


验证
#用哪个训练的模型测试，tag就设成哪个训练时候的时间戳；config文件里设置测试的参数
python main_h2o.py  --test  --gpus "2" --config config\h2o\usst_3d_h2o_v3.yml --tag test12