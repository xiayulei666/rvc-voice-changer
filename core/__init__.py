# -*- coding: utf-8 -*-
"""核心模块：音频 / 设备 / 模型 / 引擎 / 实时会话。

Web 服务（server\\app.py）用的模块化实现：
    audio（重采样/环形缓冲） devices（设备解析） models（音色发现）
    engines（RVC 引擎 + 模型池） realtime（实时会话 / 文件变声）

命令行工具 scripts\\voice_changer_rt.py 是**同构的独立实现**（保持已验证的稳定性，
没做重构收敛）；两者行为一致，逻辑相同但代码是两份 —— 后续可以把 CLI 也切到 core。
"""
