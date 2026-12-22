"""opt-in 实验模块包。

本包只存放默认关闭、需显式配置开启的实验机制；主干不得 eager import 本包的实现模块
（仅 `model/config.py` 导入 `model.optin.config` 的字段 mixin）。
关闭实验时可直接删除对应模块与 model/optin/config.py 中对应字段。
"""
