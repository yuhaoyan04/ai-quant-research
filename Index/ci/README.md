# Index独立验证模板

当前发布凭据只有repo权限，缺workflow权限，因此不改动共享.github/workflows，也不借用A-Share的CI状态作为Index状态。需要启用时，将index-public.yml复制到仓库.github/workflows/index-public.yml。

模板仅安装Index、运行合成测试和公开结果复核，不下载行情、不训练或回放历史账户。
