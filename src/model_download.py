# 模型下载
from modelscope import snapshot_download
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

# 下载模型列表
model_list = [
    'the chosen model name',
]
for model_id in model_list:
    snapshot_download(
        repo_id=model_id,
        local_dir=f"./models/{model_id}",
        local_files_only=False,
        max_workers=8,
    )
