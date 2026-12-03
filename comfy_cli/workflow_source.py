import os

RUN_ON_CLOUD_SOURCE = "run_on_cloud"
WORKFLOW_SOURCE_HEADER = "Comfy-Workflow-Source"


def is_run_on_cloud() -> bool:
    return os.environ.get("COMFY_WORKFLOW_SOURCE") == RUN_ON_CLOUD_SOURCE


def workflow_source_headers() -> dict[str, str]:
    return {WORKFLOW_SOURCE_HEADER: RUN_ON_CLOUD_SOURCE} if is_run_on_cloud() else {}
