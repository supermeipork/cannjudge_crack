"""cannjudge_mcp — CANNJudge 提交/接返 MCP 服务.

面向 agy / pi 两个 agent lane 的稳定提交与完整结果接收。
"""

__version__ = "1.0.0"

from .config import Config, Lane, load_config
from .errors import (
    AuthError,
    CooldownError,
    CJError,
    EligibilityError,
    NetworkError,
    QuotaError,
    ThrottleError,
    ValidationError,
)
from .models import CaseResult, SubmissionResult

__all__ = [
    "__version__",
    "Config",
    "Lane",
    "load_config",
    "CJError",
    "AuthError",
    "QuotaError",
    "CooldownError",
    "EligibilityError",
    "ValidationError",
    "ThrottleError",
    "NetworkError",
    "CaseResult",
    "SubmissionResult",
]
