"""DQ-embedder 패키지 최상위 진입점.

표준 라이브러리만 존재하는 환경에서도 `dq_embedder.config`, `dq_embedder.data`,
`dq_embedder.cursor`를 안전하게 임포트할 수 있도록 이 모듈에서는 `torch`나
`safetensors` 같은 외부 ML 의존성을 절대 즉시 임포트하지 않는다.
"""

from __future__ import annotations

__version__: str = "0.1.0"
__all__: list[str] = ["__version__"]
