"""Stage 0.2 smoke test: verify core dependencies can be imported."""


def test_core_imports() -> None:
    import cv2  # noqa: F401
    import numpy  # noqa: F401
    import streamlit  # noqa: F401
    import torch  # noqa: F401

