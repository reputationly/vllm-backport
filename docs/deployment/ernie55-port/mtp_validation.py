"""Shim: the new fork removed the MTP completeness helper that the ERNIE plugin imports."""

import os


def is_mtp_completeness_check_enabled() -> bool:
    return os.getenv("VLLM_MTP_COMPLETENESS_CHECK", "0") == "1"
