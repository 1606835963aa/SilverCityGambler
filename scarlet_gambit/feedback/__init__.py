"""Privacy-first self-diagnostic anomaly collector and Scheme-C GitHub feedback helper."""

from .collector import (
    ANOMALY_KINDS,
    GITHUB_NEW_ISSUE_URL,
    GITHUB_REPO,
    MAX_ISSUE_URL_LEN,
    MAX_QUEUE_ITEMS,
    UID_REDACT_BOX_1080P,
    AnomalyCollector,
    crop_shop_slot,
    default_feedback_queue_dir,
    redact_fullscreen_uid,
    scrub_metadata,
    scrub_uid_text,
)

__all__ = [
    "ANOMALY_KINDS",
    "GITHUB_NEW_ISSUE_URL",
    "GITHUB_REPO",
    "MAX_ISSUE_URL_LEN",
    "MAX_QUEUE_ITEMS",
    "UID_REDACT_BOX_1080P",
    "AnomalyCollector",
    "crop_shop_slot",
    "default_feedback_queue_dir",
    "redact_fullscreen_uid",
    "scrub_metadata",
    "scrub_uid_text",
]
