"""Publish Generation X threads as a reply chain under a Nature post."""

from __future__ import annotations

import logging
import time

from ai_professor.nature_x.models import NatureXThreadPost
from ai_professor.nature_x.x_client import XAPIError, XClient

logger = logging.getLogger(__name__)


class PublisherNotConfiguredError(XAPIError):
    pass


def publish_reply_thread(
    client: XClient,
    *,
    nature_post_id: str,
    posts: list[NatureXThreadPost],
    pause_sec: float = 1.5,
) -> list[str]:
    if not client.credentials.can_write:
        raise PublisherNotConfiguredError(
            "X write credentials are not configured yet "
            "(need X_ACCESS_TOKEN and X_ACCESS_TOKEN_SECRET)."
        )
    if len(posts) < 1:
        raise XAPIError("No posts to publish")

    published_ids: list[str] = []
    parent_id = str(nature_post_id)
    try:
        for index, post in enumerate(posts, start=1):
            text = (post.text or "").strip()
            if not text:
                raise XAPIError(f"Empty text for thread post {index}")
            if len(text) > 280:
                text = text[:277].rstrip() + "..."
            created = client.create_tweet(text, in_reply_to_tweet_id=parent_id)
            tweet_id = str(created["id"])
            published_ids.append(tweet_id)
            parent_id = tweet_id
            logger.info("Published Nature X reply %s/%s id=%s", index, len(posts), tweet_id)
            if index < len(posts) and pause_sec > 0:
                time.sleep(pause_sec)
    except Exception:
        # Best-effort cleanup of partial thread to avoid orphan spam.
        for tweet_id in reversed(published_ids):
            try:
                client.delete_tweet(tweet_id)
            except Exception as cleanup_exc:  # noqa: BLE001
                logger.warning("Failed to delete partial tweet %s: %s", tweet_id, cleanup_exc)
        raise
    return published_ids
