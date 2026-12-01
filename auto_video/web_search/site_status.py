"""Narrow compatibility helpers for SSYou's publicly visible download UI.

These helpers neither retry conversions nor classify a video as unavailable at
other providers. The caller keeps its existing Playwright timeout and transfer
and media-validation paths.
"""
from __future__ import annotations

import uuid
from typing import Any


class SSYouConversionError(RuntimeError):
    """The current SSYou conversion failed, not necessarily the source video."""


_SSYOU_FORMAT_STATE = r"""() => {
  const visible = e => !!e && !!e.getClientRects().length &&
    getComputedStyle(e).visibility !== 'hidden';
  if (Array.from(document.querySelectorAll('button[data-quality]')).some(visible))
    return {state: 'ready'};
  // This is the actual detail-page failure component, not FAQ/body prose.
  const heading = document.querySelector('#ytdMain section.empty #emptyH');
  const container = heading && heading.closest('section.empty');
  const text = heading && heading.textContent.trim();
  if (visible(container) && visible(heading) &&
      text.replace(/\u2019/g, "'").toLowerCase() === "we couldn't load this video") {
    const message = Array.from(container.querySelectorAll('p')).find(visible);
    return {state: 'failed', heading: text,
      message: message ? message.textContent.trim().slice(0, 512) : ''};
  }
  return false;
}"""


def wait_for_ssyou_formats(page: Any, *, timeout_ms: float | None = None) -> None:
    """Wait for formats or raise promptly on SSYou's explicit visible failure.

    Omitting ``timeout_ms`` preserves the page's existing bounded timeout.
    Unrecognized pages/challenges still use the original timeout behavior.
    """
    kwargs: dict[str, Any] = {"polling": 100}
    if timeout_ms is not None:
        if timeout_ms <= 0:
            raise ValueError("SSYou format timeout must be positive")
        kwargs["timeout"] = timeout_ms
    handle = page.wait_for_function(_SSYOU_FORMAT_STATE, **kwargs)
    try:
        state = handle.json_value()
    finally:
        handle.dispose()
    if isinstance(state, dict) and state.get("state") == "ready":
        return
    if isinstance(state, dict) and state.get("state") == "failed":
        detail = ": ".join(
            str(state.get(key) or "").strip() for key in ("heading", "message")
            if str(state.get(key) or "").strip()
        )
        raise SSYouConversionError("SSYou conversion rejected" + (": " + detail if detail else ""))
    raise RuntimeError("SSYou returned an unrecognized format status")


_SSYOU_READY_START = r"""key => {
  const visible = e => !!e && !!e.getClientRects().length &&
    getComputedStyle(e).visibility !== 'hidden';
  const ready = e => visible(e) && e.tagName === 'BUTTON' && !e.disabled &&
    e.getAttribute('aria-disabled') !== 'true' &&
    e.getAttribute('aria-busy') !== 'true' && !e.classList.contains('is-busy') &&
    e.textContent.trim() === 'Download now' && typeof e.onclick === 'function';
  const baseline = document.getElementById('dcGo');
  const baselineReady = ready(baseline), baselineClick = baseline && baseline.onclick;
  const state = {armed: false, clicked: false, changed: !baselineReady};
  const tick = () => {
    if (!state.armed || state.clicked) return;
    const button = document.getElementById('dcGo');
    if (!ready(button)) {state.changed = true; return;}
    // Do not reuse a stale ready button from a previous quality selection.
    if (!state.changed && button === baseline && button.onclick === baselineClick) return;
    state.clicked = true;
    button.click();
  };
  const observer = new MutationObserver(tick);
  observer.observe(document.documentElement, {subtree: true, childList: true,
    attributes: true, characterData: true});
  // onclick property assignment need not produce a DOM mutation.
  const timer = setInterval(tick, 150);
  state.arm = () => {state.armed = true; tick();};
  state.stop = () => {observer.disconnect(); clearInterval(timer); delete window[key];};
  window[key] = state;
}"""

_SSYOU_READY_ARM = "key => { if (window[key]) window[key].arm(); }"
_SSYOU_READY_STOP = "key => { if (window[key]) window[key].stop(); }"


def click_ssyou_format_for_download(
    page: Any, control: Any, *, timeout_ms: float | None = None
) -> Any:
    """Accept direct downloads or click SSYou's real ready confirmation once.

    This never clicks ``Try again``, never restarts a conversion, and leaves
    actual media transfer/validation to the unchanged caller. The observer is
    scoped to the existing download event wait and always removed afterwards.
    """
    if timeout_ms is not None and timeout_ms <= 0:
        raise ValueError("SSYou download timeout must be positive")
    key = "__autoVideoSSYouReady_" + uuid.uuid4().hex
    received_downloads: list[Any] = []
    def on_download(download: Any) -> None:
        # Playwright decorates its handler; a builtin list.append cannot carry
        # that attribute, whereas an ordinary Python function can.
        received_downloads.append(download)
    page.on("download", on_download)
    try:
        page.evaluate(_SSYOU_READY_START, key)
        kwargs = {} if timeout_ms is None else {"timeout": timeout_ms}
        with page.expect_download(**kwargs) as pending:
            control.click()
            try:
                page.evaluate(_SSYOU_READY_ARM, key)
            except Exception:
                # Some direct-download paths destroy their originating page.
                # Only an already observed real download may justify ignoring
                # that extra UI-arm failure; never turn an error into success.
                if not received_downloads:
                    raise
        return pending.value
    finally:
        page.remove_listener("download", on_download)
        # A direct download can navigate/destroy its originating page. Cleanup
        # must not replace that existing result or its original exception.
        try:
            page.evaluate(_SSYOU_READY_STOP, key)
        except Exception:
            pass
