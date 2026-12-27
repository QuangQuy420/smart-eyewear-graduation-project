"""ALL Gemini web DOM selectors live here. If automation breaks with GeminiSelectorError,
update the candidate lists below — the Gemini UI changes without notice."""

from __future__ import annotations

from gemini.errors import GeminiSelectorError

SELECTORS: dict[str, list[str]] = {
    "prompt_input": [
        "div.ql-editor[contenteditable='true']",
        "rich-textarea div[contenteditable='true']",
        "textarea[aria-label*='prompt' i]",
        "div[contenteditable='true'][role='textbox']",
    ],
    "attach_button": [
        "button[aria-label*='tải lên' i]",
        "button[aria-label*='upload' i]",
        "button[aria-label*='attach' i]",
        "button[aria-label*='add' i]",
        "button[aria-label*='image' i]",
    ],
    "upload_file_menu_item": [
        "button[data-test-id='local-images-files-uploader-button']",
        "[role='menuitem'][data-test-id='local-images-files-uploader-button']",
        "[role='menuitem'][aria-label*='tải tệp' i]",
        "[role='menuitem'][aria-label*='upload' i]",
        "button:has-text('Tải tệp lên')",
        "button:has-text('Upload files')",
    ],
    "image_gen_toggle": [
        "[role='menuitemcheckbox']:has-text('Tạo hình ảnh')",
        "[role='menuitemcheckbox']:has-text('Create image')",
        "[role='menuitemcheckbox']:has-text('Create images')",
        "[role='menuitemcheckbox'][aria-label*='image' i]",
    ],
    "temporary_chat_button": [
        "button[aria-label*='temporary chat' i]",
        "button[aria-label*='trò chuyện tạm thời' i]",
        "button[aria-label*='tạm thời' i]",
        "a[aria-label*='temporary chat' i]",
        "[role='button'][aria-label*='temporary' i]",
        "button:has-text('Temporary chat')",
        "button:has-text('Trò chuyện tạm thời')",
    ],
    "file_input": [
        "input[type='file']",
    ],
    "uploaded_thumbnail": [
        "[data-test-id='uploaded-img']",
        "img.preview-image",
    ],
    "send_button": [
        "button[aria-label*='gửi' i]",
        "button[aria-label*='send' i]",
        "button[aria-label*='submit' i]",
        "button.send-button",
    ],
    "generated_image": [
        "img.image.loaded",
        "img[alt*='do AI' i]",
        "img[alt*='AI tạo' i]",
        "img.generated-image",
        "message-content img[src^='blob:']",
        "response-element img[src^='blob:']",
    ],
    "image_more_options_button": [
        "button[aria-label*='tùy chọn khác' i]",
        "button[aria-label*='more options' i]",
        "button[aria-label*='thêm' i]",
        "button[aria-label*='khác' i]",
        "button[aria-label*='more' i]",
    ],
    "image_download_button": [
        "button[aria-label*='kích thước đầy đủ' i]",
        "button[aria-label*='tải' i][aria-label*='xuống' i]",
        "a[aria-label*='tải' i][aria-label*='xuống' i]",
        "button[aria-label*='full size' i]",
        "a[download]",
        "a[aria-label*='download' i]",
        "button[aria-label*='download' i]",
        "[role='menuitem'][aria-label*='tải xuống' i]",
        "[role='menuitem'][aria-label*='download' i]",
        "[role='menuitem']:has-text('Tải xuống')",
        "[role='menuitem']:has-text('Download')",
        "button:has-text('Tải xuống')",
        "button:has-text('Download')",
    ],
    "sign_in_marker": [
        "a[href*='accounts.google.com']",
        "button:has-text('Sign in')",
    ],
}

RATE_LIMIT_PHRASES: list[str] = [
    "you've reached your limit",
    "you have reached your limit",
    "try again later",
    "rate limit",
    "usage limit",
    "limit for",
    "come back later",
    "exceeded",
]


def find_first(page_or_frame: object, key: str, timeout_ms: int = 4000) -> object:
    """Return the first Locator from SELECTORS[key] that resolves to a visible element
    within timeout_ms, or raise GeminiSelectorError(key) if none match."""
    candidates = SELECTORS.get(key)
    if not candidates:
        raise GeminiSelectorError(
            f"Unknown selector key {key!r}. Add it to gemini/selectors.py SELECTORS dict."
        )

    per_candidate_ms = max(500, timeout_ms // len(candidates))

    for sel in candidates:
        try:
            locator = page_or_frame.locator(sel).first  # type: ignore[attr-defined]
            locator.wait_for(state="visible", timeout=per_candidate_ms)
            return locator
        except Exception:
            continue

    raise GeminiSelectorError(
        f"No visible element found for selector key {key!r} "
        f"(tried {len(candidates)} candidates). "
        "The Gemini UI may have changed — update gemini/selectors.py."
    )
