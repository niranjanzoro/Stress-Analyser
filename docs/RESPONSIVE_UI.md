# Frontend responsive and accessibility notes

The HTML frontend uses a single mobile-first breakpoint scale declared explicitly in `frontend/index.html` (`tailwind.config.theme.screens`):

| Name | Minimum viewport | Intended use |
|---|---:|---|
| Base | 0 px | Small phones and narrow layouts (single column, stacked tabs) |
| `sm` | 640 px | Larger phones and compact tablets (horizontal tabs, 2-column form grids) |
| `md` | 768 px | Tablet layouts (single-column assessment layout) |
| `lg` | 1024 px | Two-column assessment layout |
| `xl` | 1280 px | Wider desktop spacing |
| `2xl` | 1536 px | Wide-screen refinements inside `max-w-7xl` |

## Mobile-first CSS rules and tab styling

- **No `max-width` or fractional-pixel `@media` queries:** Custom `@media` rules (excluding `prefers-reduced-motion`) must be mobile-first (`min-width`) and use only `640px`, `768px`, `1024px`, `1280px`, or `1536px`, enforced by `tests/test_frontend_static.py`.
- **Tab styling:** Shared tab layout lives in `.tab-base` (with its `@media (min-width: 640px)` rule) and `TAB_CLASSES` inside `frontend/index.html`, so `switchTab()` and initial markup share a single source of truth. Tabs stack vertically below `640px` and sit side-by-side from `sm` upward without horizontal scrolling, supporting Left/Right Arrow, Home, and End keyboard navigation.
- **Overflow safety net:** `html, body { overflow-x: clip; }` is kept only as a safety net (it hides overflow rather than fixing it). Layout components must fit within the viewport without clipping.

## Recommended local checks

1. Start the FastAPI service (`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`).
2. Serve `frontend/index.html` from a local HTTP server (`python -m http.server 5500 --bind 127.0.0.1 --directory frontend`).
3. Run `python -m pytest tests/test_frontend_static.py -q`.
4. Run `python -m pytest tests/test_frontend_playwright.py -q` (includes `test_frontend_has_no_clipped_content_across_breakpoints` across 320..1536 px). Set `TAILWIND_CSS_FILE=/path/to/tailwind.css` to run offline without CDN requests.
5. Perform a manual visual pass in the browser at `320`, `375`, `768`, `1024`, and `1440` px on both tabs (empty state and after prediction), verifying tabs, form controls, model tags, probability box, save-note row, and privacy buttons.
