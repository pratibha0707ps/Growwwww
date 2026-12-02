# UI — Phase 6

Dependency-free chat shell for the HDFC Mutual Fund FAQ assistant. FastAPI serves
it at `/` and its assets at `/static/*`; there is no Node build step.

## Files

| File | Purpose |
|------|---------|
| `index.html` | Shell: header, transcript, composer, Sources popover |
| `styles.css` | Layout, answer/refusal/error states, 360/420/768px breakpoints |
| `app.js` | API calls, state machine, citation validation, keyboard handling |
| `favicon.svg` | Local icon (no external asset hosts) |

## Behaviour

- Welcome line + exactly 3 questions from `GET /api/examples`.
- Composer pinned below the transcript; Enter sends, Shift+Enter adds a newline.
- Idle → thinking (`aria-busy` + dots) → answer | refusal | error with **Try again**.
- Every assistant message shows `Last updated from sources: <date>` and at most one
  citation chip. Chips accept only `https://groww.in/...` URLs that appear in
  `GET /api/sources`, open with `rel="noopener noreferrer"`, and reveal the full URL
  on hover.
- Answers and refusals share the message layout but refusals use an amber wash plus
  a reason kicker; errors are red-tinted and retryable.
- Sources popover lists all 5 allowlisted pages with per-page dates. It is anchored
  above the composer so it never covers the input at 360px; Escape closes it and
  returns focus to the trigger.
- A visible **Facts-only. No investment advice.** disclaimer stays under the composer.
- Model text is rendered with `textContent` only — no HTML parsing, no `eval`.
  A strict same-origin CSP and `nosniff` / `DENY` headers protect the shell.

## Run

```bash
./groww dev        # http://localhost:8000
./groww test       # includes tests/test_ui.py gates
```

Layout was measured at 360×800, 768×900 and 1440×900: no horizontal overflow,
composer bottom-aligned, transcript scrolls independently.
