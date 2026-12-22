# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| latest `main` | ✅ |
| older tags/commits | ❌ |

The deployed site always tracks `main` via GitHub Actions.

## Reporting a vulnerability

**Do not open a public issue for security problems.**

Use GitHub's *Report a vulnerability* button under
**Security → Advisories → New draft security advisory** on this repository.
This keeps the report private while allowing coordinated disclosure.

You can expect:

- Acknowledgement within **72 hours**
- A fix or mitigation plan within **14 days** for high-severity issues
- Credit in the release notes (unless you prefer anonymity)

## Scope notes

This project is a fully client-side static site:

- No accounts, no cookies, no analytics, no telemetry.
- User files are parsed **locally in the browser**; nothing is uploaded.
- Runtime network requests go to this repo's own GitHub Pages origin (the app,
  potentials, example files and notebooks), with these exceptions:
  - `index.html` loads the Inter and JetBrains Mono fonts from Google Fonts
    (`fonts.googleapis.com`, `fonts.gstatic.com`).
  - The MD Notebook engine's `geturl` command fetches the URL a script names,
    as the LAMMPS command does.
  - The Native Tests module talks only to a runner on the user's own computer,
    at an `http://127.0.0.1`, `localhost` or `[::1]` address that the user
    pairs (`src/nativeBench/runnerClient.ts`).

Of particular interest for reports: XSS via crafted file content rendered into
the DOM (e.g., through error messages or labels), dependency vulnerabilities
(`npm audit`), and workflow injection in GitHub Actions.
