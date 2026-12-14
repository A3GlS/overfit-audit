# Security Policy

## Scope

`overfit-audit` is a numerical library. It makes no network requests, runs no shell commands and writes
no files. The only file access is reading Freqtrade output files that you pass to
`overfit_audit.adapters.freqtrade`, which are parsed as JSON and never executed.

Results are statistical estimates. A wrong or misleading number (for example from a formula error) is a
bug, not a security issue; please report it as a normal issue with a minimal example.

## Supported versions

Only the latest release on PyPI receives fixes.

## Reporting a vulnerability

If you find a security issue, for example a crafted input file that makes the Freqtrade reader do
something other than read it:

- Do **not** open a public issue with exploit details before a fix is available.
- Report it privately through GitHub Security Advisories on this repository ("Security" ->
  "Report a vulnerability"), with minimal reproduction steps and the affected version.
- Expect an initial acknowledgement within 7 days.
