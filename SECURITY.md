# Security policy

Report a vulnerability privately, through **Security → Report a vulnerability** in this repository. Please do not open a public issue with exploitable details, personal data or credentials.

Say which version (`jepadb --version`), what you did and what happened. The smallest program or file that shows it helps the most.

| Version | Fixes |
|---|---|
| 0.1.x | Yes, in the newest 0.1 only |
| Anything older | No |

## What the database promises

- The server only listens outside `127.0.0.1` with a TLS certificate, and every call needs the access token.
- Steps are encrypted with one key per trajectory, unless whoever records states `without_people=True`. Erasing a trajectory destroys its key.
- A file changed by accident or by hand is refused when read, and `jepadb verify` says where. There is no signature: someone with write access to the whole folder and the keys can rewrite the history.

## What it does not promise

- There is one token per database, with access to everything in it. There are no users or roles.
- Without `--master-key`, the trajectory keys lie unprotected in the database folder, and whoever copies the folder can read everything. Keep the master key somewhere else.
- The summaries in memory and what a client receives are not encrypted. Protect the machine.

Dependencies are checked against the [RustSec](https://rustsec.org) advisories at every change to them and once a week.
