# Licensing notes

Lisan itself is **Apache-2.0** — see the root [`LICENSE`](../LICENSE).

## Optional extras that change your compliance story

| Extra | Package | Note |
|-------|---------|------|
| `camel` | `camel-tools` | Library code is MIT; **CALIMA morphological databases are GPL v2**. Installing `lisan[camel]` brings GPL-licensed *data* into the environment. The default **builtin** morphology stays permissive. |
| (not shipped) | NLLB-200 | CC-BY-NC — deliberately **not** a default dependency. |

## Media you process

Downloading or analyzing third-party audio/video does not change Lisan's
license, but **you** must comply with the source platform's terms and with
copyright law. The UI and CLI both remind you of this.

For the full product mental model, see [LEARNING_GUIDE.md](./LEARNING_GUIDE.md)
§14.
