# Security

Please report security problems privately, through
[a private advisory](https://github.com/bdwithganesh/loki/security/advisories/new) on GitHub, and
not in a public issue. Say which version you use and how to reproduce the problem. Only the latest
version gets fixes.

## What Loki does to protect you

- The server listens on `127.0.0.1` unless you choose another address with `--host`. It warns you
  if you do that without `--api-key`.
- Web pages of other sites cannot use a server without a key: the names by which browsers may
  reach it are limited (`--allowed-hosts`).
- Only programs on the same computer may name image files by their path. Everyone else has to
  send the image. The server never fetches addresses from a request.
- Requests are limited in size, number and waiting time.
- Model files are checked before use. PyTorch files are read without running the code in them.
- Downloads from Hugging Face are compared with the checksum that the site gives.

## What it does not do

The server speaks plain HTTP. To offer it on a network that you do not trust, put a proxy with TLS
in front of it and set `--api-key`. Everyone with the key can use all of the server, saved slots
included.
