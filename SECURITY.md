# Security policy

GPUBridge is an experimental tool for mutually trusted computers. It opens no
new listening socket. Use a preconfigured SSH alias and verify the host key
through a trusted channel. Keep a least-privilege worker account. The selected
account must already be allowed to use its GPU. Avoid root and keep both
endpoints, their drivers and SSH clients updated.

The client uses OpenSSH with batch mode and strict host checks, disables agent
and X11 forwarding and clears port forwards. It never prompts for keys. SSH
authenticates and encrypts the connection. A tailnet is an optional network
path. Do not publish a worker port or disable SSH checks to get connected.

The worker accepts a fixed scene and probes on standard input. It validates
sequence, integer bounds, message length, exact payload sizes and protocol
and shader identities. Headers are limited to 4 KiB, probes to 1 MiB and
sessions to 1,024 requests. A bake is limited to 512² pixels, 8,192 rays per
pixel and a 512 KiB binary reply. The worker exits on EOF or malformed input.
The client deadline is per exchange. Terminating SSH can leave the current
bounded GPU dispatch in flight until it finishes.

The worker executes trusted local code. A compromised worker could lie about
its output, timings or hardware. Shader identity detects accidental mismatch
and cannot attest a remote host. The benchmark checks equality and sampled
reference results. The live client trusts the authenticated worker. The
protocol provides no sandbox and does not limit unrelated SSH account access.
Never connect it to an untrusted relay or accept arbitrary shader uploads.

## Reporting

Only the latest main branch is maintained. Use GitHub's private vulnerability
reporting option if the repository shows it. Otherwise open an issue asking
the maintainer for a private channel, omitting sensitive details. Keep keys,
hostnames, private addresses, session logs and raw measurements out of public
reports.
