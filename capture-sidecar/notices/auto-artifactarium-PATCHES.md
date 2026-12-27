# Local capture-state patch

Source: https://github.com/konkers/auto-artifactarium at
`4ba25fac64b88970143af6bc2a2ef51338e620d0`. Upstream LICENSE and credits are retained.

The pinned source is kept locally to expose `key_exchange_captured()`, a boolean
derived from the token response's successfully decoded session-seed candidates.
No seeds or keys are exposed to the application.

Handshake requests and explicit disconnects now share a connection-state reset:
both KCP directions, the discovered key, session-seed candidates, timestamp and
retained client seed are discarded. A disconnect also blocks subsequent KCP
segments until a new handshake request is observed. Delayed packets from the
closed connection cannot repopulate the cleared inventory while that request is pending.
Initial late-start capture remains allowed as before. The generic established
control event alone cannot reopen a closed stream, because the existing parser
also uses that event for unknown short control codes.

These changes do not alter the upstream cryptographic algorithms. Tests exercise token recognition before inventory, ordinary
dispatch packets, handshake reset and synthetic encrypted KCP frames in both
directions: post-disconnect frames remain blocked until a new login request.
No private capture frames or session material are included in the tests.

## Genshin UID capture and command framing

GameCommand now retains PacketHead and protobuf body separately. Session seed
timing comes only from the header. A complete decrypted command can be rebuilt
with `to_bytes()` so debug dumps retain framing boundaries. Incoming direction
is preserved through KCP; only incoming dispatch responses whose RSA seed was
decoded establish a token response.

The identity reader and session handshake use one verified login wire schema:
retcode 11, key ID 551, RSA seed 253 and game UID 9. The same parse checks the
fields and RSA seed before accepting the game UID or establishing a token
response. The key-ID field may carry 4 or 5 within this same layout; each
selects its matching fixed material (`private_key_4.pem` or
`private_key_5.pem`). The key ID is transport key selection, not a game-version
gate.
There is no game-version gate: a future release using this same layout continues
to work. Older layouts have no fallback, even if they contain an otherwise valid
RSA value in another field; malformed, duplicate, missing or conflicting fields
are rejected. Only the public game UID and verified seed candidate are exposed
internally to the sniffer. No account login identifier, authentication token,
seed or key is exported as identity. The source is recorded in the module
documentation.

The typed roster and inventory envelopes and their command IDs follow
[Irminsul's 7.3 dependency](https://github.com/konkers/auto-artifactarium/commit/971b063d65e1ab8a6a411f25422c7a01d4af783c).
In this sidecar only, the typed `matches_item_packet` and `matches_avatar_packet`
readers accept reviewed small record sets without the legacy ten-item floor.
The older generic helpers remain for compatibility with the vendored upstream
calls. This does not enable GGScanner's account scanning.

Both KCP directions share one active conversation. Incoming explicit
establishment controls select it; delayed data and controls from retired
conversations cannot replace or clear it. Retired IDs stay blocked for the
listener's lifetime: an acknowledgment reusing an old ID cannot be distinguished
from delayed old traffic with the validated control information. Restart the
listener if the server reuses such an ID. Cryptographic algorithms remain
unchanged.
