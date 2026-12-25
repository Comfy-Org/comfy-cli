- `comfy build push` and `comfy build pull` no longer reuse an uploaded
  reference for a local model whose bytes changed. The digest memo trusted a
  file's size and modification time, so a same-size rewrite that kept its
  mtime returned the old SHA-256 and kept the `blobId` or `sourceUri` minted
  for the old bytes. Both commands now hash every referenced local model on
  each run, dry runs included. An unchanged model is read again but not
  uploaded again. The memo is gone; an old memo file is left on disk and
  nothing reads it (ADR-BUILD-IDENTITY-0014).
