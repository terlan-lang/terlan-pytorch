# pytorch.Checkpoint

Native LibTorch checkpoint decoding and named tensor ownership. Trusted torch.save archives only.

## `load`

Trusted native checkpoint operation; dispose owned results explicitly.

- C++ symbol: `checkpoint_load`
- NativeBoundary operation: `pytorch.checkpoint.load`
- Ownership: `owned_handle`

## `decode`

Trusted native checkpoint operation; dispose owned results explicitly.

- C++ symbol: `pickle_load`
- NativeBoundary operation: `pytorch.checkpoint.decode`
- Ownership: `owned_handle`

## `from_value`

Trusted native checkpoint operation; dispose owned results explicitly.

- C++ symbol: `checkpoint_from_value`
- NativeBoundary operation: `pytorch.checkpoint.from_value`
- Ownership: `owned_handle`

## `names`

Trusted native checkpoint operation; dispose owned results explicitly.

- C++ symbol: `names`
- NativeBoundary operation: `pytorch.checkpoint.names`
- Ownership: `value`

## `tensor`

Trusted native checkpoint operation; dispose owned results explicitly.

- C++ symbol: `tensor`
- NativeBoundary operation: `pytorch.checkpoint.tensor`
- Ownership: `owned_handle`

## `dispose`

Dispose the native value.

- NativeBoundary operation: `pytorch.checkpoint.dispose`
- Ownership: `dispose_handle`

## `dispose_value`

Dispose the native value.

- NativeBoundary operation: `pytorch.checkpoint.dispose_value`
- Ownership: `dispose_handle`


The loader accepts trusted named-tensor dictionaries. It does not implement Python weights-only unpickling or device remapping. File loading stays native. Tensor handles survive checkpoint disposal.

## OrderedDict checkpoints and recoverable errors

Protocol-2 `torch.save` OrderedDict state dictionaries, including their final
`_metadata` state, are supported by both `load(path)` and `decode(bytes)`.
LibTorch reconstructs tensor storage; the input archive is never rewritten.

`try_load(path): Result[Checkpoint, CheckpointError]` returns a
`CheckpointLoadFailed` code and native diagnostic on rejection. No checkpoint
ownership is transferred on error. Use `.dispose()` on successful results.

Pickle metadata is limited to 64 MiB. Other pickle protocols and object state
are rejected; Python execution and device remapping are not provided.
