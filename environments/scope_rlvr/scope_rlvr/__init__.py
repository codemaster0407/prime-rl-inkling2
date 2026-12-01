# Lazy export: the verifiers loader reads __all__ and getattr()s the Taskset, while the scripts import only
# scope_rlvr.apps / prompts / reward / splits and need not have verifiers installed.
__all__ = ["ScopeTaskset", "ScopeTasksetConfig"]


def __getattr__(name: str):
    if name in __all__:
        from scope_rlvr import taskset

        return getattr(taskset, name)
    raise AttributeError(f"module 'scope_rlvr' has no attribute {name!r}")
