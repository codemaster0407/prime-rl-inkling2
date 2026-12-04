# Lazy export: the verifiers loader reads __all__ and getattr()s the Taskset; the tool server module
# (scope_harness.toolset) is started as its own process and must not import the taskset.
__all__ = ["ScopeHarnessTaskset", "ScopeHarnessTasksetConfig"]


def __getattr__(name: str):
    if name in __all__:
        from scope_harness import taskset

        return getattr(taskset, name)
    raise AttributeError(f"module 'scope_harness' has no attribute {name!r}")
