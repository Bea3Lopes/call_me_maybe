class CallMeMaybeError(Exception):
    pass

class DefLoadError(CallMeMaybeError):
    pass

class ModelLoadError(CallMeMaybeError):
    pass

class OutputError(CallMeMaybeError):
    pass
