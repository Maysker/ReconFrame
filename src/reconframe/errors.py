class ReconFrameError(RuntimeError):
    """Base error for expected ReconFrame failures."""


class AuditError(ReconFrameError):
    """Raised when an audit cannot be created safely."""


class VerificationError(ReconFrameError):
    """Raised when source images no longer match an audit."""


class ConfigurationError(ReconFrameError):
    """Raised when reconstruction settings are invalid or change during a run."""


class WorkspaceError(ReconFrameError):
    """Raised when a reconstruction workspace cannot be used safely."""


class ColmapError(ReconFrameError):
    """Raised when COLMAP cannot be found, validated, or executed."""


class DatabaseValidationError(ReconFrameError):
    """Raised when a COLMAP database does not match the resolved input mapping."""


class SparseModelError(ReconFrameError):
    """Raised when sparse reconstruction output is absent, malformed, or inconsistent."""


class GpuPreflightError(ReconFrameError):
    """Raised when PatchMatch cannot use its requested CUDA device."""


class GpuOutOfMemoryError(ColmapError):
    """Raised when COLMAP logs prove that a GPU stage exhausted video memory."""


class PlyValidationError(ReconFrameError):
    """Raised when a point-cloud PLY is missing, malformed, or incomplete."""


class JobCancelledError(ReconFrameError):
    """Raised when a user requests cancellation of active work."""


class JobConflictError(ReconFrameError):
    """Raised when a second background job is started while one is active."""


class PipelineReviewRequired(ReconFrameError):
    """Raised internally when automatic reconstruction needs a user decision."""
