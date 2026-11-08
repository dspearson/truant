/// Typed error variants for programmatic error handling.
///
/// Callers can match on specific variants to handle failures differently
/// (e.g., retry with `--no-coverage`, report the missing symbol, fall back).
/// The `Other` variant wraps `anyhow::Error` for gradual migration — not
/// every internal error needs a typed variant immediately.
#[derive(Debug, thiserror::Error)]
pub enum TruantError {
    #[error("unsupported binary format")]
    UnsupportedFormat,

    #[error("{}", format_corrupt(.offset, .message))]
    CorruptInput {
        offset: Option<u64>,
        message: String,
    },

    /// The patched image failed the structural checks that a loader would apply. The
    /// input was accepted; the rewrite produced something that would not load.
    #[error("the rewritten binary failed validation and was not written: {0}")]
    InvalidOutput(String),

    /// The input is the output of an earlier rewrite. Its patched windows are entered from
    /// the first rewrite's segment, which a second analysis does not see, so patching it
    /// again corrupts it.
    #[error(
        "this binary was already rewritten by truant; rewrite the original instead \
         (coverage, hooks and sanitisers can be combined in one run)"
    )]
    AlreadyRewritten,

    #[error("no basic blocks found to instrument")]
    NoBasicBlocks,

    #[error("instruction relocation failed at VA 0x{va:x}: {reason}")]
    RelocationFailed { va: u64, reason: String },

    #[error("hook target not found: {symbol}")]
    HookTargetNotFound { symbol: String },

    #[error("PE header space exhausted")]
    PeHeaderFull,

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

fn format_corrupt(offset: &Option<u64>, message: &str) -> String {
    match offset {
        Some(off) => format!("corrupt input at offset 0x{off:x}: {message}"),
        None => format!("corrupt input: {message}"),
    }
}

/// Convenience alias for `Result<T, TruantError>`.
pub type Result<T> = std::result::Result<T, TruantError>;
