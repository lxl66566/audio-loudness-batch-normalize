use std::path::PathBuf;

use symphonia::core::errors::Error as SymphoniaError;

/// Errors raised while opening an audio file or decoding its packets.
#[derive(thiserror::Error, Debug)]
pub enum DecodeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Symphonia error: {0}")]
    Symphonia(#[from] SymphoniaError),
    #[error("No compatible audio track found in {0:?}")]
    NoTrack(PathBuf),
    #[error("Missing sample rate")]
    MissingSampleRate,
    #[error("Missing channel specification")]
    MissingChannelSpec,
    #[error("Unsupported audio buffer format")]
    UnsupportedBufferFormat,
}

#[derive(thiserror::Error, Debug)]
pub enum MeasurementError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("EBU R128 error: {0}")]
    EbuR128(#[from] ebur128::Error),
    #[error("Decode error: {0}")]
    Decode(#[from] DecodeError),
    #[error("measurement already failed during the sampling phase")]
    SamplingFailed,
}

#[derive(thiserror::Error, Debug)]
pub enum WritingError {
    #[error("Writing wav Error: {0}")]
    Wav(#[from] hound::Error),
    #[error("Writing ogg Error: {0}")]
    Ogg(#[from] vorbis_rs::VorbisError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid parameters: {0}")]
    InvalidParams(&'static str),
}

#[derive(thiserror::Error, Debug)]
pub enum ProcessingError {
    #[error("Decode error: {0}")]
    Decode(#[from] DecodeError),
    #[error("Unsupported audio format")]
    UnsupportedFormat,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0} files failed during processing")]
    FilesFailed(usize),
    #[error("Target loudness calculation failed: {0}")]
    TargetLoudnessCalculationFailed(String),
}

#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("Measurement failed: {source}")]
    Measurement {
        path: PathBuf,
        #[source]
        source: MeasurementError,
    },
    #[error("Audio decoding/processing failed for {path}: {source}")]
    Processing {
        path: PathBuf,
        #[source]
        source: ProcessingError,
    },
    #[error("Audio writing failed for {path}: {source}")]
    Writing {
        path: PathBuf,
        #[source]
        source: WritingError,
    },
    #[error("I/O error during processing of {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Invalid options: {0}")]
    InvalidOptions(String),
    #[error("Output collision: {} are all written to {}", .inputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "), .output.display())]
    OutputCollision {
        output: PathBuf,
        inputs: Vec<PathBuf>,
    },
}
