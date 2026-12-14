//! OM array layout and traversal. File access belongs to the caller.
mod element;
mod geometry;
mod planner;
mod read;
mod slots;
mod write;

pub(crate) use element::Samples;
pub use element::{Element, Scratch};
pub(crate) use geometry::{Axes, Axis, Boundary, Extents, Region, Source};
pub use planner::IoLimits;
pub(crate) use planner::{first_run, next_batch, next_index, Lut};
pub use read::{IndexRead, ReadBatch, ReadPlan, ReadStep, ReadTraversal};
pub use slots::ChunkIndex;
pub(crate) use slots::Offsets;
pub(crate) use write::nan_chunks;
pub use write::{LutWriter, WriteBatch, WritePlan};
