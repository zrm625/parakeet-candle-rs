//! Read CPU float32 weights straight into Candle's owned tensor buffers.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use candle::{DType, Device, Error, Result, Shape, Tensor};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use safetensors::{Dtype, SafeTensorError, tensor::Metadata};

/// Opens a checkpoint for [`super::from_config_value`]. Each tensor name must
/// occur in a single shard. The builder requests float32 weights.
///
/// On little-endian CPUs, an all-float32 checkpoint needs no mapped copy of
/// the weights. Other checkpoints and devices use Candle's mapped loader.
///
/// # Safety
///
/// Keep every file unchanged until the builder and all its clones are dropped.
/// The fallback can map the files into memory.
pub unsafe fn load_safetensors<P: AsRef<Path>>(
    paths: &[P],
    device: &Device,
) -> Result<VarBuilder<'static>> {
    if paths.is_empty() {
        candle::bail!("no safetensors files supplied");
    }
    let mut direct = device.is_cpu() && cfg!(target_endian = "little");
    let mut tensors = HashMap::new();
    for path in paths {
        let path = path.as_ref();
        let (file, start, metadata) = read_header(path)?;
        #[cfg(not(unix))]
        let file = std::sync::Mutex::new(file);
        let file = Arc::new(file);
        for (name, info) in metadata.tensors() {
            // Safetensors checks the element count left to right. An empty
            // outer dimension can hide overflow in Candle's reverse strides.
            if info.data_offsets.0 == info.data_offsets.1
                && info
                    .shape
                    .iter()
                    .rev()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    .is_none()
            {
                candle::bail!("stride overflow for tensor {name:?} in {}", path.display());
            }
            direct &= info.dtype == Dtype::F32;
            let location = Location {
                file: file.clone(),
                // Both offsets are inside the validated payload.
                offset: start + info.data_offsets.0 as u64,
                shape: info.shape.as_slice().into(),
            };
            if tensors.insert(name.clone(), location).is_some() {
                candle::bail!("duplicate tensor {name:?} in shard {}", path.display());
            }
        }
    }

    if direct {
        Ok(VarBuilder::from_backend(
            Box::new(Float32Weights(tensors)),
            DType::F32,
            device.clone(),
        ))
    } else {
        // Close the reader's files before Candle reopens the shards.
        drop(tensors);
        // SAFETY: the caller guarantees that all files remain unchanged.
        unsafe { VarBuilder::from_mmaped_safetensors(paths, DType::F32, device) }
    }
}

/// Checks that the shard at `path` contains the tensor names assigned to it
/// by the checkpoint index. Reads only the header.
pub fn validate_safetensors_shard(path: &Path, names: &[&str]) -> Result<()> {
    let (_, _, metadata) = read_header(path)?;
    for name in names {
        if metadata.info(name).is_none() {
            candle::bail!(
                "indexed tensor {name:?} missing from shard {}",
                path.display()
            );
        }
    }
    Ok(())
}

fn read_header(path: &Path) -> Result<(File, u64, Metadata)> {
    let read = || -> Result<_> {
        let mut file = File::open(path)?;
        let mut size = [0u8; 8];
        file.read_exact(&mut size)?;
        let len = u64::from_le_bytes(size);
        // Match SafeTensors::read_metadata's limit without mapping the payload.
        if len > 100_000_000 {
            return Err(SafeTensorError::HeaderTooLarge.into());
        }
        let start = len + size.len() as u64;
        let payload = file
            .metadata()?
            .len()
            .checked_sub(start)
            .ok_or(SafeTensorError::InvalidHeaderLength)?;
        let mut header = vec![0; len as usize];
        file.read_exact(&mut header)?;
        // Metadata's deserializer validates contiguous offsets, tensor sizes,
        // and shape arithmetic. Check that the last tensor ends at EOF too.
        let metadata: Metadata = serde_json::from_slice(&header)
            .map_err(SafeTensorError::InvalidHeaderDeserialization)?;
        if metadata.data_len() as u64 != payload {
            return Err(SafeTensorError::MetadataIncompleteBuffer.into());
        }
        Ok((file, start, metadata))
    };
    read().map_err(|e| e.with_path(path))
}

struct Location {
    #[cfg(unix)]
    file: Arc<File>,
    #[cfg(not(unix))]
    file: Arc<std::sync::Mutex<File>>,
    offset: u64,
    shape: Shape,
}

impl Location {
    #[cfg(unix)]
    fn read_into(&self, bytes: &mut [u8]) -> std::io::Result<()> {
        use rayon::prelude::*;
        use std::os::unix::fs::FileExt;

        // Positional reads never share a cursor. Split large tensors across
        // Candle's Rayon pool without allocating a second copy of the data.
        const BLOCK: usize = 1024 * 1024;
        if bytes.len() <= BLOCK {
            return self.file.read_exact_at(bytes, self.offset);
        }
        bytes
            .par_chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(|(i, block)| {
                self.file
                    .read_exact_at(block, self.offset + (i * BLOCK) as u64)
            })
    }

    #[cfg(not(unix))]
    fn read_into(&self, bytes: &mut [u8]) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom};
        // Clones of the builder share each file's cursor.
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(self.offset))?;
        file.read_exact(bytes)
    }
}

struct Float32Weights(HashMap<String, Location>);

impl Float32Weights {
    fn read(
        &self,
        name: &str,
        expected: Option<Shape>,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let tensor = self.0.get(name).ok_or_else(|| Error::CannotFindTensor {
            path: name.to_owned(),
        })?;
        if let Some(expected) = expected
            && expected != tensor.shape
        {
            return Err(Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected,
                got: tensor.shape.clone(),
            });
        }

        let mut data = vec![0f32; tensor.shape.elem_count()];
        tensor.read_into(bytemuck::cast_slice_mut(&mut data))?;
        Tensor::from_vec(data, &tensor.shape, device)?.to_dtype(dtype)
    }
}

impl SimpleBackend for Float32Weights {
    fn get(&self, shape: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.read(name, Some(shape), dtype, dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.read(name, None, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}
