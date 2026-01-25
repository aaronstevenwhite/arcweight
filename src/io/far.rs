//! FST Archive (FAR) format support
//!
//! FST Archives allow storing multiple FSTs in a single file, similar to
//! tar archives. This is useful for storing collections of FSTs, such as
//! language models, dictionaries, or rule sets.

use crate::fst::VectorFst;
use crate::semiring::TropicalWeight;
use crate::Result;
use byteorder::{LittleEndian, WriteBytesExt};
use std::collections::HashMap;
use std::io::{Read, Seek, Write};

/// Reader for FST Archive files
#[derive(Debug)]
pub struct FarReader<R: Read + Seek> {
    reader: R,
    entries: HashMap<String, usize>, // name -> offset
}

impl<R: Read + Seek> FarReader<R> {
    /// Create a new FAR reader
    ///
    /// Reads the index from the end of the file to populate the entries map.
    pub fn new(mut reader: R) -> Result<Self> {
        use byteorder::{LittleEndian, ReadBytesExt};

        // Seek to end to read index position
        let file_size = reader.seek(std::io::SeekFrom::End(0))?;

        if file_size < 8 {
            return Err(crate::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "FAR file too small to contain index",
            )));
        }

        // Read index position from end
        reader.seek(std::io::SeekFrom::End(-8))?;
        let index_pos = reader.read_u64::<LittleEndian>()?;

        // Seek to index
        reader.seek(std::io::SeekFrom::Start(index_pos))?;

        // Read number of entries
        let num_entries = reader.read_u32::<LittleEndian>()? as usize;
        let mut entries = HashMap::with_capacity(num_entries);

        // Read each entry
        for _ in 0..num_entries {
            let name_len = reader.read_u32::<LittleEndian>()? as usize;
            let mut name_bytes = vec![0u8; name_len];
            reader.read_exact(&mut name_bytes)?;
            let name = String::from_utf8(name_bytes).map_err(|e| {
                crate::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Invalid UTF-8 in FAR entry name: {}", e),
                ))
            })?;
            let offset = reader.read_u64::<LittleEndian>()? as usize;
            entries.insert(name, offset);
        }

        Ok(Self { reader, entries })
    }

    /// List all FST names in the archive
    pub fn list(&self) -> Vec<&String> {
        self.entries.keys().collect()
    }

    /// Read an FST from the archive by name
    ///
    /// Returns `Ok(Some(fst))` if the FST is found, `Ok(None)` if not found,
    /// or an error if reading fails.
    pub fn read(&mut self, name: &str) -> Result<Option<VectorFst<TropicalWeight>>> {
        // Find the offset for this FST
        let offset = match self.entries.get(name) {
            Some(&offset) => offset,
            None => return Ok(None),
        };

        // Seek to the offset
        self.reader.seek(std::io::SeekFrom::Start(offset as u64))?;

        // Read the FST using OpenFST format
        use crate::io::read_openfst;
        match read_openfst(&mut self.reader) {
            Ok(fst) => Ok(Some(fst)),
            Err(e) => Err(e),
        }
    }
}

/// Writer for FST Archive files
#[derive(Debug)]
pub struct FarWriter<W: Write + Seek> {
    writer: W,
    entries: Vec<(String, usize)>, // name -> offset
}

impl<W: Write + Seek> FarWriter<W> {
    /// Create a new FAR writer
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            entries: Vec::new(),
        }
    }

    /// Add an FST to the archive
    pub fn add(&mut self, name: &str, fst: &VectorFst<TropicalWeight>) -> Result<()> {
        // Write the FST in OpenFST format and record the offset
        use crate::io::write_openfst;
        let pos = self.writer.stream_position()?;
        write_openfst(fst, &mut self.writer)?;
        self.entries.push((name.to_string(), pos as usize));
        Ok(())
    }

    /// Finish writing the archive
    ///
    /// Writes the index of all entries at the end of the file and flushes.
    pub fn finish(mut self) -> Result<()> {
        // Write index at the end
        let index_pos = self.writer.stream_position()?;

        // Write number of entries
        self.writer
            .write_u32::<LittleEndian>(self.entries.len() as u32)?;

        // Write each entry: name length, name, offset
        for (name, offset) in &self.entries {
            let name_bytes = name.as_bytes();
            self.writer
                .write_u32::<LittleEndian>(name_bytes.len() as u32)?;
            self.writer.write_all(name_bytes)?;
            self.writer.write_u64::<LittleEndian>(*offset as u64)?;
        }

        // Write index position at the very end
        self.writer.write_u64::<LittleEndian>(index_pos)?;

        self.writer.flush()?;
        Ok(())
    }
}

/// Create a FAR reader from a file
pub fn open_far<P: AsRef<std::path::Path>>(
    path: P,
) -> Result<FarReader<std::io::BufReader<std::fs::File>>> {
    use std::fs::File;
    use std::io::BufReader;

    let file = File::open(path)?;
    let reader = BufReader::new(file);
    FarReader::new(reader)
}

/// Create a FAR writer to a file
pub fn create_far<P: AsRef<std::path::Path>>(
    path: P,
) -> Result<FarWriter<std::io::BufWriter<std::fs::File>>> {
    use std::io::BufWriter;
    let file = std::fs::File::create(path)?;
    let writer = BufWriter::new(file);
    Ok(FarWriter::new(writer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use std::io::Cursor;

    #[test]
    fn test_far_writer_new() {
        let cursor = Cursor::new(Vec::new());
        let writer = FarWriter::new(cursor);
        assert_eq!(writer.entries.len(), 0);
    }

    #[test]
    fn test_far_writer_add() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let cursor = Cursor::new(Vec::new());
        let mut writer = FarWriter::new(cursor);
        writer.add("test_fst", &fst).unwrap();
        assert_eq!(writer.entries.len(), 1);
        assert_eq!(writer.entries[0].0, "test_fst");
    }

    #[test]
    fn test_far_writer_finish() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let cursor = Cursor::new(Vec::new());
        let mut writer = FarWriter::new(cursor);
        writer.add("test_fst", &fst).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn test_far_reader_list() {
        // Create a FAR file in memory
        let mut buffer = Vec::new();
        {
            let mut fst = VectorFst::<TropicalWeight>::new();
            let s0 = fst.add_state();
            fst.set_start(s0);
            fst.set_final(s0, TropicalWeight::one());

            let cursor = Cursor::new(&mut buffer);
            let mut writer = FarWriter::new(cursor);
            writer.add("fst1", &fst).unwrap();
            writer.add("fst2", &fst).unwrap();
            writer.finish().unwrap();
        }

        // Read it back
        let cursor = Cursor::new(buffer);
        let reader = FarReader::new(cursor).unwrap();
        let entries = reader.list();
        assert_eq!(entries.len(), 2);
    }
}
