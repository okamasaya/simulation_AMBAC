//! Reader for phyphox CSV exports (e.g. "Acceleration without g" from an iPhone).
//!
//! The first line is a header of quoted column names, the first column is
//! time in seconds. Both "," and ";" separators are accepted.

use std::io::BufRead;

#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    pub columns: Vec<String>,
    pub t: Vec<f64>,
    /// values[row][col] for the columns after time
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Empty,
    Io(String),
    Parse { line: usize, msg: String },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Empty => write!(f, "empty input"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Parse { line, msg } => write!(f, "line {line}: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

fn split(line: &str) -> Vec<String> {
    let sep = if line.contains(';') && !line.contains(',') { ';' } else { ',' };
    line.split(sep).map(|c| c.trim().trim_matches('"').to_string()).collect()
}

pub fn read<R: BufRead>(reader: R) -> Result<Series, Error> {
    let mut lines = reader.lines().enumerate();
    let header = match lines.next() {
        Some((_, Ok(h))) => split(&h),
        Some((_, Err(e))) => return Err(Error::Io(e.to_string())),
        None => return Err(Error::Empty),
    };
    let mut s = Series { columns: header, t: Vec::new(), values: Vec::new() };
    for (i, line) in lines {
        let line = line.map_err(|e| Error::Io(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let cells = split(&line);
        if cells.len() != s.columns.len() {
            return Err(Error::Parse {
                line: i + 1,
                msg: format!("{} cells, header has {}", cells.len(), s.columns.len()),
            });
        }
        let mut nums = Vec::with_capacity(cells.len());
        for c in &cells {
            nums.push(c.parse::<f64>().map_err(|e| Error::Parse { line: i + 1, msg: format!("{c:?}: {e}") })?);
        }
        s.t.push(nums[0]);
        s.values.push(nums[1..].to_vec());
    }
    Ok(s)
}

impl Series {
    /// Mean sampling interval in seconds (None if fewer than 2 rows).
    pub fn mean_dt(&self) -> Option<f64> {
        if self.t.len() < 2 {
            return None;
        }
        Some((self.t[self.t.len() - 1] - self.t[0]) / (self.t.len() - 1) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\"Time (s)\",\"Acceleration x (m/s^2)\",\"Acceleration y (m/s^2)\"\n\
0.000,0.10,-0.20\n\
0.010,0.12,-0.18\n\
0.020,0.11,-0.19\n";

    #[test]
    fn reads_header_and_rows() {
        let s = read(SAMPLE.as_bytes()).unwrap();
        assert_eq!(s.columns[0], "Time (s)");
        assert_eq!(s.t, vec![0.0, 0.01, 0.02]);
        assert_eq!(s.values[1], vec![0.12, -0.18]);
        assert!((s.mean_dt().unwrap() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn semicolon_separator() {
        let s = read("\"t\";\"a\"\n0;1\n1;2\n".as_bytes()).unwrap();
        assert_eq!(s.values, vec![vec![1.0], vec![2.0]]);
    }

    #[test]
    fn rejects_ragged_rows() {
        let e = read("t,a\n0,1,2\n".as_bytes()).unwrap_err();
        assert!(matches!(e, Error::Parse { line: 2, .. }));
    }

    #[test]
    fn empty_is_error() {
        assert_eq!(read("".as_bytes()).unwrap_err(), Error::Empty);
    }
}
