use serde::{Deserialize, Serialize};
use std::fmt;

/// Dense row-major matrix.
/// Most entries `zeros` and `identity` allocate.
pub const MAX_ENTRIES: usize = 16_000_000;

/// A row-major dense matrix of f64 values. Reading outside it gives NaN.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DenseMatrix {
    data: Vec<Vec<f64>>,
}

impl DenseMatrix {
    pub fn new(data: Vec<Vec<f64>>) -> Self {
        Self { data }
    }

    /// An empty matrix if more than [`MAX_ENTRIES`] are asked for.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        if rows == 0 || rows.saturating_mul(cols.max(1)) > MAX_ENTRIES {
            return Self { data: Vec::new() };
        }
        Self {
            data: vec![vec![0.0; cols]; rows],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for (i, row) in m.data.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        m
    }

    pub fn rows(&self) -> usize {
        self.data.len()
    }
    pub fn cols(&self) -> usize {
        self.data.first().map_or(0, Vec::len)
    }

    /// Does every row have `cols()` entries?
    pub fn is_rectangular(&self) -> bool {
        self.data.iter().all(|r| r.len() == self.cols())
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data
            .get(i)
            .and_then(|r| r.get(j))
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// `false` if `(i, j)` is outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, v: f64) -> bool {
        match self.data.get_mut(i).and_then(|r| r.get_mut(j)) {
            Some(x) => {
                *x = v;
                true
            }
            None => false,
        }
    }

    pub fn row_sum(&self, i: usize) -> f64 {
        self.data.get(i).map_or(f64::NAN, |r| r.iter().sum())
    }

    pub fn col_sum(&self, j: usize) -> f64 {
        (0..self.rows()).map(|i| self.get(i, j)).sum()
    }

    pub fn row(&self, i: usize) -> &[f64] {
        self.data.get(i).map_or(&[], Vec::as_slice)
    }

    /// `None` if the sizes do not fit.
    pub fn multiply(&self, other: &DenseMatrix) -> Option<DenseMatrix> {
        if self.cols() != other.rows() || !self.is_rectangular() || !other.is_rectangular() {
            return None;
        }
        let mut result = Self::zeros(self.rows(), other.cols());
        if result.rows() != self.rows() {
            return None;
        }
        for (i, row) in result.data.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = (0..self.cols())
                    .map(|k| self.data[i][k] * other.data[k][j])
                    .sum();
            }
        }
        Some(result)
    }

    pub fn transpose(&self) -> DenseMatrix {
        let mut result = Self::zeros(self.cols(), self.rows());
        for (i, row) in result.data.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = self.get(j, i);
            }
        }
        result
    }

    pub fn data(&self) -> &Vec<Vec<f64>> {
        &self.data
    }
}

impl fmt::Display for DenseMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in &self.data {
            for (j, v) in row.iter().enumerate() {
                if j > 0 {
                    write!(f, " ")?;
                }
                write!(f, "{:.6}", v)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}
