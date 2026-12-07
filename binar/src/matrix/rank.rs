//! GF(2) rank by inserting rows into a basis keyed by leading (lowest) set bit.
//!
//! A row whose leading bit is not yet a pivot joins the basis as it is and is
//! never copied: the basis refers back to the input row. Only a row that
//! collides with an existing pivot is copied into a dense scratch row, from
//! its leading block onwards, and has the basis row owning that pivot added
//! until it either finds a new pivot (and is moved into owned storage) or
//! reduces to zero. This is forward elimination only: no matrix is
//! echelonized, there is no back-substitution and no column scan.

use crate::matrix::{AlignedBitMatrix, Axis, SparseConversionError};
use crate::vec::{BitBlock, IndexSet};
use crate::{BitLength, Bitwise, BitwiseMut, BitwisePairMut};

/// Read access to the rows whose rank is computed.
trait InsertionRows {
    fn row_count(&self) -> usize;

    /// The lowest set column of a row, if any.
    fn leading_column(&self, row_index: usize) -> Option<usize>;

    /// Overwrites `scratch[from_block..]` with the same blocks of the row.
    fn copy_into(&self, row_index: usize, scratch: &mut [BitBlock], from_block: usize);

    /// XORs the row into `scratch[from_block..]`; the row has no set bits
    /// before `from_block`.
    fn xor_into(&self, row_index: usize, scratch: &mut [BitBlock], from_block: usize);
}

impl InsertionRows for AlignedBitMatrix {
    fn row_count(&self) -> usize {
        AlignedBitMatrix::row_count(self)
    }

    fn leading_column(&self, row_index: usize) -> Option<usize> {
        self.row(row_index).min_support()
    }

    fn copy_into(&self, row_index: usize, scratch: &mut [BitBlock], from_block: usize) {
        let end = scratch.len();
        scratch[from_block..].clone_from_slice(&self.row(row_index).blocks[from_block..end]);
    }

    fn xor_into(&self, row_index: usize, scratch: &mut [BitBlock], from_block: usize) {
        let end = scratch.len();
        scratch[from_block..].bitxor_assign(&self.row(row_index).blocks[from_block..end]);
    }
}

/// Sparse rows, already checked to lie within the column count.
struct SparseRows<'rows>(&'rows [IndexSet]);

impl InsertionRows for SparseRows<'_> {
    fn row_count(&self) -> usize {
        self.0.len()
    }

    fn leading_column(&self, row_index: usize) -> Option<usize> {
        self.0[row_index].min_support()
    }

    fn copy_into(&self, row_index: usize, scratch: &mut [BitBlock], from_block: usize) {
        scratch[from_block..].fill(BitBlock::default());
        self.xor_into(row_index, scratch, from_block);
    }

    fn xor_into(&self, row_index: usize, scratch: &mut [BitBlock], _from_block: usize) {
        for column in self.0[row_index].support() {
            scratch.negate_index(column);
        }
    }
}

/// A pivot column's entry in the basis, packed into 4 bytes: `i32::MAX` is
/// free, a non-negative value is an untouched input row index, and a negative
/// value is the bitwise complement of an offset into the reduced-row storage.
#[derive(Clone, Copy)]
struct PackedPivot(i32);

/// The basis row owning a pivot column, as stored in a [`PackedPivot`].
#[derive(Clone, Copy)]
enum Pivot {
    Free,
    /// An input row that joined the basis unchanged.
    Untouched {
        row_index: usize,
    },
    /// A reduced row in owned storage, starting at this block offset. It
    /// holds the blocks from its pivot's block to the end of the row.
    Reduced {
        offset: usize,
    },
}

impl PackedPivot {
    /// # Panics
    /// Panics if the row index or offset does not fit the packed encoding.
    fn pack(pivot: Pivot) -> Self {
        match pivot {
            Pivot::Free => PackedPivot(i32::MAX),
            Pivot::Untouched { row_index } => PackedPivot(
                i32::try_from(row_index)
                    .ok()
                    .filter(|&index| index != i32::MAX)
                    .expect("row index exceeds pivot table range"),
            ),
            Pivot::Reduced { offset } => {
                PackedPivot(!i32::try_from(offset).expect("reduced-row storage exceeds pivot table range"))
            }
        }
    }

    #[allow(clippy::cast_sign_loss)] // both arms are non-negative by construction
    fn unpack(self) -> Pivot {
        match self.0 {
            i32::MAX => Pivot::Free,
            row_index if row_index >= 0 => Pivot::Untouched {
                row_index: row_index as usize,
            },
            encoded => Pivot::Reduced {
                offset: !encoded as usize,
            },
        }
    }
}

fn rank_by_insertion(rows: &impl InsertionRows, column_count: usize) -> usize {
    let block_count = column_count.div_ceil(BitBlock::BLOCK_BIT_LEN);
    let max_rank = rows.row_count().min(column_count);
    let mut pivots = vec![PackedPivot::pack(Pivot::Free); column_count];
    let mut reduced_rows: Vec<BitBlock> = Vec::new();
    let mut scratch = vec![BitBlock::default(); block_count];
    let mut rank = 0;

    for row_index in 0..rows.row_count() {
        if rank == max_rank {
            break;
        }
        // Find the position of the first support (leading set bit) in the current row.
        // the the row is clear, go to the next row.
        let Some(mut column) = rows.leading_column(row_index) else {
            continue;
        };
        // Determine the block containing the leading set bit.
        let mut leading_block = column / BitBlock::BLOCK_BIT_LEN;
        // whether the current row has been copied into the scratch space yet.
        let mut in_scratch = false;
        loop {
            match pivots[column].unpack() {
                Pivot::Free => {
                    // Found a free pivot column, insert the current row here.
                    pivots[column] = PackedPivot::pack(if in_scratch {
                        let offset = reduced_rows.len();
                        reduced_rows.extend_from_slice(&scratch[leading_block..]);
                        Pivot::Reduced { offset }
                    } else {
                        Pivot::Untouched { row_index }
                    });
                    rank += 1;
                    break;
                }
                pivot => {
                    // The current row collides with an existing pivot in this column. We need to reduce it.
                    if !in_scratch {
                        rows.copy_into(row_index, &mut scratch, leading_block);
                        in_scratch = true;
                    }
                    // The basis row's pivot is `column`, so it also starts at `leading_block`.
                    match pivot {
                        Pivot::Untouched { row_index: basis_row } => {
                            rows.xor_into(basis_row, &mut scratch, leading_block);
                        }
                        Pivot::Reduced { offset } => {
                            let length = block_count - leading_block;
                            scratch[leading_block..].bitxor_assign(&reduced_rows[offset..offset + length]);
                        }
                        Pivot::Free => unreachable!("handled by the outer match"),
                    }
                    match scratch[leading_block..].iter().position(|block| !block.is_zero()) {
                        Some(leading_block_offset) => {
                            leading_block += leading_block_offset;
                        }
                        None => {
                            break;
                        }
                    };
                    let bit_in_block = scratch[leading_block].min_support().expect("block is nonzero");
                    column = leading_block * BitBlock::BLOCK_BIT_LEN + bit_in_block;
                }
            }
        }
    }
    rank
}

pub(super) fn rank_of_matrix(matrix: &AlignedBitMatrix) -> usize {
    rank_by_insertion(matrix, matrix.column_count())
}

/// The GF(2) rank of the matrix whose rows have the given set columns,
/// without building the dense matrix.
///
/// Rows that join the basis unchanged are never made dense, so on sparse,
/// local parity-check matrices the cost is close to the number of set bits
/// plus one dense row operation per collision.
///
/// # Errors
///
/// Returns an error if any row contains a column index ≥ `column_count`.
pub fn rank_of_sparse_rows(rows: &[IndexSet], column_count: usize) -> Result<usize, SparseConversionError> {
    for row in rows {
        if let Some(index) = row.max_support()
            && index >= column_count
        {
            return Err(SparseConversionError::IndexOutOfBounds {
                axis: Axis::Column,
                index,
                bound: column_count,
            });
        }
    }
    Ok(rank_by_insertion(&SparseRows(rows), column_count))
}
