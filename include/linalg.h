#ifndef _LINALG_H_INCLUDED
#define _LINALG_H_INCLUDED


typedef double dtype;

typedef struct {
    int rows;
    int cols;
    int size;
    dtype *data;

} Matrix;

// Creates a matrix with the specified dimensions and initializes it with zeros
Matrix mat_create_zeros(int rows, int cols);

// Creates a matrix with the specified dimensions and initializes it with random floating point numbers between a provided min and max, default is 0 and 1 if min and max are 0.
// Takes a seed for the random number generator, will be current time if 0.
Matrix mat_create_rand(int rows, int cols, dtype min, dtype max, unsigned int seed);

// Returns a pointer to the element at the specified row and column
dtype* mat_idx(Matrix mat, int row, int col);

// Frees the memory allocated for the matrix
void mat_free(Matrix* p_mat);

// Prints the matrix to the console
void mat_print(Matrix mat);

// Adds mat2 to p_mat1 and stores the result in p_mat1
void mat_add(Matrix* p_mat1, Matrix mat2);

// Subtracts mat2 from p_mat1 and stores the result in p_mat1
void mat_sub(Matrix* p_mat1, Matrix mat2);

// Multiplies two matrices and returns the result
Matrix mat_mult(Matrix mat1, Matrix mat2);

// Multiplies two matrices and stores the result in p_res
void mat_mult_inplace(Matrix* p_res, Matrix mat1, Matrix mat2);

// Multiplies a matrix by a scalar
void mat_mult_scalar(Matrix* p_mat, dtype scalar);

// Copies the contents of mat2 to p_mat1
void mat_copy(Matrix* p_mat1, Matrix mat2);

#endif

