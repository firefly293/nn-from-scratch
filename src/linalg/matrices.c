#include <stdio.h>
#include <stdlib.h>

typedef double dtype;

typedef struct {
    int rows;
    int cols;
    int size;
    dtype *data;

} Matrix;


Matrix create_zero_matrix(int rows, int cols)
{
    Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.size = rows * cols;
    mat.data = (dtype*)calloc(mat.size, sizeof(dtype));
    if (mat.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    return mat;
    
}
