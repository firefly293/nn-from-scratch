#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../../include/linalg.h"

void mat_vec_mult(Matrix mat, Vector* p_vec) {
    if (mat.cols != p_vec->size) {
        fprintf(stderr, "Matrix and vector dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }
    if (p_vec->data_size < mat.rows) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    p_vec->size = mat.rows;
    for (int i = 0; i < mat.rows; i++) {
        p_vec->data[i] = 0;
        for (int j = 0; j < mat.cols; j++) {
            p_vec->data[i] += (*mat_idx(mat, i, j)) * p_vec->data[j];
        }
    }
}
