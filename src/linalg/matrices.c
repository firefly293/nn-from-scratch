#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../../include/linalg.h"

Matrix mat_create_zeros(int rows, int cols)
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

Matrix mat_create_rand(int rows, int cols, dtype min, dtype max, unsigned int seed)
{
    Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.size = rows * cols;
    mat.data = (dtype*)malloc(mat.size * sizeof(dtype));
    if (mat.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    static unsigned int last_seed = 0;
    static int initialized = 0;

    if (seed != 0 && seed != last_seed) {
        srand(seed);
        last_seed = seed;
        initialized = 1;
    }
    else if (seed == 0 && !initialized) {
        srand((unsigned int)time(NULL));
        initialized = 1;
    }
    for (int i = 0; i < mat.size; i++) {
        mat.data[i] = min + ((dtype)rand() / RAND_MAX) * (max - min);
    }
    return mat;
}

dtype* mat_idx(Matrix mat, int row, int col)
{
    if (row < 0 || row >= mat.rows || col < 0 || col >= mat.cols) {
        fprintf(stderr, "Index out of bounds\n");
        exit(EXIT_FAILURE);
    }
    return &mat.data[row * mat.cols + col];
}

void mat_free(Matrix* p_mat)
{
    free(p_mat->data);
    p_mat->data = NULL;
    p_mat->rows = 0;
    p_mat->cols = 0;
    p_mat->size = 0;
}

void mat_print(Matrix mat)
{
    for (int i = 0; i < mat.rows; i++) {
        for (int j = 0; j < mat.cols; j++) {
            printf("%+10.3lf ", *mat_idx(mat, i, j));
        }
        printf("\n");
    }
}

void mat_add(Matrix* p_mat1, Matrix mat2)
{
    if (p_mat1->rows != mat2.rows || p_mat1->cols != mat2.cols) {
        fprintf(stderr, "Matrix dimensions do not match for addition\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < p_mat1->size; i++) {
        p_mat1->data[i] += mat2.data[i];
    }
}

void mat_sub(Matrix* p_mat1, Matrix mat2)
{
    if (p_mat1->rows != mat2.rows || p_mat1->cols != mat2.cols) {
        fprintf(stderr, "Matrix dimensions do not match for subtraction\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < p_mat1->size; i++) {
        p_mat1->data[i] -= mat2.data[i];
    }
}

Matrix mat_mult(Matrix mat1, Matrix mat2)
{
    if (mat1.cols != mat2.rows) {
        fprintf(stderr, "Matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }
    Matrix result = mat_create_zeros(mat1.rows, mat2.cols);
    for (int i = 0; i < mat1.rows; i++) {
        for (int j = 0; j < mat2.cols; j++) {
            for (int k = 0; k < mat1.cols; k++) {
                *mat_idx(result, i, j) += *mat_idx(mat1, i, k) * *mat_idx(mat2, k, j);
            }
        }
    }
    return result;
}

void mat_mult_inplace(Matrix* p_res, Matrix mat1, Matrix mat2)
{
    if (mat1.cols != mat2.rows) {
        fprintf(stderr, "Matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }
    if (p_res->rows != mat1.rows || p_res->cols != mat2.cols) {
        fprintf(stderr, "Result matrix dimensions do not match for multiplication\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < p_res->rows; i++) {
        for (int j = 0; j < p_res->cols; j++) {
            *mat_idx(*p_res, i, j) = 0;
            for (int k = 0; k < mat1.cols; k++) {
                *mat_idx(*p_res, i, j) += *mat_idx(mat1, i, k) * *mat_idx(mat2, k, j);
            }
        }
    }
}

void mat_copy(Matrix* p_mat1, Matrix mat2)
{
    if (p_mat1->rows != mat2.rows || p_mat1->cols != mat2.cols) {
        fprintf(stderr, "Matrix dimensions do not match for copy\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < p_mat1->size; i++) {
        p_mat1->data[i] = mat2.data[i];
    }
}

void mat_mult_scalar(Matrix* p_mat, dtype scalar)
{
    for (int i = 0; i < p_mat->size; i++) {
        p_mat->data[i] *= scalar;
    }
}
