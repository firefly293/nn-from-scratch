#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

#include "../include/linalg.h"

int main() {
    // Test mat_create_zeros
    Matrix mat = mat_create_zeros(3, 4);
    assert(mat.rows == 3);
    assert(mat.cols == 4);
    assert(mat.size == 12);
    for (int i = 0; i < mat.size; i++) {
        assert(mat.data[i] == 0.0);
    }

    // Test mat_idx
    *mat_idx(mat, 1, 2) = 5.0;
    assert(*mat_idx(mat, 1, 2) == 5.0);

    // Test mat_print
    printf("Matrix:\n");
    mat_print(mat);

    // Test mat_add
    Matrix mat2 = mat_create_zeros(3, 4);
    *mat_idx(mat2, 1, 2) = 3.0;
    mat_add(&mat, mat2);
    assert(*mat_idx(mat, 1, 2) == 8.0);

    // Test mat_sub
    Matrix mat3 = mat_create_zeros(3, 4);
    *mat_idx(mat3, 1, 2) = 2.0;
    mat_sub(&mat, mat3);
    assert(*mat_idx(mat, 1, 2) == 6.0);

    // Test mat_mult
    Matrix mat4 = mat_create_zeros(3, 3);
    for (int i = 0; i < mat4.size; i++) {
        mat4.data[i] = (dtype)(i + 1);
    }
    
    Matrix result = mat_mult(mat4, mat4);
    
    printf("Result of multiplication:\n");
    mat_print(result);

    // Test mat_create_rand
    Matrix mat_rand = mat_create_rand(3, 3, 0.0, 1.0, 0);
    printf("Random Matrix:\n");
    mat_print(mat_rand);

    // Free allocated memory
    mat_free(&mat);
    mat_free(&mat2);
    mat_free(&mat3);
    mat_free(&mat4);
    mat_free(&result);
    mat_free(&mat_rand);

    return EXIT_SUCCESS;
}
