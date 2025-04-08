#ifndef _ACTIVATION_H_INCLUDED
#define _ACTIVATION_H_INCLUDED

#include <stdio.h>
#include <stdlib.h>

#include "../linalg.h"

// Applies the ReLU activation function to the input 
dtype relu(dtype x);

// Applies the ReLU activation function to the input matrix
void relu_matrix(Matrix *p_mat);

#endif

