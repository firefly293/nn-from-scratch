#ifndef _ACTIVATION_H_INCLUDED
#define _ACTIVATION_H_INCLUDED

#include <stdio.h>
#include <stdlib.h>

#include "../linalg.h"

typedef void (*activation_func)(Matrix *p_mat);
typedef dtype (*activation_derivative_func)(dtype x);

// Applies the ReLU activation function to the input 
dtype relu(dtype x);

// Applies the ReLU activation function to the input matrix
void relu_mat(Matrix *p_mat);

// Computes the derivative of the ReLU activation function
dtype relu_derivative(dtype x);


// Applies the leaky ReLU activation function to the input
dtype leaky_relu(dtype x);

// Applies the leaky ReLU activation function to the input matrix
void leaky_relu_mat(Matrix *p_mat);

// Computes the derivative of the leaky ReLU activation function
dtype leaky_relu_derivative(dtype x);


// Applies a polynomial approximation of the sigmoid activation function to the input
dtype approx_sigmoid(dtype x);

// Applies a polynomial approximation of the sigmoid activation function to the input matrix
void approx_sigmoid_mat(Matrix *p_mat);

// Computes the derivative of the polynomial approximation of the sigmoid activation function
dtype approx_sigmoid_derivative(dtype x);


// Applies the identity activation function to the input
dtype identity(dtype x);

// Applies the identity activation function to the input matrix
void identity_mat(Matrix *p_mat);

// Computes the derivative of the identity activation function
dtype identity_derivative(dtype x);

#endif

