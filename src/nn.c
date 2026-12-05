#include "tensor.h" 



void relu(Tensor *t) { 
	if(t == NULL) { exit(1); }

	for(int i = 0; i < t->size; i++) {
		if(t->data[i] < 0.0f) t->data[i] = 0.0f; 
	}
}

void sigmoid_inplace(Tensor *t) { 

	if(t == NULL) { exit(1); } 
	
	for(int i = 0; i < t->size; i++) {
		t->data[i] = 1.0f / (1.0f + expf(-t->data[i])); 
	}
} 

Tensor *softmax(Tensor *t) { 
	if(t == NULL) { exit(1); } 
	
	//check if input tensor is contiguous
	if(!tensor_is_contiguous(t)) {
		fprintf(stderr, "softmax: input must be contiguous\n"); 
		exit(1); 
	}

	Tensor *c = tensor_create(t->shape, t->ndim); 
	if(c == NULL) { 
		exit(1); 
	} 
	

	//compute the row length 
	int n = t->shape[t->ndim - 1];
	int rows = t->size / n;
	
	//wrap the three passes over r from 0 to rows 
	for(int r = 0; r < rows; r++) {
		//Find the max value 
		float max_val = t->data[r * n]; 
		for(int i = 0; i < n; i++) {
			if (t->data[r * n + i] > max_val) max_val = t->data[r * n + i];
		}

		//subtract by max, exponentiate and accumulate sum 
		float sum = 0.0f; 
		for(int i = 0; i < n; i++) {
			c->data[r * n + i] = expf(t->data[r * n + i] - max_val); 
			sum += c->data[r * n + i];  
		}

		//Divide by the sum 
		for(int i = 0; i < n; i++) {
			c->data[r * n + i] /= sum; 
		}
	}

	return c; 

} 

Tensor *linear_forward(Tensor *x, Tensor *W, Tensor *b) {
	if( x == NULL || W == NULL || b == NULL) { 
		fprintf(stderr, "linear_forward_failed: NULL inputs given \n"); 
		exit(1); 
	} 

	Tensor *c = tensor_matmul(x, W); 
	
	//Add the bias 
	for(int i = 0; i < c->shape[0]; i++)
		for(int j = 0; j < c->shape[1]; j++)
			c->data[i * c->shape[1] + j] += b->data[j]; 
	
	return c; 
}
