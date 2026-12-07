#ifndef LAYER_BATCHNORM_H
#define LAYER_BATCHNORM_H

#include "layer.h"

typedef struct _BatchNorm {
    Layer layer;
    int channels;
    float eps;

    // model
    Mat slope_data;
    Mat mean_data;
    Mat var_data;
    Mat bias_data;

    Mat a_data;
    Mat b_data;
} BatchNorm;
// namespace ncnn
void BatchNorm_init(BatchNorm *bt);
void BatchNorm_deinit(Layer * ly);

#endif // LAYER_BATCHNORM_H
