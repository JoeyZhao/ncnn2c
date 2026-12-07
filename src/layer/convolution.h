#ifndef LAYER_CONVOLUTION_H
#define LAYER_CONVOLUTION_H

#include "layer.h"

typedef struct _Convolution {
    Layer layer;

    int num_output;
    int kernel_w;
    int kernel_h;
    int dilation_w;
    int dilation_h;
    int stride_w;
    int stride_h;
    int pad_left; // -233=SAME_UPPER -234=SAME_LOWER
    int pad_right;
    int pad_top;
    int pad_bottom;
    float pad_value;
    int bias_term;

    int weight_data_size;

    int int8_scale_term;

    // 0=none 1=relu 2=leakyrelu 3=clip 4=sigmoid
    int activation_type;
    Mat activation_params;

    // model
    Mat weight_data;
    Mat bias_data;

    Mat weight_data_int8_scales;
    float bottom_blob_int8_scale;
    float top_blob_int8_scale;

    bool use_int8_inference;
    bool use_int8_requantize;

    Layer *quantize;
    vector* dequantize_ops; // Layer *
    vector* requantize_ops; // Layer *

    // merge de/requantize op into convolution op
    vector* dequantize_scales; // float
    vector* requantize_scales; // float

    // implementation type, 0 means do not use auto pack model
    int impl_type;
    int (*create_requantize_op)(struct _Convolution *pcv);
} Convolution;

void Convolution_init(Convolution *cv);
void Convolution_deinit(Layer *ly);

#endif // LAYER_CONVOLUTION_H
