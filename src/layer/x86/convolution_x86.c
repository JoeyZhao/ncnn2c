// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2017 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#include "convolution_x86.h"

#include "platform.h"

#include "layer_type.h"
#include <xmmintrin.h>

#include "convolution_sgemm.h"
#include "convolution_sgemm_int8.h"
#include "convolution_1x1.h"
#include "convolution_1x1_int8.h"
#include "convolution_3x3.h"
#include "convolution_3x3_int8.h"
#include "convolution_5x5.h"
#include "convolution_5x5_int8.h"
#include "convolution_7x7.h"
#include "convolution_7x7_int8.h"

DEFINE_LAYER_CREATOR(Convolution_x86)

static int _Convolution_x86_create_pipeline(Layer *ly,const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution_x86* pConx86 = (Convolution_x86*)ly;
    Option opt_cpu = *opt;
    opt_cpu.use_vulkan_compute = false;

    if (pConx86->conv.activation_type == 1) {
        pConx86->activation = create_layer(LayerType_ReLU);

        ParamDict pd;
        ParamDict_init(&pd);
        pConx86->activation->load_param(pConx86->activation,&pd);
    } else if (pConx86->conv.activation_type == 2) {
        pConx86->activation = create_layer(LayerType_ReLU);

        ParamDict pd;
        ParamDict_init(&pd);
        // pd.set(0, activation_params[0]); // slope
        float* pGetParam = (float*)pConx86->conv.activation_params.data;
        ParamDict_set_float(&pd,0,pGetParam[0]);

        // activation->load_param(pd);
        pConx86->activation->load_param(pConx86->activation,&pd);
        
    } else if (pConx86->conv.activation_type == 3) {
        // activation = ncnn::create_layer(ncnn::LayerType::Clip);
        pConx86->activation = create_layer(LayerType_Clip);

        // ncnn::ParamDict pd;
        // pd.set(0, activation_params[0]); // min
        // pd.set(1, activation_params[1]); // max
        // activation->load_param(pd);
        ParamDict pd;
        ParamDict_init(&pd);
        float* pGetParam = (float*)pConx86->conv.activation_params.data;
        ParamDict_set_float(&pd,0,pGetParam[0]);
        ParamDict_set_float(&pd,1,pGetParam[1]);
        pConx86->activation->load_param(pConx86->activation,&pd);

    } else if (pConx86->conv.activation_type == 4) {
        // activation = ncnn::create_layer(ncnn::LayerType::Sigmoid);

        // ncnn::ParamDict pd;
        // activation->load_param(pd);
        pConx86->activation = create_layer(LayerType_Sigmoid);
        ParamDict pd;
        ParamDict_init(&pd);
        pConx86->activation->load_param(pConx86->activation,&pd);
 
    }

    // if (activation) {
    //     activation->create_pipeline(opt_cpu);
    if (pConx86->activation) {
        pConx86->activation->create_pipeline(pConx86->activation,&opt_cpu);    
    }

    // use_winograd3x3 = false;
    pConx86->use_winograd3x3 = false;
    if (opt->use_winograd_convolution && pConx86->conv.kernel_w == 3 && pConx86->conv.kernel_h == 3 && pConx86->conv.dilation_w == 1 && pConx86->conv.dilation_h == 1 &&
        pConx86->conv.stride_w == 1 && pConx86->conv.stride_h == 1) {
        int num_input = pConx86->conv.weight_data_size / 9 / pConx86->conv.num_output;
        // winograd is slow on small channel count
        if (num_input >= 16 && pConx86->conv.num_output >= 16)
            pConx86->use_winograd3x3 = true;
    }

    if (pConx86->use_winograd3x3) {
        int num_input = pConx86->conv.weight_data_size / 9 / pConx86->conv.num_output;

        if (pConx86->conv.use_int8_inference)
            // conv3x3s1_winograd23_transform_kernel_int8_sse(weight_data, weight_3x3_winograd23_data, num_input,
            // num_output);
            conv3x3s1_winograd43_transform_kernel_int8_sse(&(pConx86->conv.weight_data), &(pConx86->weight_3x3_winograd23_data), num_input,
                                                           pConx86->conv.num_output);
        else
            conv3x3s1_winograd23_transform_kernel_sse(&pConx86->conv.weight_data, &pConx86->weight_3x3_winograd23_data, num_input, pConx86->conv.num_output);
        //             conv3x3s1_winograd43_transform_kernel_sse(weight_data, weight_3x3_winograd43_data, num_input,
        //             num_output);
    }

    if (pConx86->conv.use_int8_inference == false) {
        int kernel_size = pConx86->conv.kernel_w * pConx86->conv.kernel_h;
        int num_input = pConx86->conv.weight_data_size / kernel_size / pConx86->conv.num_output;

        conv_im2col_sgemm_transform_kernel_sse(&(pConx86->conv.weight_data), &(pConx86->weight_sgemm_data), num_input, pConx86->conv.num_output, kernel_size);
    }

    return 0;
}

static int _Convolution_x86_destroy_pipeline(Layer* ly,const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution_x86* pConx86 = (Convolution_x86*)ly;

    Option opt_cpu = *opt;
    opt_cpu.use_vulkan_compute = false;

    if (pConx86->activation) {
        pConx86->activation->destroy_pipeline(pConx86->activation,&opt_cpu);
        // delete pConx86->activation;
        // Layer_deinit();//todo
        free(ly);
        pConx86->activation = 0;
    }

    return 0;
}

static int _Convolution_x86_forwardDilation(Convolution_x86* pConx86,const Mat *bottom_blob, Mat *top_blob, conv_func conv, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    size_t elemsize = bottom_blob->elemsize;

    const int kernel_size = pConx86->conv.kernel_w;
    const int stride = pConx86->conv.stride_w;
    const int dilation = pConx86->conv.dilation_w;
    const int kernel_extent = dilation * (kernel_size - 1) + 1;

    // Mat bottom_blob_bordered = bottom_blob;
    Mat bottom_blob_bordered = Mat_default_init();
    Mat_assignment(&bottom_blob_bordered,bottom_blob);

    if (pConx86->conv.pad_left > 0 || pConx86->conv.pad_right > 0 || pConx86->conv.pad_top > 0 || pConx86->conv.pad_bottom > 0) {
        Option opt_b = *opt;
        opt_b.blob_allocator = opt->workspace_allocator;
        copy_make_border(bottom_blob, &bottom_blob_bordered, pConx86->conv.pad_top, pConx86->conv.pad_bottom, pConx86->conv.pad_left, pConx86->conv.pad_right, BORDER_CONSTANT,
                         pConx86->conv.pad_value, &opt_b);
        // if (bottom_blob_bordered.empty())
         if (Mat_empty(&bottom_blob_bordered))
            return -100;

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    } else if (pConx86->conv.pad_left == -233 && pConx86->conv.pad_right == -233 && pConx86->conv.pad_top == -233 && pConx86->conv.pad_bottom == -233) {
        int wpad = kernel_extent + (w - 1) / stride * stride - w;
        int hpad = kernel_extent + (h - 1) / stride * stride - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(bottom_blob, &bottom_blob_bordered, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2,
                             BORDER_CONSTANT, pConx86->conv.pad_value, &opt_b);
            if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    } else if (pConx86->conv.pad_left == -234 && pConx86->conv.pad_right == -234 && pConx86->conv.pad_top == -234 && pConx86->conv.pad_bottom == -234) {
        int wpad = kernel_extent + (w - 1) / stride * stride - w;
        int hpad = kernel_extent + (h - 1) / stride * stride - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;//是否需要深拷贝？
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(bottom_blob, &bottom_blob_bordered, hpad - hpad / 2, hpad / 2, wpad - wpad / 2, wpad / 2,
                             BORDER_CONSTANT, pConx86->conv.pad_value, &opt_b);
            if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }

    int outw = (w - kernel_extent) / stride + 1;
    int outh = (h - kernel_extent) / stride + 1;

    // top_blob.create(outw, outh, num_output, elemsize, opt->blob_allocator);
    Mat_dim_create(top_blob,outw, outh, pConx86->conv.num_output, elemsize, opt->blob_allocator);
    if (Mat_empty(top_blob))
        return -100;

    // Make (dilation * dilation) batches
    Mat inner_bottom_blob = Mat_default_init();
    Mat inner_top_blob = Mat_default_init();
    for (int x = 0; x < dilation; x++) {
        for (int y = 0; y < dilation; y++) {
            int inner_w = (w - y + dilation - 1) / dilation;
            int inner_h = (h - x + dilation - 1) / dilation;

            int inner_outw = (inner_w - kernel_size) / stride + 1;
            int inner_outh = (inner_h - kernel_size) / stride + 1;

            // inner_bottom_blob.create(inner_w, inner_h, bottom_blob.c, elemsize, opt.workspace_allocator);
            // if (inner_bottom_blob.empty())
            Mat_dim_create(&inner_bottom_blob,inner_w, inner_h, bottom_blob->c, elemsize, opt->workspace_allocator);
            if (Mat_empty(&inner_bottom_blob))
                return -100;

            // inner_top_blob.create(inner_outw, inner_outh, num_output, elemsize, opt.workspace_allocator);
            // if (inner_top_blob.empty())
            Mat_dim_create(&inner_top_blob,inner_outw, inner_outh, pConx86->conv.num_output, elemsize, opt->workspace_allocator);
            if (Mat_empty(&inner_top_blob))
                return -100;

// #pragma omp parallel for num_threads(opt->num_threads)
            for (int c = 0; c < bottom_blob->c; c++) {
                // float *outptr = inner_bottom_blob.channel(c);
                Mat inner_bottom_mat = Mat_channel(&inner_bottom_blob,c);
                float *outptr = (float*)inner_bottom_mat.data;

                for (int i = 0; i < inner_h; i++) {
                    // const float *ptr = (const float *)bottom_blob_bordered.channel(c) + dilation * i * w + x * w + y;
                   float *ptr  = (float*)Mat_channel(&bottom_blob_bordered,c).data + dilation * i * w + x * w + y;                  
                    for (int j = 0; j < inner_w; j++) {
                        outptr[j] = ptr[j * dilation];
                    }
                    outptr += inner_w;
                }
            }

            Option opt_g = *opt;
            opt_g.blob_allocator = inner_top_blob.allocator;
            if (kernel_size == 7) {
                // FIXME conv7x7s1_sse use sgemm
                conv(&inner_bottom_blob, &inner_top_blob, &pConx86->weight_sgemm_data, &pConx86->conv.bias_data, &opt_g);
            } else {
                conv(&inner_bottom_blob, &inner_top_blob, &pConx86->conv.weight_data, &pConx86->conv.bias_data, &opt_g);
            }

// #pragma omp parallel for num_threads(opt->num_threads)
            for (int c = 0; c < pConx86->conv.num_output; c++) {
                // float *outptr = (float *)top_blob.channel(c) + x * outw + y;
                  float *outptr  = (float*)Mat_channel(top_blob,c).data;
                for (int i = 0; i < inner_outh; i++) {
                    // const float *ptr = (const float *)inner_top_blob.channel(c) + i * inner_outw;
                    float *ptr  = (float*)Mat_channel(&inner_top_blob,c).data + i * inner_outw;
                    for (int j = 0; j < inner_outw; j++) {
                        outptr[j * dilation] = ptr[j];
                    }
                    outptr += dilation * outw;
                }
            }
        }
    }
    Mat_release(&bottom_blob_bordered);
    Mat_release(&inner_bottom_blob);
    Mat_release(&inner_top_blob);
    return 0;
}

static int _Convolution_x86_forward_mat(Layer* ly,const Mat* bottom_blob, Mat* top_blob, const Option *opt) {
    // convolv with NxN kernel
    // value = value + bias
    Convolution_x86* pConx86 = (Convolution_x86*)ly;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (bottom_blob->dims != 3) {
        // return Convolution::forward(bottom_blob, top_blob, opt);
        Convolution tempcon;
        Convolution_init(&tempcon);
        int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
        Convolution_deinit((Layer*)&tempcon);
        return ret;
    }

    if (pConx86->conv.kernel_w != pConx86->conv.kernel_h || pConx86->conv.stride_w != pConx86->conv.stride_h) {
        // return Convolution::forward(bottom_blob, top_blob, opt);
        Convolution tempcon;
        Convolution_init(&tempcon);
        int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
        Convolution_deinit((Layer*)&tempcon);
        return ret;
    }

    const int kernel_size = pConx86->conv.kernel_w;
    const int stride = pConx86->conv.stride_w;

    if (kernel_size > 7 || stride > 7 || pConx86->conv.dilation_w != pConx86->conv.dilation_h) {
        // return Convolution::forward(bottom_blob, top_blob, opt);
        Convolution tempcon;
        Convolution_init(&tempcon);
        int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
        Convolution_deinit((Layer*)&tempcon);
         return ret;
    }

    typedef void (*conv_func)(const Mat* , Mat* , const Mat* , const Mat* , const Option *);

    // kernel_size x stride
    conv_func conv_func_table[7][4] = {
        {conv1x1s1_sse, conv1x1s2_sse, 0, 0}, // kernel_size = 1
        {0, 0, 0, 0},                         // kernel_size = 2
        {conv3x3s1_sse, conv3x3s2_sse, 0, 0}, // kernel_size = 3
        {0, 0, 0, 0},                         // kernel_size = 4
        {conv5x5s1_sse, conv5x5s2_sse, 0, 0}, // kernel_size = 5
        {0, 0, 0, 0},                         // kernel_size = 6
        {conv7x7s1_sse, conv7x7s2_sse, 0, 0}  // kernel_size = 7
    };

    typedef void (*conv_int8_dequant_func)(const Mat* , Mat* , const Mat* , const Mat* , vector* /*float*/,
                                           const Option *);
    typedef void (*conv_int8_requant_func)(const Mat* , Mat* , const Mat* , const Mat* , vector* /*float*/,
                                           const Option *);

    // kernel_size x stride
    conv_int8_dequant_func conv_int8_dequant_func_table[7][4] = {
        {conv1x1s1_int8_dequant_sse, conv1x1s2_int8_dequant_sse, 0, 0}, // kernel_size = 1
        {0, 0, 0, 0},                                                   // kernel_size = 2
        {
            conv3x3s1_int8_dequant_sse,
            conv3x3s2_int8_dequant_sse,
            0,
            0,
        },                                                              // kernel_size = 3
        {0, 0, 0, 0},                                                   // kernel_size = 4
        {conv5x5s1_int8_dequant_sse, conv5x5s2_int8_dequant_sse, 0, 0}, // kernel_size = 5
        {0, 0, 0, 0},                                                   // kernel_size = 6
        {conv7x7s1_int8_dequant_sse, conv7x7s2_int8_dequant_sse, 0, 0}  // kernel_size = 7
    };

    conv_int8_requant_func conv_int8_requant_func_table[7][4] = {
        {conv1x1s1_int8_requant_sse, conv1x1s2_int8_requant_sse, 0, 0}, // kernel_size = 1
        {0, 0, 0, 0},                                                   // kernel_size = 2
        {
            conv3x3s1_int8_requant_sse,
            conv3x3s2_int8_requant_sse,
            0,
            0,
        },                                                              // kernel_size = 3
        {0, 0, 0, 0},                                                   // kernel_size = 4
        {conv5x5s1_int8_requant_sse, conv5x5s2_int8_requant_sse, 0, 0}, // kernel_size = 5
        {0, 0, 0, 0},                                                   // kernel_size = 6
        {conv7x7s1_int8_requant_sse, conv7x7s2_int8_requant_sse, 0, 0}  // kernel_size = 7
    };

    conv_func conv = 0;
    conv_int8_dequant_func conv_int8_dequant = 0;
    conv_int8_requant_func conv_int8_requant = 0;

    if (pConx86->conv.use_int8_inference) {
        if (pConx86->conv.use_int8_requantize)
            conv_int8_requant = conv_int8_requant_func_table[kernel_size - 1][stride - 1];
        else
            conv_int8_dequant = conv_int8_dequant_func_table[kernel_size - 1][stride - 1];
        if ((!conv_int8_requant) && (!conv_int8_dequant)) {
            // return Convolution::forward(bottom_blob, top_blob, opt);
            Convolution tempcon;
            Convolution_init(&tempcon);
            int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
            Convolution_deinit((Layer*)&tempcon);
            return ret;
        }
    } else {
        conv = conv_func_table[kernel_size - 1][stride - 1];
        if (!conv) {
            // return Convolution::forward(bottom_blob, top_blob, opt);
            Convolution tempcon;
            Convolution_init(&tempcon);
            int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
            Convolution_deinit((Layer*)&tempcon);
            return ret;
        }

        if (pConx86->conv.dilation_w != 1) {
            if (stride != 1){
            // return Convolution::forward(bottom_blob, top_blob, opt);
                Convolution tempcon;
                Convolution_init(&tempcon);
                int ret = tempcon.layer.forward_mat(ly,bottom_blob, top_blob, opt);
                Convolution_deinit((Layer*)(&tempcon));
                return ret;
                }

            return _Convolution_x86_forwardDilation(pConx86,bottom_blob, top_blob, conv, opt);
        }
    }

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    size_t elemsize = bottom_blob->elemsize;

    Mat bottom_blob_unbordered = Mat_default_init();
    Mat_assignment(&bottom_blob_unbordered, bottom_blob);
    if (pConx86->conv.use_int8_inference && elemsize != 1) {
        Mat bottom_blob_int8 = Mat_default_init();
        // bottom_blob_int8.create(w, h, channels, (size_t)1u, opt.workspace_allocator);
        Mat_dim_create(&bottom_blob_int8,w, h, channels, (size_t)1u, opt->workspace_allocator);
        if (Mat_empty(&bottom_blob_int8))
            return -100;

        // quantize, scale and round to nearest
        {
            Option opt_g = *opt;
            opt_g.blob_allocator = bottom_blob_int8.allocator;
            pConx86->conv.quantize->forward_mat(ly,bottom_blob, &bottom_blob_int8, &opt_g);
        }

        Mat_assignment(&bottom_blob_unbordered, &bottom_blob_int8);
        Mat_release(&bottom_blob_int8);
    }

    Mat bottom_blob_bordered = Mat_default_init();
    Mat_assignment(&bottom_blob_bordered, &bottom_blob_unbordered);
    if (pConx86->conv.pad_left > 0 || pConx86->conv.pad_right > 0 || pConx86->conv.pad_top > 0 || pConx86->conv.pad_bottom > 0) {
        Option opt_b = *opt;
        opt_b.blob_allocator = opt->workspace_allocator;
        copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, pConx86->conv.pad_top, pConx86->conv.pad_bottom, pConx86->conv.pad_left, pConx86->conv.pad_right,
                         BORDER_CONSTANT, pConx86->conv.pad_value, &opt_b);
        // if (bottom_blob_bordered.empty())
         if (Mat_empty(&bottom_blob_bordered))
            return -100;

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    } else if (pConx86->conv.pad_left == -233 && pConx86->conv.pad_right == -233 && pConx86->conv.pad_top == -233 && pConx86->conv.pad_bottom == -233) {
        int wpad = kernel_size + (w - 1) / stride * stride - w;
        int hpad = kernel_size + (h - 1) / stride * stride - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, hpad / 2, hpad - hpad / 2, wpad / 2,
                             wpad - wpad / 2, BORDER_CONSTANT, pConx86->conv.pad_value, &opt_b);
        // if (bottom_blob_bordered.empty())
         if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    } else if (pConx86->conv.pad_left == -234 && pConx86->conv.pad_right == -234 && pConx86->conv.pad_top == -234 && pConx86->conv.pad_bottom == -234) {
        int wpad = kernel_size + (w - 1) / stride * stride - w;
        int hpad = kernel_size + (h - 1) / stride * stride - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, hpad - hpad / 2, hpad / 2, wpad - wpad / 2,
                             wpad / 2, BORDER_CONSTANT, pConx86->conv.pad_value, &opt_b);
            // if (bottom_blob_bordered.empty())
                if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }

    int outw = (w - kernel_size) / stride + 1;
    int outh = (h - kernel_size) / stride + 1;

    // int8
    if (pConx86->conv.use_int8_inference) {
        if (pConx86->conv.use_int8_requantize == true) {
            Mat top_blob_tm;
            // top_blob_tm.create(outw, outh, num_output, (size_t)4u, opt.workspace_allocator);
            // if (top_blob_tm.empty())
            Mat_dim_create(&top_blob_tm,outw, outh, pConx86->conv.num_output, (size_t)4u, opt->workspace_allocator);
            if(Mat_empty(&top_blob_tm))
                return -100;

            // top_blob.create(outw, outh, num_output, (size_t)1u, opt.blob_allocator);
            // if (top_blob.empty())
            Mat_dim_create(top_blob,outw, outh, pConx86->conv.num_output, (size_t)1u, opt->blob_allocator);
            if(Mat_empty(top_blob))
                return -100;

            if (pConx86->use_winograd3x3) {
                // conv3x3s1_winograd23_int8_sse(bottom_blob_bordered, top_blob_tm, weight_3x3_winograd23_data, opt);
                conv3x3s1_winograd43_int8_sse(&bottom_blob_bordered, &top_blob_tm, &pConx86->weight_3x3_winograd23_data, opt);

// requantize, reverse scale inplace
// #pragma omp parallel for num_threads(opt->num_threads)
                for (int p = 0; p < pConx86->conv.num_output; p++) {
                    Option opt_g = *opt;
                    opt_g.num_threads = 1;
                    opt_g.blob_allocator = top_blob->allocator;

                    // Mat top_blob_tm_g = top_blob_tm.channel_range(p, 1);
                    // Mat top_blob_g = top_blob.channel_range(p, 1);
                    // requantize_ops[p]->forward(top_blob_tm_g, top_blob_g, opt_g);
                    Mat top_blob_tm_g = Mat_channel_range(&top_blob_tm, p, 1);
                    Mat top_blob_g = Mat_channel_range(top_blob, p, 1);
                    Layer *pLy = (Layer*)vector_get_data(pConx86->conv.requantize_ops, p);
                    pLy->forward_mat(pLy, &top_blob_tm_g, &top_blob_g, &opt_g);
                }
            } else {
                conv_int8_requant(&bottom_blob_bordered, top_blob, &(pConx86->conv.weight_data), &(pConx86->conv.bias_data), (pConx86->conv.requantize_scales), opt);
            }
            Mat_release(&top_blob_tm);
        } else {
            // top_blob.create(outw, outh, pConx86->conv.num_output, (size_t)4u, opt->blob_allocator);
            // if (top_blob.empty())
            Mat_dim_create(top_blob,outw, outh, pConx86->conv.num_output, (size_t)4u, opt->blob_allocator);
            if(Mat_empty(top_blob))
                return -100;

            if (pConx86->use_winograd3x3) {
                // conv3x3s1_winograd23_int8_sse(bottom_blob_bordered, top_blob, weight_3x3_winograd23_data, opt);
                conv3x3s1_winograd43_int8_sse(&bottom_blob_bordered, top_blob, &pConx86->weight_3x3_winograd23_data, opt);

// dequantize, reverse scale inplace
// #pragma omp parallel for num_threads(opt->num_threads)
                for (int p = 0; p < pConx86->conv.num_output; p++) {
                    Option opt_g = *opt;
                    opt_g.num_threads = 1;
                    opt_g.blob_allocator = top_blob->allocator;

                    // Mat top_blob_g = top_blob.channel_range(p, 1);
                    // dequantize_ops[p]->forward_inplace(top_blob_g, opt_g);
                    Mat top_blob_g = Mat_channel_range(top_blob, p, 1);
                    Layer *pLy = (Layer*)vector_get_data(pConx86->conv.requantize_ops, p);
                    pLy->forward_inplace_mat(pLy, &top_blob_g, &opt_g);
                }
            } else
                conv_int8_dequant(&bottom_blob_bordered, top_blob, &pConx86->conv.weight_data, &pConx86->conv.bias_data, pConx86->conv.dequantize_scales, opt);
        }

        if (pConx86->activation) {
            //activation->forward_inplace(top_blob, opt);
            pConx86->activation->forward_inplace_mat(pConx86->activation,top_blob, opt);
        }

        Mat_release(&bottom_blob_unbordered);
        Mat_release(&bottom_blob_bordered);
        return 0;
    }

    // float32
    // top_blob.create(outw, outh, num_output, elemsize, opt.blob_allocator);
    // if (top_blob.empty())
    Mat_dim_create(top_blob,outw, outh, pConx86->conv.num_output, elemsize, opt->blob_allocator);
    if(Mat_empty(top_blob))
        return -100;

    if (pConx86->use_winograd3x3 && outw >= 8 && outh >= 8) {
        conv3x3s1_winograd23_sse(&bottom_blob_bordered, top_blob, &pConx86->weight_3x3_winograd23_data, &pConx86->conv.bias_data, opt);
        //         conv3x3s1_winograd43_sse(bottom_blob_bordered, top_blob, weight_3x3_winograd43_data, bias_data, opt);
    } else
        // conv(bottom_blob_bordered, top_blob, weight_data, bias_data, opt);
        conv_im2col_sgemm_sse(&bottom_blob_bordered, top_blob, &pConx86->weight_sgemm_data, &pConx86->conv.bias_data, pConx86->conv.kernel_w, pConx86->conv.kernel_h,
                              pConx86->conv.stride_w, pConx86->conv.stride_h, opt);

    if (pConx86->activation) {
        // activation->forward_inplace(top_blob, opt);
        pConx86->activation->forward_inplace_mat(pConx86->activation,top_blob, opt);
    }
	Mat_release(&bottom_blob_bordered);
	Mat_release(&bottom_blob_unbordered);
    return 0;
}

void Convolution_x86_init(Convolution_x86* pconv) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer* ly = (Layer*) pconv;
    Convolution* pC = (Convolution*) pconv;
    Convolution_init(pC);
    pconv->activation = 0;
    ly->Layer_release = Convolution_x86_deinit;
    ly->create_pipeline = _Convolution_x86_create_pipeline;
    ly->destroy_pipeline = _Convolution_x86_destroy_pipeline;
    ly->forward_mat = _Convolution_x86_forward_mat;
    pconv->forwardDilation = _Convolution_x86_forwardDilation;
    pconv->weight_3x3_winograd23_data = Mat_default_init();
    pconv->weight_sgemm_data = Mat_default_init();
    
}
void Convolution_x86_deinit(Layer *ly)
{   Convolution_x86* pconv = (Convolution_x86*) ly;
    Convolution* pC = (Convolution*) ly;
    Convolution_deinit((Layer*)pC);
    Mat_deinit(&pconv->weight_3x3_winograd23_data);
    Mat_deinit(&pconv->weight_sgemm_data);
}

