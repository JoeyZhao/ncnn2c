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

#include "convolution.h"
#include "layer_type.h"
#include "vector.h"
DEFINE_LAYER_CREATOR(Convolution)
static int _convolution_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution *pcv = (Convolution*)ly;
    pcv->num_output = ParamDict_get_int(pd, 0, 0);
    pcv->kernel_w = ParamDict_get_int(pd, 1, 0);
    pcv->kernel_h = ParamDict_get_int(pd, 11, pcv->kernel_w);
    pcv->dilation_w = ParamDict_get_int(pd, 2, 1);
    pcv->dilation_h = ParamDict_get_int(pd, 12, pcv->dilation_w);
    pcv->stride_w = ParamDict_get_int(pd, 3, 1);
    pcv->stride_h = ParamDict_get_int(pd, 13, pcv->stride_w);
    pcv->pad_left = ParamDict_get_int(pd, 4, 0);
    pcv->pad_right = ParamDict_get_int(pd, 15, pcv->pad_left);
    pcv->pad_top = ParamDict_get_int(pd, 14, pcv->pad_left);
    pcv->pad_bottom = ParamDict_get_int(pd, 16, pcv->pad_top);
    pcv->pad_value = ParamDict_get_float(pd, 18, 0.f);
    pcv->bias_term = ParamDict_get_int(pd, 5, 0);
    pcv->weight_data_size = ParamDict_get_int(pd, 6, 0);
    pcv->int8_scale_term = ParamDict_get_int(pd, 8, 0);
    pcv->activation_type = ParamDict_get_int(pd, 9, 0);
    Mat tmp = Mat_default_init();
    pcv->activation_params = ParamDict_get_mat(pd, 10, &tmp);
    pcv->impl_type = ParamDict_get_int(pd, 17, 0);
    Mat_release(&tmp);
    return 0;
}

static int _convolution_load_model(Layer *ly, const ModelBin *mb) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution *pcv = (Convolution*)ly;

    pcv->weight_data = mb->vec_load((struct _ModelBin *)mb, pcv->weight_data_size, 0);
    if (Mat_empty(&(pcv->weight_data)))
        return -100;

    if (pcv->bias_term) {
        pcv->bias_data = mb->vec_load((struct _ModelBin *)mb, pcv->num_output, 1);
        if (Mat_empty(&(pcv->bias_data)))
            return -100;
    }

    if (pcv->int8_scale_term) {
        pcv->weight_data_int8_scales = mb->vec_load((struct _ModelBin *)mb, pcv->num_output, 1);
        float *ptr = (float*)(mb->vec_load((struct _ModelBin *)mb, 1, 1).data);
        pcv->bottom_blob_int8_scale = ptr[0];
    }

    return 0;
}

static int _convolution_create_pipeline(Layer *ly, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution *pcv = (Convolution*)ly;
    Option opt_cpu = *opt;
    opt_cpu.use_vulkan_compute = false;

    pcv->use_int8_inference = opt->use_int8_inference;

    if (pcv->int8_scale_term == 0)
        pcv->use_int8_inference = false;

    bool weight_data_is_int8 = (pcv->weight_data.elemsize == (size_t)1u);
    bool weight_data_is_float32 = (pcv->weight_data.elemsize == (size_t)4u);

    if (weight_data_is_int8 && !pcv->use_int8_inference) {
        fprintf(stderr, "quantized int8 weight loaded but use_int8_inference disabled\n");
        return -1;
    }

    // runtime quantize the weight data
    if (weight_data_is_float32 && pcv->use_int8_inference) {
        // quantize weight to int8
        Mat int8_weight_data = Mat_vec_init(pcv->weight_data_size, (size_t)1u, 0);
        if (Mat_empty(&int8_weight_data))
            return -100;

        const int weight_data_size_output = pcv->weight_data_size / pcv->num_output;

        for (int n = 0; n < pcv->num_output; n++) {
            Layer *op = create_layer(LayerType_Quantize);

            ParamDict pd;
            ParamDict_init(&pd);
            float fval = ((float*)(pcv->weight_data_int8_scales.data))[n];
            // pd.set(0, pcv->weight_data_int8_scales[n]); // scale
            ParamDict_set_float(&pd, 0, fval);

            // op->load_param(pd);
            op->load_param(op, &pd);
            // op->create_pipeline(opt_cpu);
            op->create_pipeline(op, opt);

            Option opt2 = Option_init();
            opt2.blob_allocator = int8_weight_data.allocator;

            const Mat weight_data_n = Mat_range(&(pcv->weight_data), weight_data_size_output * n, weight_data_size_output);
            Mat int8_weight_data_n = Mat_range(&int8_weight_data, weight_data_size_output * n, weight_data_size_output);
            op->forward_mat(op, &weight_data_n, &int8_weight_data_n, &opt2);
            Mat_release((Mat*)&weight_data_n);
            Mat_release(&int8_weight_data_n);
            free(op);
        }
        Mat_assignment(&pcv->weight_data, &int8_weight_data);
        Mat_release(&int8_weight_data);
    }

    // initial the quantize,dequantize op layer
    if (pcv->use_int8_inference) {
        pcv->quantize = create_layer(LayerType_Quantize);
        {
            ParamDict pd;
            ParamDict_init(&pd);
            // pd.set(0, bottom_blob_int8_scale); // scale
            ParamDict_get_float(&pd, 0, pcv->bottom_blob_int8_scale);
            pcv->quantize->load_param(pcv->quantize, &pd);
            pcv->quantize->create_pipeline(pcv->quantize, &opt_cpu);
        }

        vector_resize(pcv->dequantize_ops, pcv->num_output);
        for (int n = 0; n < pcv->num_output; n++) {
            Layer *pLy = create_layer(LayerType_Dequantize);
            vector_set_data(pcv->dequantize_ops, n, &pLy);
            float top_rescale = 1.f;
            if (((float*)(pcv->weight_data_int8_scales.data))[n] == 0)
                top_rescale = 0;
            else
                top_rescale = 1.f / (pcv->bottom_blob_int8_scale * ((float*)(pcv->weight_data_int8_scales.data))[n]);

            ParamDict pd;
            ParamDict_init(&pd);
            ParamDict_set_float(&pd, 0, top_rescale); // scale
            ParamDict_set_int(&pd, 1, pcv->bias_term);   // bias_term
            ParamDict_set_int(&pd, 2, 1);           // bias_data_size

            Layer* ptr = (Layer*)vector_get_data(pcv->dequantize_ops, n);
            ptr->load_param(ptr, &pd);
            ptr->create_pipeline(ptr, &opt_cpu);

            Mat weights[1];
            weights[0] = Mat_range(&(pcv->bias_data), n, 1);
            ModelBinFromMatArray md = ModelBinFromMatArray_init(weights);
            ptr->load_model(ptr, (const ModelBin*)&md);
            vector_push_data(pcv->dequantize_scales, &top_rescale);
            Mat_release(&(weights[0]));
        }
    }

    return 0;
}

int _convolution_destroy_pipeline(Layer *ly, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution *pcv = (Convolution*)ly;
    Option opt_cpu = *opt;
    opt_cpu.use_vulkan_compute = false;

    if (pcv->quantize) {
        pcv->quantize->destroy_pipeline(pcv->quantize, &opt_cpu);
        free(pcv->quantize);
        pcv->quantize = 0;
    }

    for (int i = 0; i < (int)vector_get_num(pcv->dequantize_ops); i++) {
        Layer *pLy = vector_get_data(pcv->dequantize_ops, i);
        pLy->destroy_pipeline(pLy, &opt_cpu);
        free(pLy);
    }
    vector_clear(pcv->dequantize_ops);

    for (int i = 0; i < (int)vector_get_num(pcv->requantize_ops); i++) {
        Layer *ptr = (Layer*)vector_get_data(pcv->requantize_ops, i);
        ptr->destroy_pipeline(ptr, &opt_cpu);
        free(ptr);
    }
    vector_clear(pcv->requantize_ops);
    vector_clear(pcv->dequantize_scales);
    vector_clear(pcv->requantize_scales);
    return 0;
}

int _convolution_create_requantize_op(struct _Convolution *pcv) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (!pcv->use_int8_requantize) {
        fprintf(stderr, "requantized op set but use_int8_requantize disabled\n");
        return -1;
    }
    vector_resize(pcv->requantize_ops, pcv->num_output);
    for (int n = 0; n < pcv->num_output; n++) {
        Layer *pLy = vector_get_data(pcv->requantize_ops, n);
        pLy = create_layer(LayerType_Requantize);

        float scale_in = 1.f;
        float scale_out = 1.f;

        if (((float*)(pcv->weight_data_int8_scales.data))[n] == 0) {
            scale_in = 0;
        } else {
            scale_in = 1.f / (pcv->bottom_blob_int8_scale * ((float*)(pcv->weight_data_int8_scales.data))[n]);
        }

        scale_out = pcv->top_blob_int8_scale;

        ParamDict pd;
        ParamDict_init(&pd);
        ParamDict_set_float(&pd, 0, scale_in);  // scale in
        ParamDict_set_float(&pd, 1, scale_out); // scale_out
        ParamDict_set_int(&pd, 2, pcv->bias_term); // bias_term
        ParamDict_set_int(&pd, 3, 1);         // bias_data_size

        Layer *ptr = vector_get_data(pcv->requantize_ops, n);
        ptr->load_param(ptr, &pd);

        Mat weights[1];
        weights[0] = Mat_range(&(pcv->bias_data), n, 1);
        ModelBinFromMatArray md = ModelBinFromMatArray_init(weights);
        ptr->load_model(ptr, (const ModelBin*)&md);
        vector_push_data(pcv->requantize_scales, &scale_in);
        vector_push_data(pcv->requantize_scales, &scale_out);
    }

    return 0;
}

int _convolution_forward_mat(Layer *ly, const Mat *bottom_blob, Mat *top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Convolution *pcv = (Convolution*)ly;
    // convolv with NxN kernel
    // value = value + bias

    // flattened blob, implement as InnerProduct
    if (bottom_blob->dims == 1 && pcv->kernel_w == 1 && pcv->kernel_h == 1) {
        int num_input = pcv->weight_data_size / pcv->num_output;
        if (bottom_blob->w == num_input) {
            // call InnerProduct
            Layer *op = create_layer(LayerType_InnerProduct);

            // set param
            ParamDict pd;
            ParamDict_init(&pd);
            ParamDict_set_int(&pd, 0, pcv->num_output);
            ParamDict_set_int(&pd, 1, pcv->bias_term);
            ParamDict_set_int(&pd, 2, pcv->weight_data_size);
            ParamDict_set_int(&pd, 8, pcv->int8_scale_term);

            op->load_param(op, &pd);

            // set weights
            Mat weights[4];
            weights[0] = pcv->weight_data;
            weights[1] = pcv->bias_data;

            if (pcv->int8_scale_term) {
                weights[2] = pcv->weight_data_int8_scales;
                // weights[3] = Mat(1, (size_t)4u, (void *)&bottom_blob_int8_scale);
                weights[3] = Mat_external_vec_init(1, (void *)&pcv->bottom_blob_int8_scale, (size_t)4u, 0);
            }
            ModelBinFromMatArray md = ModelBinFromMatArray_init(weights);
            op->load_model(op, (const ModelBin*)&md);

            Option opt_cpu = *opt;
            opt_cpu.use_vulkan_compute = false;
            op->create_pipeline(op, &opt_cpu);

            // forward
            op->forward_mat(op, bottom_blob, top_blob, opt);

            free(op);
            return 0;
        }
    }

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    size_t elemsize = bottom_blob->elemsize;

    //     fprintf(stderr, "Convolution input %d x %d  pad = %d %d  ksize=%d %d  stride=%d %d\n", w, h, pad_w, pad_h,
    //     kernel_w, kernel_h, stride_w, stride_h);

    const int kernel_extent_w = pcv->dilation_w * (pcv->kernel_w - 1) + 1;
    const int kernel_extent_h = pcv->dilation_h * (pcv->kernel_h - 1) + 1;

    Mat bottom_blob_unbordered = Mat_default_init();
    Mat_assignment(&bottom_blob_unbordered, bottom_blob);
    if (pcv->use_int8_inference && elemsize != 1) {
        Mat bottom_blob_int8;
        Mat_dim_create(&bottom_blob_int8, w, h, channels, (size_t)1u, opt->workspace_allocator);
        if (Mat_empty(&bottom_blob_int8))
            return -100;

        // quantize, scale and round to nearest
        {
            Option opt_g = *opt;
            opt_g.blob_allocator = bottom_blob_int8.allocator;
            pcv->quantize->forward_mat(pcv->quantize, bottom_blob, &bottom_blob_int8, &opt_g);
        }
        Mat_assignment(&bottom_blob_unbordered, &bottom_blob_int8);
        Mat_release(&bottom_blob_int8);
    }

    Mat bottom_blob_bordered = Mat_default_init();
    Mat_assignment(&bottom_blob_bordered, &bottom_blob_unbordered);
    if (pcv->pad_left > 0 || pcv->pad_right > 0 || pcv->pad_top > 0 || pcv->pad_bottom > 0) {
        Option opt_b = *opt;
        opt_b.blob_allocator = opt->workspace_allocator;
        copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, pcv->pad_top,
            pcv->pad_bottom, pcv->pad_left, pcv->pad_right, BORDER_CONSTANT, pcv->pad_value, &opt_b);
    } else if (pcv->pad_left == -233 && pcv->pad_right == -233 && pcv->pad_top == -233 && pcv->pad_bottom == -233) {
        // tensorflow padding=SAME or onnx padding=SAME_UPPER
        int wpad = kernel_extent_w + (w - 1) / pcv->stride_w * pcv->stride_w - w;
        int hpad = kernel_extent_h + (h - 1) / pcv->stride_h * pcv->stride_h - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, hpad / 2, hpad - hpad / 2, wpad / 2,
                             wpad - wpad / 2, BORDER_CONSTANT, pcv->pad_value, &opt_b);
        }
    } else if (pcv->pad_left == -234 && pcv->pad_right == -234 && pcv->pad_top == -234 && pcv->pad_bottom == -234) {
        // onnx padding=SAME_LOWER
        int wpad = kernel_extent_w + (w - 1) / pcv->stride_w * pcv->stride_w - w;
        int hpad = kernel_extent_h + (h - 1) / pcv->stride_h * pcv->stride_h - h;
        if (wpad > 0 || hpad > 0) {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(&bottom_blob_unbordered, &bottom_blob_bordered, hpad - hpad / 2, hpad / 2, wpad - wpad / 2,
                             wpad / 2, BORDER_CONSTANT, pcv->pad_value, &opt_b);
        }
    }
    if (Mat_empty(&bottom_blob_bordered))
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int outw = (w - kernel_extent_w) / pcv->stride_w + 1;
    int outh = (h - kernel_extent_h) / pcv->stride_h + 1;

    const int maxk = pcv->kernel_w * pcv->kernel_h;

    // kernel offsets
    vector* _space_ofs = vector_create(sizeof(int), NULL, NULL);
    vector_resize(_space_ofs, maxk);
    int *space_ofs = (int*)vector_get_data(_space_ofs, 0);
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w * pcv->dilation_h - pcv->kernel_w * pcv->dilation_w;
        for (int i = 0; i < pcv->kernel_h; i++) {
            for (int j = 0; j < pcv->kernel_w; j++) {
                // int* tmp = (int*)vector_get_data(_space_ofs, p1);
                // *tmp = p2;
                space_ofs[p1] = p2;
                p1++;
                p2 += pcv->dilation_w;
            }
            p2 += gap;
        }
    }

    // int8
    if (pcv->use_int8_inference) {
        if (pcv->use_int8_requantize == true) {
            Mat top_blob_tm = Mat_default_init();
            Mat_dim_create(&top_blob_tm, outw, outh, pcv->num_output, (size_t)4u, opt->workspace_allocator);
            if (Mat_empty(&top_blob_tm))
                return -100;

            Mat_dim_create(top_blob, outw, outh, pcv->num_output, (size_t)1u, opt->blob_allocator);
            if (Mat_empty(top_blob))
                return -100;

// num_output
#pragma omp parallel for num_threads(opt->num_threads)
            for (int p = 0; p < pcv->num_output; p++) {
                int *outptr = (int*)(Mat_channel(&top_blob_tm, p).data);

                for (int i = 0; i < outh; i++) {
                    for (int j = 0; j < outw; j++) {
                        int sum = 0;

                        const signed char *kptr = (const signed char *)pcv->weight_data.data + maxk * channels * p;

                        // channels
                        for (int q = 0; q < channels; q++) {
                            const Mat m = Mat_channel(&bottom_blob_bordered, q);
                            float *prowdata = Mat_row(&m, i * pcv->stride_h);
                            const signed char *sptr = (signed char*)prowdata + j * pcv->stride_w;
                            for (int k = 0; k < maxk; k++) {
                                int val = sptr[space_ofs[k]];
                                int w = kptr[k];
                                sum += val * w;
                            }

                            kptr += maxk;
                        }

                        outptr[j] = sum;
                    }

                    outptr += outw;
                }

                // requantize, reverse scale inplace
                {
                    Option opt_g = *opt;
                    opt_g.num_threads = 1;
                    opt_g.blob_allocator = top_blob->allocator;

                    Mat top_blob_tm_g = Mat_channel_range(&top_blob_tm, p, 1);
                    Mat top_blob_g = Mat_channel_range(top_blob, p, 1);
                    Layer *pLy = (Layer*)vector_get_data(pcv->requantize_ops, p);
                    pLy->forward_mat(pLy, &top_blob_tm_g, &top_blob_g, &opt_g);
                    Mat_release(&top_blob_tm_g);
                    Mat_release(&top_blob_g);
                }

                // activation relu
                if (pcv->activation_type == 1) {
                    signed char *outptr_s8 = (signed char*)Mat_channel(top_blob, p).data;

                    for (int i = 0; i < outh * outw; i++) {
                        if (outptr_s8[i] < 0)
                            outptr_s8[i] = 0;
                    }
                }
            }
            Mat_release(&top_blob_tm);
        } else {
            Mat_dim_create(top_blob, outw, outh,pcv->num_output, (size_t)4u, opt->blob_allocator);
            if (Mat_empty(top_blob))
                return -100;

// num_output
#pragma omp parallel for num_threads(opt->num_threads)
            for (int p = 0; p < pcv->num_output; p++) {
                int *outptr = (int*)Mat_channel(top_blob, p).data;

                for (int i = 0; i < outh; i++) {
                    for (int j = 0; j < outw; j++) {
                        int sum = 0;

                        const signed char *kptr = (const signed char *)pcv->weight_data.data + maxk * channels * p;

                        // channels
                        for (int q = 0; q < channels; q++) {
                            const Mat m = Mat_channel(&bottom_blob_bordered, q);
                            float *ptr = Mat_row(&m, i * pcv->stride_h);
                            const signed char *sptr = (signed char*)ptr + j * pcv->stride_w;

                            for (int k = 0; k < maxk; k++) {
                                int val = sptr[space_ofs[k]];
                                int w = kptr[k];
                                sum += val * w;
                            }

                            kptr += maxk;
                        }

                        outptr[j] = sum;
                    }

                    outptr += outw;
                }

                // dequantize, reverse scale inplace
                {
                    Option opt_g = *opt;
                    opt_g.num_threads = 1;
                    opt_g.blob_allocator = top_blob->allocator;

                    Mat top_blob_g = Mat_channel_range(top_blob, p, 1);
                    Layer *ptr = vector_get_data(pcv->dequantize_ops, p);
                    ptr->forward_inplace_mat(ptr, &top_blob_g, &opt_g);
                }

                // activation relu
                if (pcv->activation_type == 1) {
                    float *outptr_fp32 = (float*)Mat_channel(top_blob, p).data;

                    for (int i = 0; i < outh * outw; i++) {
                        outptr_fp32[i] = MAX(outptr_fp32[i], 0.f);
                    }
                }
            }
        }

        Mat_release(&bottom_blob_bordered);
        Mat_release(&bottom_blob_unbordered);
        return 0;
    }

    // float32
    Mat_dim_create(top_blob, outw, outh, pcv->num_output, elemsize, opt->blob_allocator);
    if (Mat_empty(top_blob))
        return -100;

// num_output
#pragma omp parallel for num_threads(opt->num_threads)
    for (int p = 0; p < pcv->num_output; p++) {
        float *outptr = (float*)Mat_channel(top_blob, p).data;

        for (int i = 0; i < outh; i++) {
            for (int j = 0; j < outw; j++) {
                float sum = 0.f;

                if (pcv->bias_term) {
                    float *ptr = pcv->bias_data.data;
                    sum = ptr[p];
                }

                const float *kptr = (const float *)pcv->weight_data.data + maxk * channels * p;

                // channels
                for (int q = 0; q < channels; q++) {
                    const Mat m = Mat_channel(&bottom_blob_bordered, q);
                    const float *sptr = Mat_row(&m, i * pcv->stride_h) + j * pcv->stride_w;

                    for (int k = 0; k < maxk; k++) // 29.23
                    {
                        float val = sptr[space_ofs[k]]; // 20.72
                        float w = kptr[k];
                        sum += val * w; // 41.45
                    }

                    kptr += maxk;
                }

                if (pcv->activation_type == 1) {
                    sum = MAX(sum, 0.f);
                } else if (pcv->activation_type == 2) {
                    float slope = ((float*)pcv->activation_params.data)[0];
                    sum = sum > 0.f ? sum : sum * slope;
                } else if (pcv->activation_type == 3) {
                    float min = ((float*)pcv->activation_params.data)[0];
                    float max = ((float*)pcv->activation_params.data)[1];
                    if (sum < min)
                        sum = min;
                    if (sum > max)
                        sum = max;
                } else if (pcv->activation_type == 4) {
                    sum = 1.f / (1.f + exp(-sum));
                }

                outptr[j] = sum;
            }

            outptr += outw;
        }
    }

    Mat_release(&bottom_blob_bordered);
    Mat_release(&bottom_blob_unbordered);
    vector_release(_space_ofs);
    return 0;
}

void Convolution_init(Convolution *cv) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(cv->layer));
    cv->layer.Layer_release = Convolution_deinit;
    cv->layer.one_blob_only = true;
    cv->layer.support_inplace = false;
    cv->layer.load_model = _convolution_load_model;
    cv->layer.load_param = _convolution_load_param;
    cv->layer.forward_mat = _convolution_forward_mat;
    cv->use_int8_requantize = false;
    cv->quantize = 0;
    cv->dequantize_ops = vector_create(sizeof(Layer *), NULL, NULL);
    cv->requantize_ops = vector_create(sizeof(Layer *), NULL, NULL);
    cv->dequantize_scales = vector_create(sizeof(float), NULL, NULL);
    cv->requantize_scales = vector_create(sizeof(float), NULL, NULL);
    cv->activation_params = Mat_default_init();
    cv->weight_data = Mat_default_init();
    cv->bias_data = Mat_default_init();
    cv->weight_data_int8_scales = Mat_default_init();
    cv->create_requantize_op = _convolution_create_requantize_op;
}

void Convolution_deinit(Layer *ly)
{   Convolution *cv = (Convolution *) ly;
	Layer_deinit(ly);
	vector_release(cv->dequantize_ops);
	vector_release(cv->requantize_ops);
	vector_release(cv->dequantize_scales);
	vector_release(cv->requantize_scales);
	Mat_deinit(&cv->activation_params);
	Mat_deinit(&cv->weight_data);
	Mat_deinit(&cv->weight_data_int8_scales);
	Mat_deinit(&cv->bias_data);
}