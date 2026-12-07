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

#include "unaryop.h"
#include <math.h>


DEFINE_LAYER_CREATOR(UnaryOp)

typedef float (*unaryopfunc)(float);


static int _UnaryOp_load_param(Layer *ly, const ParamDict* pd)
{
        UnaryOp *pthis = (UnaryOp *)ly;
    pthis->op_type = ParamDict_get_int(pd,0, 0);

    return 0;
}

//template<typename Op>
static int unary_op_inplace(Mat* a, const Option* opt,unaryopfunc op)
{
    //Op op;

    int size = Mat_total(a);

    #pragma omp parallel for num_threads(opt->num_threads)
    for (int i=0; i<size; i++)
    { float* pa = (float*)a->data;
        pa[i] = op(pa[i]);
    }

    return 0;
}

// template<typename T>
// struct unary_op_abs : std::unary_function<T,T> {
//     T operator() (const T& x) const { return fabs(x); }
// };
static float unary_op_abs_float(float x){return fabs(x);}

// template<typename T>
// struct unary_op_neg : std::unary_function<T,T> {
//     T operator() (const T& x) const { return -x; }
// };
static float unary_op_neg_float(float x){return -x;}
// template<typename T>
// struct unary_op_floor : std::unary_function<T,T> {
//     T operator() (const T& x) const { return floor(x); }
// };
static float unary_op_floor_float(float x){return floor(x);}

// template<typename T>
// struct unary_op_ceil : std::unary_function<T,T> {
//     T operator() (const T& x) const { return ceil(x); }
// };
static float unary_op_ceil_float(float x){return ceil(x);}

// template<typename T>
// struct unary_op_square : std::unary_function<T,T> {
//     T operator() (const T& x) const { return x * x; }
// };
static float unary_op_square_float(float x){return x * x;}

// template<typename T>
// struct unary_op_sqrt : std::unary_function<T,T> {
//     T operator() (const T& x) const { return sqrt(x); }
// };
static float unary_op_sqrt_float(float x){return sqrt(x);}

// template<typename T>
// struct unary_op_rsqrt : std::unary_function<T,T> {
//     T operator() (const T& x) const { return 1.f / sqrt(x); }
// };
static float unary_op_rsqrt_float(float x){return 1.f / sqrt(x);}

// template<typename T>
// struct unary_op_exp : std::unary_function<T,T> {
//     T operator() (const T& x) const { return exp(x); }
// };
static float unary_op_exp_float(float x){return exp(x);}

// template<typename T>
// struct unary_op_log : std::unary_function<T,T> {
//     T operator() (const T& x) const { return log(x); }
// };
static float unary_op_log_float(float x){return log(x);}

// template<typename T>
// struct unary_op_sin : std::unary_function<T,T> {
//     T operator() (const T& x) const { return sin(x); }
// };
static float unary_op_sin_float(float x){return sin(x);}

// template<typename T>
// struct unary_op_cos : std::unary_function<T,T> {
//     T operator() (const T& x) const { return cos(x); }
// };
static float unary_op_cos_float(float x){return cos(x);}

// template<typename T>
// struct unary_op_tan : std::unary_function<T,T> {
//     T operator() (const T& x) const { return tan(x); }
// };
static float unary_op_tan_float(float x){return tan(x);}

// template<typename T>
// struct unary_op_asin : std::unary_function<T,T> {
//     T operator() (const T& x) const { return asin(x); }
// };
static float unary_op_asin_float(float x){return asin(x);}

// template<typename T>
// struct unary_op_acos : std::unary_function<T,T> {
//     T operator() (const T& x) const { return acos(x); }
// };
static float unary_op_acos_float(float x){return acos(x);}

// template<typename T>
// struct unary_op_atan : std::unary_function<T,T> {
//     T operator() (const T& x) const { return atan(x); }
// };
static float unary_op_atan_float(float x){return atan(x);}

// template<typename T>
// struct unary_op_reciprocal : std::unary_function<T,T> {
//     T operator() (const T& x) const { return 1.f / x; }
// };
static float unary_op_reciprocal_float(float x){return 1.f / x; }

// template<typename T>
// struct unary_op_tanh : std::unary_function<T,T> {
//     T operator() (const T& x) const { return tanh(x); }
// };
static float unary_op_tanh_float(float x){return tanh(x);}

static int _UnaryOp_forward_inplace_mat(Layer *ly, Mat* bottom_top_blob, const Option* opt)
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    UnaryOp *pthis = (UnaryOp *)ly;
    if (pthis->op_type == Operation_ABS)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_abs_float);

    if (pthis->op_type == Operation_NEG)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_neg_float);

    if (pthis->op_type == Operation_FLOOR)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_floor_float);

    if (pthis->op_type == Operation_CEIL)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_ceil_float);

    if (pthis->op_type == Operation_SQUARE)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_square_float);

    if (pthis->op_type == Operation_SQRT)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_sqrt_float);

    if (pthis->op_type == Operation_RSQRT)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_rsqrt_float);

    if (pthis->op_type == Operation_EXP)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_exp_float);

    if (pthis->op_type == Operation_LOG)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_log_float);

    if (pthis->op_type == Operation_SIN)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_sin_float);

    if (pthis->op_type == Operation_COS)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_cos_float);

    if (pthis->op_type == Operation_TAN)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_tan_float);

    if (pthis->op_type == Operation_ASIN)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_asin_float);

    if (pthis->op_type == Operation_ACOS)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_acos_float);

    if (pthis->op_type == Operation_ATAN)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_atan_float);

    if (pthis->op_type == Operation_RECIPROCAL)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_reciprocal_float);

    if (pthis->op_type == Operation_TANH)
        return unary_op_inplace(bottom_top_blob, opt,unary_op_tanh_float);

    return 0;
}

// _UnaryOp_UnaryOp()
// {
//     one_blob_only = true;
//     support_inplace = true;
// }

void UnaryOp_init(UnaryOp *pthis) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pthis->layer));
    pthis->layer.one_blob_only = true;
    pthis->layer.support_inplace = true;
    pthis->layer.Layer_release = UnaryOp_deinit;
    pthis->layer.forward_inplace_mat = _UnaryOp_forward_inplace_mat;
    pthis->layer.load_param = _UnaryOp_load_param;
}
void UnaryOp_deinit(Layer *ly) {

    Layer_deinit(ly);
}
