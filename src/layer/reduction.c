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

#include "reduction.h"
#include <float.h>
#include <limits.h>
#include <math.h>
// #include <algorithm>
// #include <functional>


DEFINE_LAYER_CREATOR(Reduction)

typedef float (*post_process_func)(float);
typedef float (*reduction_op_func)(float, float);


int _Reduction_load_param(Layer *ly,const ParamDict* pd)
{
    Reduction *pthis = (Reduction *)ly;
    Mat temp = Mat_default_init();
    pthis->operation = ParamDict_get_int(pd,0, 0);
    pthis->reduce_all = ParamDict_get_int(pd,1, 1);
    pthis->coeff = ParamDict_get_float(pd,2, 1.f);
    //pthis->axes = pd.get(3, Mat());
    temp = ParamDict_get_mat(pd, 3, &temp);
    Mat_assignment(&(pthis->axes), &temp);

    pthis->keepdims = ParamDict_get_int(pd,4, 0);
    Mat_release(&temp);
    return 0;
}

// template<typename Op, typename Op2>
// static int reduction_op(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, bool reduce_c, const Option* opt)
static int reduction_op(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, bool reduce_c, const Option* opt,reduction_op_func op,reduction_op_func op2)
{
    //Op op;
    //Op2 op2;

    size_t elemsize = a->elemsize;
    int dims = a->dims;

    if (dims == 1)
    {
        int w = a->w;
        Mat_vec_create(b,1, elemsize, opt->blob_allocator);
        const float* ptr = (float*)a->data;

        float sum = v0;
        for (int i=0; i<w; i++)
        {
            sum = op(sum, ptr[i]);
        }
        ((float*)b->data)[0] = sum;
        
        return 0;
    }

    if (dims == 2)
    {
        int w = a->w;
        int h = a->h;

        if (reduce_w && reduce_h)
        {
            // w h -> X X
            Mat_vec_create(b,1, elemsize, opt->blob_allocator);

            Mat sums = Mat_vec_init(h, elemsize, opt->workspace_allocator);
            if (Mat_empty(&sums))
                return -100;

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);

                float sum = v0;
                for (int j=0; j<w; j++)
                {
                    sum = op(sum, ptr[j]);
                }
                ((float*)sums.data)[i] = sum;
            }

            float sum = v0;
            for (int i=0; i<h; i++)
            {
                sum = op2(sum, ((float*)sums.data)[i]);
            }
            ((float*)b->data)[0] = sum;
            Mat_release(&sums);
            return 0;
        }

        if (reduce_w && !reduce_h)
        {
            // w h -> X h
            Mat_vec_create(b,h, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);

                float sum = v0;
                for (int j=0; j<w; j++)
                {
                    sum = op(sum, ptr[j]);
                }
                ((float*)b->data)[i] = sum;
            }
            return 0;
        }

        if (!reduce_w && reduce_h)
        {
            // w h -> w X
            float* pbmat=NULL;
            Mat_vec_create(b,w, elemsize, opt->blob_allocator);
            Mat_fill_by_float(b,v0);

            pbmat = (float*)b->data;

            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);
                for (int j=0; j<w; j++)
                {
                    pbmat[j] = op(pbmat[j], ptr[j]);
                }
            }
            return 0;
        }
    }

    if (dims == 3)
    {
        int w = a->w;
        int h = a->h;
        int channels = a->c;
        int size = w * h;

        if (reduce_w && reduce_h && reduce_c)
        {
            // w h c -> X X X
            Mat_vec_create(b,1, elemsize, opt->blob_allocator);
            Mat sums = Mat_vec_init(channels, elemsize, opt->workspace_allocator);
            if (Mat_empty(&sums))
                return -100;

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;

                float sum = v0;
                for (int i=0; i<size; i++)
                {
                    sum = op(sum, ptr[i]);
                }
                ((float*)sums.data)[q] = sum;
            }

            float sum = v0;
            for (int i=0; i<channels; i++)
            {
                sum = op2(sum, ((float*)sums.data)[i]);
            }
            ((float*)b->data)[0] = sum;
            Mat_release(&sums);
            return 0;
        }

        if (reduce_w && reduce_h && !reduce_c)
        {
            // w h c -> X X c
            Mat_vec_create(b,channels, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;

                float sum = v0;
                for (int i=0; i<size; i++)
                {
                    sum = op(sum, ptr[i]);
                }
                ((float*)b->data)[q] = sum;
            }

            return 0;
        }

        if (reduce_w && !reduce_h && !reduce_c)
        {
            // w h c -> X h c
            Mat_image_create(b,h, channels, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* outptr = Mat_row(b,q);

                for (int i=0; i<h; i++)
                {
                    float sum = v0;
                    for (int j=0; j<w; j++)
                    {
                        sum = op(sum, ptr[j]);
                    }
                    outptr[i] = sum;
                    ptr += w;
                }
            }

            return 0;
        }

        if (reduce_w && !reduce_h && reduce_c)
        {
            // w h c -> X h X
            Mat_vec_create(b,h, elemsize, opt->blob_allocator);
            Mat mins = Mat_dim_init(1, h, channels,elemsize,opt->workspace_allocator);
            if (Mat_empty(&mins))
                return -100;

            Mat_fill_by_float(&mins,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* mins_ptr = (float*)Mat_channel(&mins,q).data;

                for (int i=0; i<h; i++)
                {
                    float sum = v0;
                    for (int j=0; j<w; j++)
                    {
                        sum = op(sum, ptr[j]);
                    }
                    mins_ptr[i] = sum;
                    ptr += w;
                }
            }
            
            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* mins_ptr = (float*)Mat_channel(&mins,q).data;
                for (int i=0; i<h; i++)
                {
                    ((float*)b->data)[i] = op2(((float*)b->data)[i], mins_ptr[i]);
                }
            }
            Mat_release(&mins);
            return 0;
        }

        if (!reduce_w && reduce_h && reduce_c)
        {
            // w h c -> w X X
            Mat_vec_create(b,w, elemsize, opt->blob_allocator);

            Mat mins = Mat_dim_init(w, 1, channels, elemsize, opt->workspace_allocator);
            if (Mat_empty(&mins))
                return -100;

            Mat_fill_by_float(&mins,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* mins_ptr = (float*)Mat_channel(&mins,q).data;

                for (int i=0; i<h; i++)
                {
                    for (int j=0; j<w; j++)
                    {
                        mins_ptr[j] = op(mins_ptr[j], ptr[j]);
                    }
                    ptr += w;
                }
            }

            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* mins_ptr = (float*)Mat_channel(&mins,q).data;
                for (int j=0; j<w; j++)
                {
                    ((float*)b->data)[j] = op2(((float*)b->data)[j], mins_ptr[j]);
                }
            }
            Mat_release(&mins);
            return 0;
        }

        if (!reduce_w && !reduce_h && reduce_c)
        {
            // w h c -> w h X
            Mat_image_create(b,w, h, elemsize, opt->blob_allocator);

            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;

                for (int i=0; i<size; i++)
                {
                    ((float*)b->data)[i] = op(((float*)b->data)[i], ptr[i]);
                }
            }

            return 0;
        }

        if (!reduce_w && reduce_h && !reduce_c)
        {
            // w h c -> w X c
            Mat_image_create(b,w, channels, elemsize, opt->blob_allocator);
            
            Mat_fill_by_float(b,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* outptr = Mat_row(b,q);

                for (int i=0; i<h; i++)
                {
                    for (int j=0; j<w; j++)
                    {
                        outptr[j] = op(outptr[j], ptr[j]);
                    }
                    ptr += w;
                }
            }
            return 0;
        }
    }

    return 0;
}

//template<typename Op, typename Op2>
//static int reduction_op_keepdims(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, bool reduce_c, const Option* opt)
static int reduction_op_keepdims(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, bool reduce_c, const Option* opt,reduction_op_func op,reduction_op_func op2)
{
    //Op op;
    //Op2 op2;

    size_t elemsize = a->elemsize;
    int dims = a->dims;

    if (dims == 1)
    {
        int w = a->w;
        Mat_vec_create(b,1, elemsize, opt->blob_allocator);
        const float* ptr = (float*)a->data;

        float sum = v0;
        for (int i=0; i<w; i++)
        {
            sum = op(sum, ptr[i]);
        }
        ((float*)b->data)[0] = sum;

        return 0;
    }

    if (dims == 2)
    {
        int w = a->w;
        int h = a->h;

        if (reduce_w && reduce_h)
        {
            // w h -> 1 1
            Mat_image_create(b,1, 1, elemsize, opt->blob_allocator);

            Mat sums = Mat_vec_init(h, elemsize, opt->workspace_allocator);
            if (Mat_empty(&sums))
                return -100;

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);

                float sum = v0;
                for (int j=0; j<w; j++)
                {
                    sum = op(sum, ptr[j]);
                }
                ((float*)sums.data)[i] = sum;
            }

            float sum = v0;
            for (int i=0; i<h; i++)
            {
                sum = op2(sum, ((float*)sums.data)[i]);
            }
            ((float*)b->data)[0] = sum;
            Mat_release(&sums);
            return 0;
        }

        if (reduce_w && !reduce_h)
        {
            // w h -> 1 h
            Mat_image_create(b,1, h, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);

                float sum = v0;
                for (int j=0; j<w; j++)
                {
                    sum = op(sum, ptr[j]);
                }
                ((float*)b->data)[i] = sum;
            }

            return 0;
        }

        if (!reduce_w && reduce_h)
        {
            // w h -> w 1
            Mat_image_create(b,w, 1, elemsize, opt->blob_allocator);
            Mat_fill_by_float(b,v0);

            for (int i=0; i<h; i++)
            {
                const float* ptr = Mat_row(a,i);
                for (int j=0; j<w; j++)
                {
                    ((float*)b->data)[j] = op(((float*)b->data)[j], ptr[j]);
                }
            }

            return 0;
        }
    }

    if (dims == 3)
    {
        int w = a->w;
        int h = a->h;
        int channels = a->c;
        int size = w * h;

        if (reduce_w && reduce_h && reduce_c)
        {
            // w h c -> 1 1 1
            Mat_dim_create(b,1, 1, 1, elemsize, opt->blob_allocator);
            Mat sums = Mat_vec_init(channels, elemsize, opt->workspace_allocator);
            if (Mat_empty(&sums))
                return -100;

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;

                float sum = v0;
                for (int i=0; i<size; i++)
                {
                    sum = op(sum, ptr[i]);
                }
                ((float*)sums.data)[q] = sum;
            }

            float sum = v0;
            for (int i=0; i<channels; i++)
            {
                sum = op2(sum, ((float*)sums.data)[i]);
            }
            ((float*)b->data)[0] = sum;
            Mat_release(&sums);
            return 0;
        }

        if (reduce_w && reduce_h && !reduce_c)
        {
            // w h c -> 1 1 c
            Mat_dim_create(b,1, 1, channels, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* outptr = (float*)Mat_channel(b,q).data;

                float sum = v0;
                for (int i=0; i<size; i++)
                {
                    sum = op(sum, ptr[i]);
                }

                outptr[0] = sum;
            }

            return 0;
        }

        if (reduce_w && !reduce_h && !reduce_c)
        {
            // w h c -> 1 h c
            Mat_dim_create(b,1, h, channels, elemsize, opt->blob_allocator);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* outptr = (float*)Mat_channel(b,q).data;

                for (int i=0; i<h; i++)
                {
                    float sum = v0;
                    for (int j=0; j<w; j++)
                    {
                        sum = op(sum, ptr[j]);
                    }
                    outptr[i] = sum;
                    ptr += w;
                }
            }

            return 0;
        }

        if (reduce_w && !reduce_h && reduce_c)
        {
            // w h c -> 1 h 1
            Mat_dim_create(b,1, h, 1, elemsize, opt->blob_allocator);

            Mat mins = Mat_dim_init(1, h, channels, elemsize, opt->workspace_allocator);
            if (Mat_empty(&mins))
                return -100;

            Mat_fill_by_float(&mins,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* mins_ptr = (float*)Mat_channel(&mins,q).data;

                for (int i=0; i<h; i++)
                {
                    float sum = v0;
                    for (int j=0; j<w; j++)
                    {
                        sum = op(sum, ptr[j]);
                    }
                    mins_ptr[i] = sum;
                    ptr += w;
                }
            }
            
            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* mins_ptr = (float*)Mat_channel(&mins,q).data;
                for (int i=0; i<h; i++)
                {
                    ((float*)b->data)[i] = op2(((float*)b->data)[i], mins_ptr[i]);
                }
            }
            Mat_release(&mins);
            return 0;
        }

        if (!reduce_w && reduce_h && reduce_c)
        {
            // w h c -> w 1 1
            Mat_dim_create(b,w, 1, 1, elemsize, opt->blob_allocator);

            Mat mins = Mat_dim_init(w, 1, channels, elemsize, opt->workspace_allocator);
            if (Mat_empty(&mins))
                return -100;

            Mat_fill_by_float(&mins,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* mins_ptr = (float*)Mat_channel(&mins,q).data;

                for (int i=0; i<h; i++)
                {
                    for (int j=0; j<w; j++)
                    {
                        mins_ptr[j] = op(mins_ptr[j], ptr[j]);
                    }
                    ptr += w;
                }
            }

            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* mins_ptr = (float*)Mat_channel(&mins,q).data;
                for (int j=0; j<w; j++)
                {
                    ((float*)b->data)[j] = op2(((float*)b->data)[j], mins_ptr[j]);
                }
            }
            Mat_release(&mins);
            return 0;
        }

        if (!reduce_w && !reduce_h && reduce_c)
        {
            // w h c -> w h 1
            Mat_dim_create(b,w, h, 1, elemsize, opt->blob_allocator);

            Mat_fill_by_float(b,v0);

            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;

                for (int i=0; i<size; i++)
                {
                    ((float*)b->data)[i] = op(((float*)b->data)[i], ptr[i]);
                }
            }

            return 0;
        }

        if (!reduce_w && reduce_h && !reduce_c)
        {
            // w h c -> w 1 c
            Mat_dim_create(b,w, 1, channels, elemsize, opt->blob_allocator);
            Mat_fill_by_float(b,v0);

            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(a,q).data;
                float* outptr = (float*)Mat_channel(b,q).data;

                for (int i=0; i<h; i++)
                {
                    for (int j=0; j<w; j++)
                    {
                        outptr[j] = op(outptr[j], ptr[j]);
                    }
                    ptr += w;
                }
            }

            return 0;
        }
    }

    return 0;
}

// template<typename MathOp>
// static int reduction_post_process(Mat* a, float coeff, const Option* opt)
static int reduction_post_process(Mat* a, float coeff, const Option* opt,post_process_func mathop)
{
    //MathOp mathop;

    int dims = a->dims;
    if (dims == 1)
    {
        int w = a->w;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int i=0; i<w; i++)
            ((float*)a->data)[i] = mathop(((float*)a->data)[i]) * coeff;
    }
    else if (dims == 2)
    {
        int size = a->w * a->h;
        
        #pragma omp parallel for num_threads(opt->num_threads)
        for (int i=0; i<size; i++)
            ((float*)a->data)[i] = mathop(((float*)a->data)[i]) * coeff;
    }
    else if (dims == 3)
    {
        int c = a->c;
        int size = a->w * a->h;
        if(c == 1)
        {
            #pragma omp parallel for num_threads(opt->num_threads)
            for (int i=0; i<size; i++)
                ((float*)a->data)[i] = mathop(((float*)a->data)[i]) * coeff;
        }
        else
        {
            #pragma omp parallel for num_threads(opt->num_threads)
            for(int q=0; q<c; q++)
            {
                float* outptr = (float*)Mat_channel(a,q).data;
                for (int i=0; i<size; i++)
                    outptr[i] = mathop(outptr[i]) * coeff;
            }
        }
    }
    
    return 0;
}

// template<typename Op, typename Op2, typename Op3>
// static int reduction(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, bool reduce_c, bool post_process, float coeff, int keepdims, const Option* opt)
static int reduction(const Mat* a, Mat* b, float v0, bool reduce_w, bool reduce_h, 
bool reduce_c, bool post_process, float coeff, int keepdims, const Option* opt,reduction_op_func Op,reduction_op_func Op2,post_process_func Op3)
{
    int ret;
    if (keepdims)
        ret = reduction_op_keepdims(a, b, v0, reduce_w, reduce_h, reduce_c, opt,Op, Op2);
    else
        ret = reduction_op(a, b, v0, reduce_w, reduce_h, reduce_c, opt,Op, Op2);
    if (ret != 0)
        return -100;

    if (post_process || fabs(coeff - 1.f) > FLT_EPSILON)
    {
        ret = reduction_post_process(b, coeff, opt,Op3);
        if (ret != 0)
            return -100;
    }
    return ret;
}

// template<typename T>
// struct post_process_identity : std::unary_function<T,T> {
//     T operator() (const T& x) const { return x; }
// };
static float post_process_identity_float(float x){return x;}

// template<typename T>
// struct post_process_sqrt : std::unary_function<T,T> {
//     T operator() (const T& x) const { return sqrt(x); }
// };
static float post_process_sqrt_float(float x){return sqrt(x);}

// template<typename T>
// struct post_process_log : std::unary_function<T,T> {
//     T operator() (const T& x) const { return log(x); }
// };
static float post_process_log_float(float x){return log(x);}

// template<typename T>
// struct reduction_op_asum : std::binary_function<T,T,T> {
//     T operator() (const T& x, const T& y) const { return x + fabs(y); }
// };
static float reduction_op_asum_float(float x,float y){return x + fabs(y);}


// template<typename T>
// struct reduction_op_sumsq : std::binary_function<T,T,T> {
//     T operator() (const T& x, const T& y) const { return x + y * y; }
// };
static float reduction_op_sumsq_float(float x,float y){return x + y * y;}

// template<typename T>
// struct reduction_op_sumsexp : std::binary_function<T,T,T> {
//     T operator() (const T& x, const T& y) const { return x + exp(y); }
// };
static float reduction_op_sumsexp_float(float x,float y){return x + exp(y);}

// template<typename T>
// struct reduction_op_max : std::binary_function<T,T,T> {
//     T operator() (const T& x, const T& y) const { return std::max(x, y); }
// };
static float reduction_op_max_float(float x,float y){return MAX(x, y);}

// template<typename T>
// struct reduction_op_min : std::binary_function<T,T,T> {
//     T operator() (const T& x, const T& y) const { return std::min(x, y); }
// };
static float reduction_op_min_float(float x,float y){return MIN(x, y);}

static float reduction_op_plus_float(float x,float y){return x + y;}
static float reduction_op_mul_float(float x,float y){return x*y;}

int _Reduction_forward_mat(Layer *ly,const Mat* bottom_blob, Mat* top_blob, const Option* opt)
{
    Reduction *pthis = (Reduction *)ly;
    int dims = bottom_blob->dims;
    int axes_flag[3] = {0};
    bool reduce_w = false;
    bool reduce_h = false;
    bool reduce_c = false;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (pthis->reduce_all)
    {
        reduce_w = true;
        reduce_h = true;
        reduce_c = true;
    }
    else
    {
        const int* axes_ptr = (int*)(pthis->axes).data;
        int reduced_axes_num = pthis->axes.w;

        for (int i=0; i<reduced_axes_num; i++)
        {
            int axis = axes_ptr[i];
            // handle negative axis
            if (axis < 0)
                axis += dims + 1;
            axes_flag[axis - 1] = 1;
        }

        if (dims == 1)
        {
            reduce_w = true;
        }
        else if (dims == 2)
        {
            if (axes_flag[0] == 1) reduce_h = true;
            if (axes_flag[1] == 1) reduce_w = true;
        }
        else if (dims == 3)
        {
            if (axes_flag[0] == 1) reduce_c = true;
            if (axes_flag[1] == 1) reduce_h = true;
            if (axes_flag[2] == 1) reduce_w = true;
        }
    }

    if (pthis->operation == ReductionOp_SUM)
        // return reduction< std::plus<float>, std::plus<float>, post_process_identity<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_plus_float, reduction_op_plus_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_ASUM)
        // return reduction< reduction_op_asum<float>, std::plus<float>, post_process_identity<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_asum_float, reduction_op_plus_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_SUMSQ)
        // return reduction< reduction_op_sumsq<float>, std::plus<float>, post_process_identity<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_sumsq_float, reduction_op_plus_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_MEAN)
    {
        int scale = 1;
        int dims = bottom_blob->dims;
        if (dims == 1)
        {
            scale = bottom_blob->w;
        }
        else if (dims == 2)
        {
            if (reduce_w) scale *= bottom_blob->w;
            if (reduce_h) scale *= bottom_blob->h;
        }
        else if (dims == 3)
        {
            if (reduce_w) scale *= bottom_blob->w;
            if (reduce_h) scale *= bottom_blob->h;
            if (reduce_c) scale *= bottom_blob->c;
        }

        float coeff_mean = pthis->coeff / scale;
        // return reduction< std::plus<float>, std::plus<float>, post_process_identity<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, coeff_mean, keepdims, opt);
         return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, coeff_mean, pthis->keepdims, opt,reduction_op_plus_float, reduction_op_plus_float, post_process_identity_float);
    }

    if (pthis->operation == ReductionOp_MAX)
        //return reduction< reduction_op_max<float>, reduction_op_max<float>, post_process_identity<float> >(bottom_blob, top_blob, -FLT_MAX, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, -FLT_MAX, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_max_float, reduction_op_max_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_MIN)
        //return reduction< reduction_op_min<float>, reduction_op_min<float>, post_process_identity<float> >(bottom_blob, top_blob, FLT_MAX, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, FLT_MAX, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_min_float, reduction_op_min_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_PROD)
        //return reduction< std::multiplies<float>, std::multiplies<float>, post_process_identity<float> >(bottom_blob, top_blob, 1.f, reduce_w, reduce_h, reduce_c, false, coeff, keepdims, opt);
        return reduction(bottom_blob, top_blob, 1.f, reduce_w, reduce_h, reduce_c, false, pthis->coeff, pthis->keepdims, opt,reduction_op_mul_float, reduction_op_mul_float, post_process_identity_float);
    
    if (pthis->operation == ReductionOp_L1)
        //return reduction< reduction_op_asum<float>, std::plus<float>, post_process_identity<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, 1.f, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, false, 1.f, pthis->keepdims, opt,reduction_op_asum_float, reduction_op_plus_float, post_process_identity_float);

    if (pthis->operation == ReductionOp_L2)
        //return reduction< reduction_op_sumsq<float>, std::plus<float>, post_process_sqrt<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, pthis->keepdims, opt,reduction_op_sumsq_float, reduction_op_plus_float, post_process_sqrt_float);
    
    if (pthis->operation == ReductionOp_LogSum)
        //return reduction< std::plus<float>, std::plus<float>, post_process_log<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, pthis->keepdims, opt,reduction_op_plus_float, reduction_op_plus_float, post_process_log_float);
    
    if (pthis->operation == ReductionOp_LogSumExp)
        //return reduction< reduction_op_sumsexp<float>, std::plus<float>, post_process_log<float> >(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, keepdims, opt);
        return reduction(bottom_blob, top_blob, 0.f, reduce_w, reduce_h, reduce_c, true, 1.f, pthis->keepdims, opt,reduction_op_sumsexp_float, reduction_op_plus_float, post_process_log_float);

    return 0;
}

// _Reduction_Reduction()
// {
//     one_blob_only = true;
//     support_inplace = false;
// }
void Reduction_init(Reduction *pthis) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pthis->layer));
    pthis->layer.one_blob_only = true;
    pthis->layer.support_inplace = false;
    pthis->layer.Layer_release = Reduction_deinit;
    pthis->layer.forward_mat = _Reduction_forward_mat;
    pthis->layer.load_param = _Reduction_load_param;
    pthis->axes = Mat_default_init();

}
void Reduction_deinit(Layer *ly) {
    Reduction *pthis = (Reduction *)ly;
    Layer_deinit(ly);
    Mat_release(&pthis->axes);
}