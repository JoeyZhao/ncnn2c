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

#include "padding.h"

DEFINE_LAYER_CREATOR(Padding)


static int _Padding_load_param(Layer *ly,const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Padding *pPadding = (Padding*)ly;
    pPadding->top = ParamDict_get_int(pd,0, 0);
    pPadding->bottom = ParamDict_get_int(pd,1, 0);
    pPadding->left = ParamDict_get_int(pd,2, 0);
    pPadding->right = ParamDict_get_int(pd,3, 0);
    pPadding->type = ParamDict_get_int(pd,4, 0);
    pPadding->value = ParamDict_get_float(pd,5, 0.f);

    if (pPadding->top == -233 && pPadding->bottom == -233 && pPadding->left == -233 && pPadding->right == -233) {
        pPadding->layer.one_blob_only = false;
    }

    return 0;
}
static void copy_make_border_image_float(const Mat *src, Mat *dst, int top, int left, int type, float v) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = dst->w;
    int h = dst->h;

    float *ptr = (float *)(src->data);
    float *outptr = (float *)(dst->data);

    if (type == 0) {
        int y = 0;
        // fill top
        for (; y < top; y++) {
            int x = 0;
            for (; x < w; x++) {
                outptr[x] = v;
            }
            outptr += w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = v;
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = v;
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        for (; y < h; y++) {
            int x = 0;
            for (; x < w; x++) {
                outptr[x] = v;
            }
            outptr += w;
        }
    } else if (type == 1) {
        int y = 0;
        // fill top
        for (; y < top; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            outptr += w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        ptr -= src->w;
        for (; y < h; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            outptr += w;
        }
    } else if (type == 2) {
        int y = 0;
        // fill top
        ptr += top * src->w;
        for (; y < top; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            outptr += w;
            ptr -= src->w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        ptr -= 2 * src->w;
        for (; y < h; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(float));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            outptr += w;
            ptr -= src->w;
        }
    }
}
static void copy_make_border_image_signed_char(const Mat *src, Mat *dst, int top, int left, int type, float v) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = dst->w;
    int h = dst->h;

    const signed char *ptr = (signed char *)src;
    signed char *outptr = (signed char *)dst;

    if (type == 0) {
        int y = 0;
        // fill top
        for (; y < top; y++) {
            int x = 0;
            for (; x < w; x++) {
                outptr[x] = v;
            }
            outptr += w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = v;
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = v;
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        for (; y < h; y++) {
            int x = 0;
            for (; x < w; x++) {
                outptr[x] = v;
            }
            outptr += w;
        }
    } else if (type == 1) {
        int y = 0;
        // fill top
        for (; y < top; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            outptr += w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        ptr -= src->w;
        for (; y < h; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[0];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - 1];
            }
            outptr += w;
        }
    } else if (type == 2) {
        int y = 0;
        // fill top
        ptr += top * src->w;
        for (; y < top; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            outptr += w;
            ptr -= src->w;
        }
        // fill center
        for (; y < (top + src->h); y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            ptr += src->w;
            outptr += w;
        }
        // fill bottom
        ptr -= 2 * src->w;
        for (; y < h; y++) {
            int x = 0;
            for (; x < left; x++) {
                outptr[x] = ptr[left - x];
            }
            if (src->w < 12) {
                for (; x < (left + src->w); x++) {
                    outptr[x] = ptr[x - left];
                }
            } else {
                memcpy(outptr + left, ptr, src->w * sizeof(signed char));
                x += src->w;
            }
            for (; x < w; x++) {
                outptr[x] = ptr[src->w - (x - left - src->w) - 2];
            }
            outptr += w;
            ptr -= src->w;
        }
    }
}


static int _Padding_forward_mat(Layer *ly,const Mat *bottom_blob, Mat *top_blob, const Option *opt)  {
        Padding *pPadding = (Padding*)ly;
            fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (pPadding->top == 0 && pPadding->bottom == 0 && pPadding->left == 0 && pPadding->right == 0) {
        //top_blob = bottom_blob;
        Mat_assignment(top_blob,bottom_blob);
        return 0;
    }

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    int dims = bottom_blob->dims;
    size_t elemsize = bottom_blob->elemsize;

    int outw = w + pPadding->left + pPadding->right;

    if (dims == 1) {
        //top_blob.create(outw, elemsize, opt.blob_allocator);
        Mat_vec_create(top_blob,outw,elemsize,opt->blob_allocator); 
        //if (top_blob.empty())
        if(Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_make_border_image_signed_char(bottom_blob, top_blob, 0, pPadding->left, pPadding->type, pPadding->value);
        else if (elemsize == 4)
            copy_make_border_image_float(bottom_blob, top_blob, 0, pPadding->left, pPadding->type, pPadding->value);

        return 0;
    }

    int outh = h + pPadding->top + pPadding->bottom;

    if (dims == 2) {
        //top_blob.create(outw, outh, elemsize, opt.blob_allocator);
        Mat_image_create(top_blob,outw,outh,elemsize,opt->blob_allocator);
        //if (top_blob.empty())
        if(Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_make_border_image_signed_char(bottom_blob, top_blob, pPadding->top, pPadding->left, pPadding->type, pPadding->value);
        else if (elemsize == 4)
            copy_make_border_image_float(bottom_blob, top_blob, pPadding->top, pPadding->left, pPadding->type, pPadding->value);

        return 0;
    }

    if (dims == 3) {
        //top_blob.create(outw, outh, channels, elemsize, opt.blob_allocator);
        Mat_dim_create(top_blob,outw,outh,channels,elemsize,opt->blob_allocator);
        //if (top_blob.empty())
        if(Mat_empty(top_blob))
            return -100;

//#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < channels; q++) {
            // const Mat m = bottom_blob.channel(q);
            // Mat borderm = top_blob.channel(q);
            const Mat m = Mat_channel(bottom_blob,q);
            Mat borderm = Mat_channel(top_blob,q);
            if (elemsize == 1)
                copy_make_border_image_signed_char(&m, &borderm, pPadding->top, pPadding->left, pPadding->type, pPadding->value);
            else if (elemsize == 4)
                copy_make_border_image_float(&m, &borderm, pPadding->top, pPadding->left, pPadding->type, pPadding->value);
        }

        return 0;
    }

    return 0;
}

static int _Padding_forward_vector(Layer *ly,const vector* bottom_blobs, vector* top_blobs, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Padding *pPadding = (Padding*)ly;

    // const Mat &bottom_blob = bottom_blobs[0];
    // const Mat &reference_blob = bottom_blobs[1];
        // Mat &top_blob = top_blobs[0];
    const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs,0);
    const Mat *reference_blob = (Mat *)vector_get_data(bottom_blobs,1);
     Mat* top_blob = (Mat *)vector_get_data(top_blobs,0);

    int _top;
    int _bottom;
    int _left;
    int _right;
    {
        const int *param_data = (int*)reference_blob;

        _top = param_data[0];
        _bottom = param_data[1];
        _left = param_data[2];
        _right = param_data[3];
    }

    if (_top == 0 && _bottom == 0 && _left == 0 && _right == 0) {
        //top_blob = bottom_blob;
        Mat_assignment(top_blob,bottom_blob);
        return 0;
    }

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    int dims = bottom_blob->dims;
    size_t elemsize = bottom_blob->elemsize;

    int outw = w + _left + _right;

    if (dims == 1) {
        // top_blob.create(outw, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        //     return -100;
        Mat_vec_create(top_blob,outw,elemsize,opt->blob_allocator); 
        if(Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_make_border_image_signed_char(bottom_blob, top_blob, 0, _left, pPadding->type, pPadding->value);
        else if (elemsize == 4)
            copy_make_border_image_float(bottom_blob, top_blob, 0, _left, pPadding->type, pPadding->value);

        return 0;
    }

    int outh = h + _top + _bottom;

    if (dims == 2) {
        // top_blob.create(outw, outh, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        //     return -100;
        Mat_image_create(top_blob,outw,outh,elemsize,opt->blob_allocator);
        if(Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_make_border_image_signed_char(bottom_blob, top_blob, _top, _left, pPadding->type, pPadding->value);
        else if (elemsize == 4)
            copy_make_border_image_float(bottom_blob, top_blob, _top, _left, pPadding->type, pPadding->value);

        return 0;
    }

    if (dims == 3) {
        // top_blob.create(outw, outh, channels, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        //     return -100;
        Mat_dim_create(top_blob,outw,outh,channels,elemsize,opt->blob_allocator);
        //if (top_blob.empty())
        if(Mat_empty(top_blob))
            return -100;

        for (int q = 0; q < channels; q++) {
            // const Mat m = bottom_blob.channel(q);
            // Mat borderm = top_blob.channel(q);
            const Mat m = Mat_channel(bottom_blob,q);//是否需要释放？
            Mat borderm = Mat_channel(top_blob,q);
            if (elemsize == 1)
                copy_make_border_image_signed_char(&m, &borderm, _top, _left, pPadding->type, pPadding->value);
            else if (elemsize == 4)
                copy_make_border_image_float(&m, &borderm, _top, _left, pPadding->type, pPadding->value);
        }

        return 0;
    }

    return 0;
}
void Padding_init(Padding *pPadding){
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pPadding->layer));
    pPadding->layer.Layer_release = Padding_deinit;
    pPadding->layer.one_blob_only = true;
    pPadding->layer.support_inplace = false;
    pPadding->layer.load_param = _Padding_load_param;
    pPadding->layer.forward_mat = _Padding_forward_mat;
    pPadding->layer.forward_vector = _Padding_forward_vector;
}
void Padding_deinit(Layer *ly){
	Layer_deinit(ly);
}

