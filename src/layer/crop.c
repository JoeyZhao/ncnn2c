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

#include "crop.h"
#include "fp_utils.h"

DEFINE_LAYER_CREATOR(Crop)

static int _Crop_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Crop *this = (Crop *)ly;

     this->woffset = ParamDict_get_int(pd, 0, 0);
     this->hoffset = ParamDict_get_int(pd, 1, 0);
     this->coffset = ParamDict_get_int(pd, 2, 0);
     this->outw = ParamDict_get_int(pd, 3, 0);
     this->outh = ParamDict_get_int(pd, 4, 0);
     this->outc = ParamDict_get_int(pd, 5, 0);
     this->woffset2 = ParamDict_get_int(pd, 6, 0);
     this->hoffset2 = ParamDict_get_int(pd, 7, 0);
     this->coffset2 = ParamDict_get_int(pd, 8, 0);
	Mat temp1 = Mat_default_init();
	Mat temp2 = Mat_default_init();
	Mat temp3 = Mat_default_init();
	temp1 = ParamDict_get_mat(pd, 9, &temp1);
	temp2 = ParamDict_get_mat(pd, 10, &temp2);
	temp3 = ParamDict_get_mat(pd, 11, &temp3);
	Mat_assignment(& this->starts, &temp1);
	Mat_assignment(& this->ends, &temp2);
	Mat_assignment(& this->axes, &temp3);
	Mat_release(&temp1);
	Mat_release(&temp2);
	Mat_release(&temp3);

    bool numpy_style_slice = !Mat_empty(& this->starts) && !Mat_empty(& this->ends);

    if ( this->outw == 0 &&  this->outh == 0 &&  this->outc == 0 && !numpy_style_slice)
    {
         this->layer.one_blob_only = false;
    }


    return 0;
}

static void copy_cut_border_image_float(const Mat *src, Mat *dst, int top, int left) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = dst->w;
    int h = dst->h;
    const float *ptr = Mat_row(src, top) + left;
    float *outptr = (float *)dst->data; //.data;

    for (int y = 0; y < h; y++) {
        if (w < 12) {
            for (int x = 0; x < w; x++) {
                outptr[x] = ptr[x];
            }
        } else {
            memcpy(outptr, ptr, w * sizeof(float));
        }
        outptr += w;
        ptr += src->w;
    }
}
static void copy_cut_border_image_signed_char(const Mat *src, Mat *dst, int top, int left) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = dst->w;
    int h = dst->h;

    const signed char *ptr = ((signed char *)Mat_row(src, top) + left);
    signed char *outptr = (signed char *)dst->data; //.data;

    for (int y = 0; y < h; y++) {
        if (w < 12) {
            for (int x = 0; x < w; x++) {
                outptr[x] = ptr[x];
            }
        } else {
            memcpy(outptr, ptr, w * sizeof(signed char));
        }
        outptr += w;
        ptr += src->w;
    }
}

static int _Crop_forward_mat(Layer *ly, const Mat *bottom_blob, Mat *top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Crop *this = (Crop *)ly;
    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    int dims = bottom_blob->dims;
    size_t elemsize = bottom_blob->elemsize;

    int _woffset = this->woffset;
    int _hoffset = this->hoffset;
    int _coffset = this->coffset;
    int _woffset2 = this->woffset2;
    int _hoffset2 = this->hoffset2;
    int _coffset2 = this->coffset2;
    int _outw;
    int _outh;
    int _outc;

    bool numpy_style_slice = !Mat_empty(&this->starts) && !Mat_empty(&this->ends);
    if (numpy_style_slice)
    {
        _woffset = 0;
        _hoffset = 0;
        _coffset = 0;
        _outw = w;
        _outh = h;
        _outc = channels;

        const int *starts_ptr = (int *)this->starts.data;
        const int *ends_ptr = (int *)this->ends.data;
        const int *axes_ptr = (int *)this->axes.data;

        int _axes[4] = {0, 1, 2, 3};
        int num_axis = this->axes.w;
        if (num_axis == 0)
        {
            num_axis = dims + 1; // +1 for N-dim
        }
        else
        {
            for (int i = 0; i < num_axis; i++)
            {
                int axis = axes_ptr[i];
                if (axis < 0)
                    axis = dims + 1 + axis; // +1 for N-dim
                _axes[i] = axis;
            }
        }

        for (int i = 0; i < num_axis; i++)
        {
            int axis = _axes[i];
            if (axis == 0)
                continue; // skip N-dim

            int start = starts_ptr[i];
            int end = ends_ptr[i];

            if (dims == 1) // axis == 1
            {
                _woffset = start >= 0 ? start : w + start;
                _outw = MIN(w, end > 0 ? end : w + end) - _woffset;
            }
            if (dims == 2)
            {
                if (axis == 1)
                {
                    _hoffset = start >= 0 ? start : h + start;
                    _outh = MIN(h, end > 0 ? end : h + end) - _woffset;
                }
                if (axis == 2)
                {
                    _woffset = start >= 0 ? start : w + start;
                    _outw = MIN(w, end > 0 ? end : w + end) - _woffset;
                }
            }
            if (dims == 3)
            {
                if (axis == 1)
                {
                    _coffset = start >= 0 ? start : channels + start;
                    _outc = MIN(channels, end > 0 ? end : channels + end) - _coffset;
                }
                if (axis == 2)
                {
                    _hoffset = start >= 0 ? start : h + start;
                    _outh = MIN(h, end > 0 ? end : h + end) - _woffset;
                }
                if (axis == 3)
                {
                    _woffset = start >= 0 ? start : w + start;
                    _outw = MIN(w, end > 0 ? end : w + end) - _woffset;
                }
            }
        }
    }
    else
    {
        if (dims == 1)
        {
            if (this->outw == -233)
                _outw = w - _woffset - _woffset2;
            else
                _outw = MIN(this->outw, w - _woffset - _woffset2);
        }
        if (dims == 2)
        {
            if (_hoffset == -233)
            {
                _woffset = 0;
                _woffset2 = 0;
                _outw = w;

                _hoffset = this->woffset;
                _hoffset2 = this->woffset2;

                if (this->outw == -233)
                    _outh = h - _hoffset - _hoffset2;
                else
                    _outh = MIN(this->outw, h - _hoffset - _hoffset2);
            }
            else
            {
                if (this->outw == -233)
                    _outw = w - _woffset - _woffset2;
                else
                    _outw = MIN(this->outw, w - _woffset - _woffset2);

                if (this->outh == -233)
                    _outh = h - _hoffset - _hoffset2;
                else
                    _outh = MIN(this->outh, h - _hoffset - _hoffset2);
            }
        }
        if (dims == 3)
        {
            if (_hoffset == -233 && _coffset == -233)
            {
                _woffset = 0;
                _woffset2 = 0;
                _outw = w;
                _hoffset = 0;
                _hoffset2 = 0;
                _outh = h;

                _coffset = this->woffset;
                _coffset2 = this->woffset2;

                if (this->outw == -233)
                    _outc = channels - _coffset - _coffset2;
                else
                    _outc = MIN(this->outw, channels - _coffset - _coffset2);
            }
            else if (_hoffset == -233)
            {
                _woffset = 0;
                _woffset2 = 0;
                _outw = w;

                _hoffset = this->woffset;
                _hoffset2 = this->woffset2;

                if (this->outw == -233)
                    _outh = h - _hoffset - _hoffset2;
                else
                    _outh = MIN(this->outw, h - _hoffset - _hoffset2);

                _coffset = this->hoffset;
                _coffset2 = this->hoffset2;

                if (this->outh == -233)
                    _outc = channels - _coffset - _coffset2;
                else
                    _outc = MIN(this->outh, channels - _coffset - _coffset2);
            }
            else
            {
                if (this->outw == -233)
                    _outw = w - _woffset - _woffset2;
                else
                    _outw = MIN(this->outw, w - _woffset - _woffset2);

                if (this->outh == -233)
                    _outh = h - _hoffset - _hoffset2;
                else
                    _outh = MIN(this->outh, h - _hoffset - _hoffset2);

                if (this->outc == -233)
                    _outc = channels - _coffset - _coffset2;
                else
                    _outc = MIN(this->outc, channels - _coffset - _coffset2);
            }
        }
    }

    if (dims == 1)
    {
        if (_outw == w)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        //top_blob.create(_outw, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
        Mat_vec_create(top_blob, _outw, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_cut_border_image_signed_char(bottom_blob, top_blob, 0, _woffset);
        else if (elemsize == 4)
            copy_cut_border_image_float(bottom_blob, top_blob, 0, _woffset);

        return 0;
    }

    if (dims == 2)
    {
        if (_outw == w && _outh == h)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        // top_blob.create(_outw, _outh, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        Mat_image_create(top_blob, _outw, _outh, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_cut_border_image_signed_char(bottom_blob, top_blob, _hoffset, _woffset);
        else if (elemsize == 4)
            copy_cut_border_image_float(bottom_blob, top_blob, _hoffset, _woffset);

        return 0;
    }

    if (dims == 3)
    {
        if (_outw == w && _outh == h && _outc == channels)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        // const Mat bottom_blob_sliced = bottom_blob.channel_range(_coffset, _outc);
        const Mat bottom_blob_sliced = Mat_channel_range(bottom_blob, _coffset, _outc);

        if (_outw == w && _outh == h)
        {
            // top_blob = bottom_blob_sliced.clone();
            // if (top_blob.empty())
            Mat tmp = Mat_clone(&bottom_blob_sliced, NULL);
            Mat_assignment(top_blob, &tmp);
            Mat_release(&tmp);
            if (Mat_empty(top_blob))
                return -100;

            return 0;
        }

        // top_blob.create(_outw, _outh, _outc, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        Mat_dim_create(top_blob, _outw, _outh, _outc, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < _outc; q++)
        {
            // const Mat m = bottom_blob_sliced.channel(q);
            // Mat borderm = top_blob.channel(q);
            const Mat m = Mat_channel(&bottom_blob_sliced, q);
            Mat borderm = Mat_channel(top_blob, q);

            if (elemsize == 1)
                copy_cut_border_image_signed_char(&m, &borderm, _hoffset, _woffset);
            else if (elemsize == 4)
                copy_cut_border_image_float(&m, &borderm, _hoffset, _woffset);
        }

        return 0;
    }

    return 0;
}

static int _Crop_forward_vector(Layer *ly, const vector *bottom_blobs, vector *top_blobs, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Crop *this = (Crop *)ly;

    // const Mat &bottom_blob = bottom_blobs[0];
    // const Mat &reference_blob = bottom_blobs[1];
    const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, 0);
    const Mat *reference_blob = (Mat *)vector_get_data(bottom_blobs, 1);

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    int dims = bottom_blob->dims;
    size_t elemsize = bottom_blob->elemsize;

    // Mat &top_blob = top_blobs[0];
    Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);

    int _woffset =  this->woffset;
    int _hoffset =  this->hoffset;
    int _coffset =  this->coffset;
    int _outw;
    int _outh;
    int _outc;

    if (dims == 1) {
        if (_woffset == -233) 
		{
            const int *param_data = (int *)reference_blob->data;

            _woffset = param_data[0];
            _outw = param_data[3];
        } 
		else 
		{
            _outw = reference_blob->w;
        }
    }
    if (dims == 2)
    {
        if (_woffset == -233 && _hoffset == -233)
        {
            const int *param_data = (int *)reference_blob->data;

            _woffset = param_data[0];
            _hoffset = param_data[1];
            _outw = param_data[3];
            _outh = param_data[4];
        }
        else
        {
            _outw = reference_blob->w;
            _outh = reference_blob->h;
        }
    }
    if (dims == 3)
    {
        if (_woffset == -233 && _hoffset == -233 && _coffset == -233)
        {
            const int *param_data = (int *)reference_blob->data;

            _woffset = param_data[0];
            _hoffset = param_data[1];
            _coffset = param_data[2];
            _outw = param_data[3];
            _outh = param_data[4];
            _outc = param_data[5];
        }
        else
        {
            _outw = reference_blob->w;
            _outh = reference_blob->h;
            _outc = reference_blob->dims == 3 ? reference_blob->c : channels;
        }
    }

    if (dims == 1)
    {
        if (_outw == w)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        // top_blob.create(_outw, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        Mat_vec_create(top_blob, _outw, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_cut_border_image_signed_char(bottom_blob, top_blob, 0, _woffset);
        else if (elemsize == 4)
            copy_cut_border_image_float(bottom_blob, top_blob, 0, _woffset);

        return 0;
    }

    if (dims == 2)
    {
        if (_outw == w && _outh == h)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        // top_blob.create(_outw, _outh, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        Mat_image_create(top_blob, _outw, _outh, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

        if (elemsize == 1)
            copy_cut_border_image_signed_char(bottom_blob, top_blob, _hoffset, _woffset);
        else if (elemsize == 4)
            copy_cut_border_image_float(bottom_blob, top_blob, _hoffset, _woffset);

        return 0;
    }

    if (dims == 3)
    {
        if (_outw == w && _outh == h && _outc == channels)
        {
            // top_blob = bottom_blob;
            Mat_assignment(top_blob, bottom_blob);
            return 0;
        }

        // const Mat bottom_blob_sliced = bottom_blob.channel_range(_coffset, _outc);
        const Mat bottom_blob_sliced = Mat_channel_range(bottom_blob, _coffset, _outc);

        if (_outw == w && _outh == h)
        {
            // top_blob = bottom_blob_sliced.clone();
            // if (top_blob.empty())
            Mat tmp = Mat_clone(&bottom_blob_sliced, NULL);
            Mat_assignment(top_blob, &tmp);
            Mat_release(&tmp); 
                return -100;

            return 0;
        }

        // top_blob.create(_outw, _outh, _outc, elemsize, opt.blob_allocator);
        // if (top_blob.empty())
        Mat_dim_create(top_blob, _outw, _outh, _outc, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < _outc; q++)
        {
            // const Mat m = bottom_blob_sliced.channel(q);
            // Mat borderm = top_blob.channel(q);
            const Mat m = Mat_channel(&bottom_blob_sliced, q); //是否需要释放？
            Mat borderm = Mat_channel(top_blob, q);

            if (elemsize == 1)
                copy_cut_border_image_signed_char(&m, &borderm, _hoffset, _woffset);
            else if (elemsize == 4)
                copy_cut_border_image_float(&m, &borderm, _hoffset, _woffset);
        }

        return 0;
    }

    return 0;
}

void Crop_init(Crop *pCp) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pCp->layer));
    pCp->layer.one_blob_only = true;
    pCp->layer.support_inplace = false;
    pCp->layer.load_param = _Crop_load_param;
    pCp->layer.Layer_release = Crop_deinit;
    pCp->layer.forward_vector = _Crop_forward_vector;
    pCp->layer.forward_mat = _Crop_forward_mat;
	pCp->starts = Mat_default_init();
	pCp->ends = Mat_default_init();
	pCp->axes = Mat_default_init();
    return;
}
void Crop_deinit(Layer*ly){
     Crop *this = (Crop *)ly;
    Layer_deinit(ly);
	Mat_deinit(&this->starts);
	Mat_deinit(&this->ends);
	Mat_deinit(&this->axes);

}
