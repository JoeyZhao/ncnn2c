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

#include "concat.h"
//#include <algorithm>
#include <math.h>
#include "fp_utils.h"

DEFINE_LAYER_CREATOR(Concat)


static int _Concat_load_param(Layer *ly,const ParamDict* pd)
{
    Concat *pthis = (Concat*)ly;
    pthis->axis = ParamDict_get_int(pd,0, 0);
    return 0;
}

//int Concat::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
static int _Concat_forward_vector(Layer *ly,const  vector* /*Mat*/ bottom_blobs, vector* /*Mat*/ top_blobs, const Option* opt)
{
    // int dims = bottom_blobs[0].dims;
    // size_t elemsize = bottom_blobs[0].elemsize;
        fprintf(stdout, "%s,%s\n", __FILE__, __func__);

     Concat *pthis = (Concat*)ly;
    int dims = ((Mat *)vector_get_data(bottom_blobs,0))->dims;
    size_t elemsize = ((Mat *)vector_get_data(bottom_blobs,0))->elemsize;


    if (dims == 1) // axis == 0
    {
        // concat vector
        // total length
        int top_w = 0;
        for (size_t b=0; vector_get_num(bottom_blobs); b++)
        {
            // const Mat& bottom_blob = bottom_blobs[b];
            // top_w += bottom_blob.w;
            const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);
            top_w += bottom_blob->w;

        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(top_w, elemsize, opt.blob_allocator);
		Mat_vec_create(top_blob,top_w, elemsize, opt->blob_allocator);
        // if (top_blob.empty())
        if (Mat_empty(top_blob))
            return -100;

        float* outptr = (float*)top_blob->data;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, b);

            int w = bottom_blob->w;

            const float* ptr = (float *)bottom_blob->data;
            memcpy(outptr, ptr, w * elemsize);

            outptr += w;
        }

        return 0;
    }

    if (dims == 2 && pthis->axis == 0)
    {
        // concat image
        //int w = bottom_blobs[0].w;
		int w = ((Mat *)vector_get_data(bottom_blobs, 0))->w;

        // total height
        int top_h = 0;
        //for (size_t b=0; b<bottom_blobs.size(); b++)
		for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
            //top_h += bottom_blob.h;
			const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, b);
            top_h += bottom_blob->h;
        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(w, top_h, elemsize, opt.blob_allocator);
		 Mat_image_create(top_blob, w, top_h, elemsize, opt->blob_allocator);
        //if (top_blob.empty())
		if (Mat_empty(top_blob))
            return -100;

        float* outptr = (float* )top_blob->data;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, b);

            int size = w * bottom_blob->h;

            const float* ptr = (float* )bottom_blob->data;
            memcpy(outptr, ptr, size * elemsize);

            outptr += size;
        }

        return 0;
    }

    if (dims == 2 && pthis->axis == 1)
    {
        // interleave image row
        //int h = bottom_blobs[0].h;
		int h = ((Mat *)vector_get_data(bottom_blobs, 0))->h;

        // total width
        int top_w = 0;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, b);
            top_w += bottom_blob->w;
        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(top_w, h, elemsize, opt.blob_allocator);
        Mat_image_create(top_blob, top_w, h, elemsize, opt->blob_allocator);
 
        //if (top_blob.empty())
		if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int i=0; i<h; i++)
        {
            //float* outptr = top_blob.row(i);
			float* outptr = Mat_row(top_blob, i);
            for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
            {
                //const Mat& bottom_blob = bottom_blobs[b];
				const Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, b);

                //const float* ptr = bottom_blob.row(i);
				const float *ptr = (float *)Mat_row(bottom_blob, i);
                memcpy(outptr, ptr, bottom_blob->w * elemsize);

                outptr += bottom_blob->w;
            }
        }

        return 0;
    }

    if (dims == 3 && pthis->axis == 0)
    {
        // concat dim
        //int w = bottom_blobs[0].w;
        //int h = bottom_blobs[0].h;
		int w = ((Mat *)vector_get_data(bottom_blobs, 0))->w;
		int h = ((Mat *)vector_get_data(bottom_blobs, 0))->h;

        // total channels
        int top_channels = 0;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);
            top_channels += bottom_blob->c;
        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(w, h, top_channels, elemsize, opt.blob_allocator);
		Mat_dim_create(top_blob, w, h, top_channels, elemsize, opt->blob_allocator);

        //if (top_blob.empty())
		if (Mat_empty(top_blob))
            return -100;

        int q = 0;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);

            int channels = bottom_blob->c;
            int size = bottom_blob->cstep * channels;

            const float* ptr = (float* )bottom_blob->data;
            //float* outptr = top_blob.channel(q);
			float *outptr = (float *)(Mat_channel(top_blob, q).data);
            memcpy(outptr, ptr, size * elemsize);

            q += channels;
        }

        return 0;
    }

    if (dims == 3 && pthis->axis == 1)
    {
        // interleave dim height
        //int w = bottom_blobs[0].w;
        //int channels = bottom_blobs[0].c;
		int w = ((Mat *)vector_get_data(bottom_blobs, 0))->w;
		int channels = ((Mat *)vector_get_data(bottom_blobs, 0))->c;

        // total height
        int top_h = 0;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);
            top_h += bottom_blob->h;
        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(w, top_h, channels, elemsize, opt.blob_allocator);
		Mat_dim_create(top_blob,w, top_h, channels, elemsize, opt->blob_allocator);
        //if (top_blob.empty())
		if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            //float* outptr = top_blob.channel(q);
			float *outptr = (float *)(Mat_channel(top_blob, q).data);

            for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
            {
                //const Mat& bottom_blob = bottom_blobs[b];
				const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);

                int size = bottom_blob->w * bottom_blob->h;

                //const float* ptr = bottom_blob.channel(q);
				const float *ptr = (float *)(Mat_channel(bottom_blob, q).data);
                memcpy(outptr, ptr, size * elemsize);

                outptr += size;
            }
        }

        return 0;
    }

    if (dims == 3 && pthis->axis == 2)
    {
        // interleave dim width
        //int h = bottom_blobs[0].h;
        //int channels = bottom_blobs[0].c;
		int h = ((Mat *)vector_get_data(bottom_blobs, 0))->h;
		int channels = ((Mat *)vector_get_data(bottom_blobs, 0))->c;

        // total height
        int top_w = 0;
        for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
        {
            //const Mat& bottom_blob = bottom_blobs[b];
			const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);
            top_w += bottom_blob->w;
        }

        //Mat& top_blob = top_blobs[0];
		Mat *top_blob = (Mat *)vector_get_data(top_blobs, 0);
        //top_blob.create(top_w, h, channels, elemsize, opt.blob_allocator);
		Mat_dim_create(top_blob,top_w, h, channels, elemsize, opt->blob_allocator);
        //if (top_blob.empty())
		if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            //float* outptr = (float* )top_blob.channel(q);
            float *outptr = (float *)(Mat_channel(top_blob, q).data);
            for (int i=0; i<h; i++)
            {
                for (size_t b=0; b<vector_get_num(bottom_blobs); b++)
                {
                    //const Mat& bottom_blob = bottom_blobs[b];
					const Mat* bottom_blob = (Mat *)vector_get_data(bottom_blobs,b);

                    //const float* ptr = bottom_blob.channel(q).row(i);
					
                    Mat T0 = Mat_channel(bottom_blob, q);
                    const float *ptr = Mat_row(&T0, i);
                    memcpy(outptr, ptr, bottom_blob->w * elemsize);

                    outptr += bottom_blob->w;
                }
            }
        }

        return 0;
    }

    return 0;
}

// Concat::Concat()
// {
//     one_blob_only = false;
//     support_inplace = false;
// }
void Concat_init(Concat *pthis)
{
Layer_init(&(pthis->layer));
pthis->layer.Layer_release = Concat_deinit;
pthis->layer.load_param = _Concat_load_param;
pthis->layer.forward_vector = _Concat_forward_vector;
pthis->layer.one_blob_only = false;
pthis->layer.support_inplace = false;

}
void Concat_deinit(Layer *ly){
    //Concat *pthis = (Concat*)ly;
    Layer_deinit(ly);

}
