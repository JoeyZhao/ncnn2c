#include "batchnorm.h"
#include "mat.h"
#include <math.h>
DEFINE_LAYER_CREATOR(BatchNorm)
static int _batchnorm_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    BatchNorm *bt = (BatchNorm*)ly;
    bt->channels = ParamDict_get_int(pd, 0, 0);
    bt->eps = ParamDict_get_float(pd, 1, 0.f);
    return 0;
}

static int _batchnorm_load_model(Layer *ly, const ModelBin *mb) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    BatchNorm *bt = (BatchNorm*)ly;
    bt->slope_data = mb->vec_load((struct _ModelBin *)mb, bt->channels, 1);
    if (Mat_empty(&(bt->slope_data)))
        return -100;

    bt->mean_data = mb->vec_load((struct _ModelBin *)mb, bt->channels, 1);
    if (Mat_empty(&(bt->mean_data)))
        return -100;

    bt->var_data = mb->vec_load((struct _ModelBin *)mb, bt->channels, 1);
    if (Mat_empty(&(bt->var_data)))
        return -100;

    bt->bias_data = mb->vec_load((struct _ModelBin *)mb, bt->channels, 1);
    if (Mat_empty(&(bt->bias_data)))
        return -100;

    // bt->a_data.create(bt->channels);
    Mat_vec_create(&(bt->a_data), bt->channels, 4U, 0);
    if (Mat_empty(&(bt->a_data)))
        return -100;
    // bt->b_data.create(bt->channels);
    Mat_vec_create(&(bt->b_data), bt->channels, 4U, 0);
    if (Mat_empty(&(bt->b_data)))
        return -100;
    float *var_data_float = (float *)bt->var_data.data;
    float *a_data_float = (float *)bt->a_data.data;
    float *b_data_float = (float *)bt->b_data.data;
    float *bias_data_float = (float *)bt->bias_data.data;
    float *slope_data_float = (float *)bt->slope_data.data;
    float *mean_data_float = (float *)bt->mean_data.data;
    for (int i = 0; i < bt->channels; i++) {
        float sqrt_var = sqrt(var_data_float[i] + bt->eps);
        a_data_float[i] = bias_data_float[i] - slope_data_float[i] * mean_data_float[i] / sqrt_var;
        b_data_float[i] = slope_data_float[i] / sqrt_var;
    }

    return 0;
}

static int _batchnorm_forward_inplace_mat(Layer *ly, Mat *bottom_top_blob, const Option *opt) {
    // a = bias - slope * mean / sqrt(var)
    // b = slope / sqrt(var)
    // value = b * value + a
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    BatchNorm *bt = (BatchNorm*)ly;
    int dims = bottom_top_blob->dims;

    if (dims == 1) {
        int w = bottom_top_blob->w;

        float *ptr = (float *)(bottom_top_blob->data);
        float *a_data_float = (float *)bt->a_data.data;
        float *b_data_float = (float *)bt->b_data.data;
        for (int i = 0; i < w; i++) {
            ptr[i] = b_data_float[i] * ptr[i] + a_data_float[i];
        }
    }

    if (dims == 2) {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        float *a_data_float = (float *)bt->a_data.data;
        float *b_data_float = (float *)bt->b_data.data;
        for (int i = 0; i < h; i++) {
            float *ptr = Mat_row(bottom_top_blob, i);
            float a = a_data_float[i];
            float b = b_data_float[i];
            for (int j = 0; j < w; j++) {
                ptr[j] = b * ptr[j] + a;
            }
        }
    }

    if (dims == 3) {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        int size = w * h;
        float *a_data_float = (float *)bt->a_data.data;
        float *b_data_float = (float *)bt->b_data.data;
        for (int q = 0; q < bt->channels; q++) {
            float *ptr = (float *)(Mat_channel(bottom_top_blob, q).data);
            float a = a_data_float[q];
            float b = b_data_float[q];
            for (int i = 0; i < size; i++) {
                ptr[i] = b * ptr[i] + a;
            }
        }
    }

    return 0;
}
void BatchNorm_init(BatchNorm *bt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(bt->layer));
    bt->layer.Layer_release = BatchNorm_deinit;
    bt->layer.one_blob_only = true;
    bt->layer.support_inplace = true;
    bt->layer.load_model = _batchnorm_load_model;
    bt->layer.load_param = _batchnorm_load_param;
    bt->layer.forward_inplace_mat = _batchnorm_forward_inplace_mat;
    bt->slope_data = Mat_default_init();
    bt->mean_data = Mat_default_init();
    bt->bias_data = Mat_default_init();
    bt->var_data = Mat_default_init();
    bt->a_data = Mat_default_init();
    bt->b_data = Mat_default_init();
}

void BatchNorm_deinit(Layer * ly) {
    BatchNorm *bt= (BatchNorm *)ly;
    Layer_deinit(ly);
    Mat_deinit(&bt->slope_data);
    Mat_deinit(&bt->mean_data);
    Mat_deinit(&bt->bias_data);
    Mat_deinit(&bt->var_data);
    Mat_deinit(&bt->a_data);
    Mat_deinit(&bt->b_data);
}