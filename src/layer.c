#include "layer.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
//#include <algorithm>
#include <math.h>
//#include "cpu.h"

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverloaded-virtual"
#endif
#include "layer_declaration.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif

static void _Layer_release(Layer *ly) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_deinit(ly);
    return;
}

static int _load_param(Layer *ly, const ParamDict *pd /*pd*/) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return 0;
}

static int _load_model(Layer *ly, const ModelBin *mb /*mb*/) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return 0;
}

static int _create_pipeline(Layer *ly, const Option *opt /*opt*/) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return 0;
}

static int _destroy_pipeline(Layer *ly, const Option *opt /*opt*/) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return 0;
}

static int _forward_vector(Layer *ly, vector *bottom_blobs, vector *top_blobs, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (!ly->support_inplace)
        return -1;

    top_blobs = bottom_blobs;
    int top_blobs_num = vector_get_num(top_blobs);
    for (int i = 0; i < top_blobs_num; i++) {
        Blob *a = (Blob *)vector_get_data(bottom_blobs, i);
        vector_set_data(top_blobs, i, a);
        // top_blobs[i] =
        if (vector_get_data(top_blobs, i) == NULL)
            return -100;
    }

    return ly->forward_inplace_vector(ly, top_blobs, opt);
}

static int _forward_mat(Layer *ly, const Mat *bottom_blob, Mat *top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if (!ly->support_inplace)
        return -1;

    // top_blob = bottom_blob.clone(opt->blob_allocator);
    Mat tmp = Mat_clone(bottom_blob, opt->blob_allocator);
    Mat_assignment(top_blob, &tmp);
    Mat_release(&tmp);
    if (Mat_empty(top_blob))
        return -100;

    // return forward_inplace(top_blob, opt);
    return ly->forward_inplace_mat(ly, top_blob, opt);
}

static int _forward_inplace_vector(Layer *ly, vector *bottom_top_blobs, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return -1;
}

static int _forward_inplace_mat(Layer *ly, Mat *bottom_top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return -1;
}

static const layer_registry_entry layer_registry[] = {
#include "layer_registry.h"
};

static const int layer_registry_entry_count = sizeof(layer_registry) / sizeof(layer_registry_entry);

#if NCNN_STRING
int layer_to_index(const char *type) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    for (int i = 0; i < layer_registry_entry_count; i++) {
        if (strcmp(type, layer_registry[i].name) == 0)
            return i;
    }

    return -1;
}

Layer *create_layer_type(const char *type) {
    int index = layer_to_index(type);
    if (index == -1)
        return 0;

    return create_layer(index);
}
#endif // NCNN_STRING

Layer *create_layer(int index) {
    if (index < 0 || index >= layer_registry_entry_count)
        return 0;

    layer_creator_func layer_creator = layer_registry[index].creator;
    if (!layer_creator)
        return 0;

    Layer* layer = layer_creator();
    layer->typeindex = index;
    return layer;
}

void Layer_init(Layer *ly) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    ly->one_blob_only = false;
    ly->support_inplace = false;
    ly->support_vulkan = false;
    ly->support_packing = false;
    ly->Layer_release = _Layer_release;
    ly->load_param = _load_param;
    ly->load_model = _load_model;
    ly->create_pipeline = _create_pipeline;
    ly->destroy_pipeline = _destroy_pipeline;
    ly->bottoms = vector_create(sizeof(int), NULL, NULL);
    ly->tops = vector_create(sizeof(int), NULL, NULL);
}
void Layer_deinit(Layer *ly) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    vector_release(ly->bottoms);
    vector_release(ly->tops);
}