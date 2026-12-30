/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 *
 * SEFR for DuckDB: a classifier trained in one pass by an aggregate function.
 *
 *   sefr_fit(label, features)            aggregate, returns a model (BLOB)
 *   sefr_refine(model, label, features)  aggregate, the optional second pass
 *   sefr_predict(model, features)        the class of a row (INTEGER)
 *   sefr_scores(model, features)         the score of each class (DOUBLE[])
 *   sefr_combine(model, model)           one model from what both learned
 *
 * A model is the byte format of the SEFR C library (src/sefr.c), so it can be
 * loaded by sefr_load() on a microcontroller or by the CircuitPython library.
 */

#include "duckdb_extension.h"

#include "sefr.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The API table; DUCKDB_EXTENSION_ENTRYPOINT at the end of this file defines it. */
DUCKDB_EXTENSION_EXTERN

/* Labels are class numbers. Each class costs memory in every group, so they stop at 255. */
#define MAX_LABEL 255

static int row_valid(const uint64_t *validity, idx_t row)
{
    return validity == NULL || ((validity[row / 64] >> (row % 64)) & 1u) != 0;
}

static void set_null(duckdb_vector vector, idx_t row)
{
    duckdb_vector_ensure_validity_writable(vector);
    duckdb_validity_set_row_invalid(duckdb_vector_get_validity(vector), row);
}

/* A model and its storage in one allocation. */
static sefr_t *new_model(uint16_t n_features, uint16_t n_classes)
{
    size_t words = SEFR_WORDS(n_features, n_classes);
    sefr_t *model = (sefr_t *)malloc(sizeof(sefr_t) + words * sizeof(sefr_word_t));
    if (model != NULL) {
        sefr_init(model, n_features, n_classes, (sefr_word_t *)(model + 1), words);
    }
    return model;
}

static sefr_t *clone_model(const sefr_t *model)
{
    size_t words = SEFR_WORDS(model->n_features, model->n_classes);
    sefr_t *copy = (sefr_t *)malloc(sizeof(sefr_t) + words * sizeof(sefr_word_t));
    if (copy != NULL) {
        *copy = *model;
        copy->storage = (sefr_word_t *)(copy + 1);
        memcpy(copy->storage, model->storage, words * sizeof(sefr_word_t));
    }
    return copy;
}

/* Loads saved bytes into a new model, or returns NULL and an error message. */
static sefr_t *load_model(const uint8_t *data, size_t size, const char **error)
{
    uint16_t n;
    uint16_t k;
    sefr_t *model;
    if (sefr_saved_shape(data, size, &n, &k) != SEFR_OK) {
        *error = "not a SEFR model (make one with sefr_fit)";
        return NULL;
    }
    model = new_model(n, k);
    if (model == NULL) {
        *error = "out of memory";
        return NULL;
    }
    if (sefr_load(model, data, size) != SEFR_OK) {
        free(model);
        *error = "the SEFR model is damaged or cut short";
        return NULL;
    }
    return model;
}

/* Saves a model into a BLOB element of a vector. */
static int write_model(const sefr_t *model, duckdb_vector result, idx_t row)
{
    size_t size = SEFR_SAVED_SIZE(model->n_features, model->n_classes);
    uint8_t *bytes = (uint8_t *)malloc(size);
    if (bytes == NULL) {
        return 0;
    }
    sefr_save(model, bytes, size);
    duckdb_vector_assign_string_element_len(result, row, (const char *)bytes, size);
    free(bytes);
    return 1;
}

/* The features of one row: a DOUBLE[] list turned into floats. */
typedef struct {
    float *values;
    size_t count;
    size_t capacity;
} features_t;

typedef enum { FEATURES_OK, FEATURES_NULL, FEATURES_BAD } features_status_t;

static features_status_t read_features(duckdb_vector list, idx_t row, features_t *out,
                                       const char **error)
{
    const duckdb_list_entry *entries = (const duckdb_list_entry *)duckdb_vector_get_data(list);
    duckdb_vector child = duckdb_list_vector_get_child(list);
    const double *values = (const double *)duckdb_vector_get_data(child);
    const uint64_t *child_validity = duckdb_vector_get_validity(child);
    duckdb_list_entry entry = entries[row];
    idx_t i;
    if (!row_valid(duckdb_vector_get_validity(list), row)) {
        return FEATURES_NULL;
    }
    if (entry.length == 0 || entry.length > 65535u) {
        *error = "the features must be a list of 1 to 65535 numbers";
        return FEATURES_BAD;
    }
    if (entry.length > out->capacity) {
        float *bigger = (float *)realloc(out->values, (size_t)entry.length * sizeof(float));
        if (bigger == NULL) {
            *error = "out of memory";
            return FEATURES_BAD;
        }
        out->values = bigger;
        out->capacity = (size_t)entry.length;
    }
    for (i = 0; i < entry.length; i++) {
        double value;
        if (!row_valid(child_validity, entry.offset + i)) {
            return FEATURES_NULL;
        }
        value = values[entry.offset + i];
        if (!(fabs(value) <= (double)FLT_MAX)) {
            *error = "the features must be finite numbers that fit in a FLOAT";
            return FEATURES_BAD;
        }
        out->values[i] = (float)value;
    }
    out->count = (size_t)entry.length;
    return FEATURES_OK;
}

/* ------------------------------------------------------------------ sefr_fit */

typedef struct {
    sefr_t *model; /* NULL until the group's first row */
} fit_state_t;

static idx_t fit_size(duckdb_function_info info)
{
    (void)info;
    return sizeof(fit_state_t);
}

static void fit_init(duckdb_function_info info, duckdb_aggregate_state state)
{
    (void)info;
    ((fit_state_t *)state)->model = NULL;
}

static void fit_destroy(duckdb_aggregate_state *states, idx_t count)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        fit_state_t *state = (fit_state_t *)states[i];
        free(state->model);
        state->model = NULL;
    }
}

/* Makes room for classes up to n_classes - 1, keeping what the model learned. */
static int ensure_classes(sefr_t **model, uint16_t n_classes)
{
    sefr_t *bigger;
    if ((*model)->n_classes >= n_classes) {
        return 1;
    }
    bigger = new_model((*model)->n_features, n_classes);
    if (bigger == NULL) {
        return 0;
    }
    sefr_merge(bigger, *model);
    free(*model);
    *model = bigger;
    return 1;
}

/* The overloads with BOOLEAN labels point their extra info here. */
static int boolean_labels = 1;

/* Reads the label of a row: a class number, or false (0) and true (1). */
static int read_label(duckdb_function_info info, duckdb_vector labels, idx_t row, uint16_t *label,
                      int *missing)
{
    int64_t value;
    if (!row_valid(duckdb_vector_get_validity(labels), row)) {
        *missing = 1;
        return 1;
    }
    if (duckdb_aggregate_function_get_extra_info(info) == &boolean_labels) {
        value = ((const uint8_t *)duckdb_vector_get_data(labels))[row] != 0;
    } else {
        value = ((const int64_t *)duckdb_vector_get_data(labels))[row];
    }
    if (value < 0 || value > MAX_LABEL) {
        return 0;
    }
    *label = (uint16_t)value;
    *missing = 0;
    return 1;
}

static void fit_update(duckdb_function_info info, duckdb_data_chunk input,
                       duckdb_aggregate_state *states)
{
    idx_t rows = duckdb_data_chunk_get_size(input);
    duckdb_vector labels = duckdb_data_chunk_get_vector(input, 0);
    duckdb_vector lists = duckdb_data_chunk_get_vector(input, 1);
    features_t features = {NULL, 0, 0};
    char message[160];
    idx_t row;
    for (row = 0; row < rows; row++) {
        fit_state_t *state = (fit_state_t *)states[row];
        const char *error = NULL;
        uint16_t label = 0;
        int missing = 0;
        features_status_t status;
        if (!read_label(info, labels, row, &label, &missing)) {
            duckdb_aggregate_function_set_error(
                info, "sefr_fit: the label must be a class number from 0 to 255");
            break;
        }
        status = read_features(lists, row, &features, &error);
        if (status == FEATURES_BAD) {
            snprintf(message, sizeof message, "sefr_fit: %s", error);
            duckdb_aggregate_function_set_error(info, message);
            break;
        }
        if (missing || status == FEATURES_NULL) {
            continue; /* like other aggregates, skip rows with NULLs */
        }
        if (state->model == NULL) {
            state->model = new_model((uint16_t)features.count, (uint16_t)(label < 1 ? 2 : label + 1));
        } else if (features.count != state->model->n_features) {
            snprintf(message, sizeof message,
                     "sefr_fit: every row of a group needs the same number of features "
                     "(%u, then %u)",
                     (unsigned)state->model->n_features, (unsigned)features.count);
            duckdb_aggregate_function_set_error(info, message);
            break;
        } else if (!ensure_classes(&state->model, (uint16_t)(label + 1))) {
            fit_destroy(&states[row], 1);
        }
        if (state->model == NULL) {
            duckdb_aggregate_function_set_error(info, "sefr_fit: out of memory");
            break;
        }
        if (sefr_count(state->model, label) == UINT32_MAX) {
            duckdb_aggregate_function_set_error(info, "sefr_fit: a class has more than 4294967295 rows");
            break;
        }
        sefr_learn(state->model, features.values, label);
    }
    free(features.values);
}

static void fit_combine(duckdb_function_info info, duckdb_aggregate_state *source,
                        duckdb_aggregate_state *target, idx_t count)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        const fit_state_t *from = (const fit_state_t *)source[i];
        fit_state_t *into = (fit_state_t *)target[i];
        uint16_t c;
        if (from->model == NULL) {
            continue;
        }
        if (into->model == NULL) {
            /* Copy rather than take: DuckDB may combine the same source again. */
            into->model = new_model(from->model->n_features, from->model->n_classes);
        } else if (into->model->n_features != from->model->n_features) {
            duckdb_aggregate_function_set_error(
                info, "sefr_fit: every row of a group needs the same number of features");
            return;
        } else if (!ensure_classes(&into->model, from->model->n_classes)) {
            fit_destroy(&target[i], 1);
        }
        if (into->model == NULL) {
            duckdb_aggregate_function_set_error(info, "sefr_fit: out of memory");
            return;
        }
        for (c = 0; c < from->model->n_classes; c++) {
            if ((uint64_t)sefr_count(into->model, c) + sefr_count(from->model, c) > UINT32_MAX) {
                duckdb_aggregate_function_set_error(info,
                                                    "sefr_fit: a class has more than 4294967295 rows");
                return;
            }
        }
        sefr_merge(into->model, from->model);
    }
}

static void fit_finalize(duckdb_function_info info, duckdb_aggregate_state *source,
                         duckdb_vector result, idx_t count, idx_t offset)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        fit_state_t *state = (fit_state_t *)source[i];
        /* Training only rewrites the weights, so the state stays usable. */
        if (state->model == NULL || sefr_train(state->model) != SEFR_OK) {
            set_null(result, offset + i); /* fewer than two classes */
        } else if (!write_model(state->model, result, offset + i)) {
            duckdb_aggregate_function_set_error(info, "sefr_fit: out of memory");
            return;
        }
    }
}

/* --------------------------------------------------------------- sefr_refine */

typedef struct {
    sefr_t *model;  /* NULL until the group's first row */
    uint8_t *bytes; /* the model the group refines, to check every row uses it */
    size_t size;
} refine_state_t;

static idx_t refine_size(duckdb_function_info info)
{
    (void)info;
    return sizeof(refine_state_t);
}

static void refine_init(duckdb_function_info info, duckdb_aggregate_state state)
{
    refine_state_t *s = (refine_state_t *)state;
    (void)info;
    s->model = NULL;
    s->bytes = NULL;
    s->size = 0;
}

static void refine_destroy(duckdb_aggregate_state *states, idx_t count)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        refine_state_t *state = (refine_state_t *)states[i];
        free(state->model);
        free(state->bytes);
        state->model = NULL;
        state->bytes = NULL;
    }
}

static const char *start_refine(refine_state_t *state, const uint8_t *data, size_t size)
{
    const char *error = NULL;
    sefr_t *model = load_model(data, size, &error);
    if (model == NULL) {
        return error;
    }
    if (!sefr_is_trained(model)) {
        free(model);
        return "the model is not trained";
    }
    if (sefr_begin_refine(model) != SEFR_OK) {
        free(model);
        return "the second pass needs a model with rows of every class from 0 to its highest";
    }
    state->bytes = (uint8_t *)malloc(size);
    if (state->bytes == NULL) {
        free(model);
        return "out of memory";
    }
    memcpy(state->bytes, data, size);
    state->size = size;
    state->model = model;
    return NULL;
}

static void refine_update(duckdb_function_info info, duckdb_data_chunk input,
                          duckdb_aggregate_state *states)
{
    idx_t rows = duckdb_data_chunk_get_size(input);
    duckdb_vector models = duckdb_data_chunk_get_vector(input, 0);
    duckdb_vector labels = duckdb_data_chunk_get_vector(input, 1);
    duckdb_vector lists = duckdb_data_chunk_get_vector(input, 2);
    duckdb_string_t *blobs = (duckdb_string_t *)duckdb_vector_get_data(models);
    const uint64_t *model_validity = duckdb_vector_get_validity(models);
    features_t features = {NULL, 0, 0};
    const char *checked_data = NULL; /* a blob known to match checked_state */
    const refine_state_t *checked_state = NULL;
    char message[160];
    idx_t row;
    for (row = 0; row < rows; row++) {
        refine_state_t *state = (refine_state_t *)states[row];
        const char *error = NULL;
        const uint8_t *data;
        size_t size;
        uint16_t label = 0;
        int missing = 0;
        features_status_t status;
        if (!read_label(info, labels, row, &label, &missing)) {
            duckdb_aggregate_function_set_error(
                info, "sefr_refine: the label must be a class number from 0 to 255");
            break;
        }
        status = read_features(lists, row, &features, &error);
        if (status == FEATURES_BAD) {
            snprintf(message, sizeof message, "sefr_refine: %s", error);
            duckdb_aggregate_function_set_error(info, message);
            break;
        }
        if (missing || status == FEATURES_NULL || !row_valid(model_validity, row)) {
            continue;
        }
        data = (const uint8_t *)duckdb_string_t_data(&blobs[row]);
        size = duckdb_string_t_length(blobs[row]);
        if (state->model == NULL) {
            error = start_refine(state, data, size);
        } else if (!((const char *)data == checked_data && state == checked_state) &&
                   (size != state->size || memcmp(data, state->bytes, size) != 0)) {
            error = "every row of a group must use the same model";
        }
        if (error != NULL) {
            snprintf(message, sizeof message, "sefr_refine: %s", error);
            duckdb_aggregate_function_set_error(info, message);
            break;
        }
        checked_data = (const char *)data;
        checked_state = state;
        if (features.count != state->model->n_features) {
            snprintf(message, sizeof message, "sefr_refine: the model has %u features but a row has %u",
                     (unsigned)state->model->n_features, (unsigned)features.count);
            duckdb_aggregate_function_set_error(info, message);
            break;
        }
        if (label >= state->model->n_classes) {
            snprintf(message, sizeof message, "sefr_refine: the model has no class %u",
                     (unsigned)label);
            duckdb_aggregate_function_set_error(info, message);
            break;
        }
        if (state->model->lda_count == UINT32_MAX) {
            duckdb_aggregate_function_set_error(info, "sefr_refine: a group has more than 4294967295 rows");
            break;
        }
        sefr_refine(state->model, features.values, label);
    }
    free(features.values);
}

static void refine_combine(duckdb_function_info info, duckdb_aggregate_state *source,
                           duckdb_aggregate_state *target, idx_t count)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        const refine_state_t *from = (const refine_state_t *)source[i];
        refine_state_t *into = (refine_state_t *)target[i];
        if (from->model == NULL) {
            continue;
        }
        if (into->model == NULL) {
            into->model = clone_model(from->model);
            into->bytes = (uint8_t *)malloc(from->size);
            if (into->model == NULL || into->bytes == NULL) {
                refine_destroy(&target[i], 1);
                duckdb_aggregate_function_set_error(info, "sefr_refine: out of memory");
                return;
            }
            memcpy(into->bytes, from->bytes, from->size);
            into->size = from->size;
            continue;
        }
        if ((uint64_t)into->model->lda_count + from->model->lda_count > UINT32_MAX) {
            duckdb_aggregate_function_set_error(info, "sefr_refine: a group has more than 4294967295 rows");
            return;
        }
        if (into->size != from->size || memcmp(into->bytes, from->bytes, from->size) != 0 ||
            sefr_merge_refine(into->model, from->model) != SEFR_OK) {
            duckdb_aggregate_function_set_error(info,
                                                "sefr_refine: every row of a group must use the same model");
            return;
        }
    }
}

static void refine_finalize(duckdb_function_info info, duckdb_aggregate_state *source,
                            duckdb_vector result, idx_t count, idx_t offset)
{
    idx_t i;
    for (i = 0; i < count; i++) {
        const refine_state_t *state = (const refine_state_t *)source[i];
        sefr_t *done;
        if (state->model == NULL) {
            set_null(result, offset + i);
            continue;
        }
        /* Finish a copy, so the state can still be combined afterwards. */
        done = clone_model(state->model);
        if (done == NULL) {
            duckdb_aggregate_function_set_error(info, "sefr_refine: out of memory");
            return;
        }
        if (sefr_end_refine(done) != SEFR_OK) {
            set_null(result, offset + i); /* the class scores were degenerate */
        } else if (!write_model(done, result, offset + i)) {
            free(done);
            duckdb_aggregate_function_set_error(info, "sefr_refine: out of memory");
            return;
        }
        free(done);
    }
}

/* ------------------------------------------------- sefr_predict, sefr_scores */

/* The last model a scalar function loaded within one chunk. */
typedef struct {
    sefr_t *model;
    const char *data;
    uint32_t size;
} model_cache_t;

static sefr_t *cached_model(model_cache_t *cache, duckdb_string_t *blob, const char **error)
{
    const char *data = duckdb_string_t_data(blob);
    uint32_t size = duckdb_string_t_length(*blob);
    if (cache->model != NULL && size == cache->size &&
        (data == cache->data || memcmp(data, cache->data, size) == 0)) {
        return cache->model;
    }
    free(cache->model);
    cache->model = load_model((const uint8_t *)data, size, error);
    cache->data = data;
    cache->size = size;
    return cache->model;
}

static void set_null_result(duckdb_vector output, idx_t row, int scores_wanted)
{
    if (scores_wanted) {
        duckdb_list_entry *entries = (duckdb_list_entry *)duckdb_vector_get_data(output);
        entries[row].offset = duckdb_list_vector_get_size(output);
        entries[row].length = 0;
    }
    set_null(output, row);
}

/* Applies the model of each row to its features: the class for sefr_predict
 * (scores_wanted 0), the score of every class for sefr_scores. */
static void apply_model(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output,
                        int scores_wanted, const char *name)
{
    idx_t rows = duckdb_data_chunk_get_size(input);
    duckdb_vector models = duckdb_data_chunk_get_vector(input, 0);
    duckdb_vector lists = duckdb_data_chunk_get_vector(input, 1);
    duckdb_string_t *blobs = (duckdb_string_t *)duckdb_vector_get_data(models);
    const uint64_t *model_validity = duckdb_vector_get_validity(models);
    model_cache_t cache = {NULL, NULL, 0};
    features_t features = {NULL, 0, 0};
    float *scores = NULL;
    size_t scores_capacity = 0;
    char message[160];
    idx_t row;
    for (row = 0; row < rows; row++) {
        const char *error = NULL;
        features_status_t status;
        sefr_t *model;
        int best;
        if (!row_valid(model_validity, row)) {
            set_null_result(output, row, scores_wanted);
            continue;
        }
        model = cached_model(&cache, &blobs[row], &error);
        status = model == NULL ? FEATURES_BAD : read_features(lists, row, &features, &error);
        if (status == FEATURES_BAD) {
            snprintf(message, sizeof message, "%s: %s", name, error);
            duckdb_scalar_function_set_error(info, message);
            break;
        }
        if (status == FEATURES_NULL || !sefr_is_trained(model)) {
            set_null_result(output, row, scores_wanted);
            continue;
        }
        if (features.count != model->n_features) {
            snprintf(message, sizeof message, "%s: the model has %u features but the row has %u",
                     name, (unsigned)model->n_features, (unsigned)features.count);
            duckdb_scalar_function_set_error(info, message);
            break;
        }
        if (scores_capacity < model->n_classes) {
            float *bigger = (float *)realloc(scores, model->n_classes * sizeof(float));
            if (bigger == NULL) {
                duckdb_scalar_function_set_error(info, "out of memory");
                break;
            }
            scores = bigger;
            scores_capacity = model->n_classes;
        }
        best = sefr_scores(model, features.values, scores);
        if (!scores_wanted) {
            ((int32_t *)duckdb_vector_get_data(output))[row] = best;
        } else {
            idx_t start = duckdb_list_vector_get_size(output);
            duckdb_list_entry *entries = (duckdb_list_entry *)duckdb_vector_get_data(output);
            double *values;
            uint16_t c;
            duckdb_list_vector_reserve(output, start + model->n_classes);
            values = (double *)duckdb_vector_get_data(duckdb_list_vector_get_child(output));
            for (c = 0; c < model->n_classes; c++) {
                values[start + c] = (double)scores[c];
            }
            duckdb_list_vector_set_size(output, start + model->n_classes);
            entries[row].offset = start;
            entries[row].length = model->n_classes;
        }
    }
    free(cache.model);
    free(features.values);
    free(scores);
}

static void predict_function(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output)
{
    apply_model(info, input, output, 0, "sefr_predict");
}

static void scores_function(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output)
{
    apply_model(info, input, output, 1, "sefr_scores");
}

/* -------------------------------------------------------------- sefr_combine */

static void combine_function(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output)
{
    idx_t rows = duckdb_data_chunk_get_size(input);
    duckdb_vector first = duckdb_data_chunk_get_vector(input, 0);
    duckdb_vector second = duckdb_data_chunk_get_vector(input, 1);
    duckdb_string_t *a_blobs = (duckdb_string_t *)duckdb_vector_get_data(first);
    duckdb_string_t *b_blobs = (duckdb_string_t *)duckdb_vector_get_data(second);
    const uint64_t *a_valid = duckdb_vector_get_validity(first);
    const uint64_t *b_valid = duckdb_vector_get_validity(second);
    char message[160];
    idx_t row;
    for (row = 0; row < rows; row++) {
        const char *error = NULL;
        sefr_t *a;
        sefr_t *b;
        sefr_t *both;
        int has_a = row_valid(a_valid, row);
        int has_b = row_valid(b_valid, row);
        if (!has_a || !has_b) {
            /* One model and nothing: the one model, as it is. */
            duckdb_string_t *only = has_a ? &a_blobs[row] : &b_blobs[row];
            if (!has_a && !has_b) {
                set_null(output, row);
            } else {
                duckdb_vector_assign_string_element_len(output, row, duckdb_string_t_data(only),
                                                        duckdb_string_t_length(*only));
            }
            continue;
        }
        a = load_model((const uint8_t *)duckdb_string_t_data(&a_blobs[row]),
                       duckdb_string_t_length(a_blobs[row]), &error);
        b = a == NULL ? NULL
                      : load_model((const uint8_t *)duckdb_string_t_data(&b_blobs[row]),
                                   duckdb_string_t_length(b_blobs[row]), &error);
        if (b != NULL && a->n_features != b->n_features) {
            error = "the models have different numbers of features";
        }
        both = error == NULL ? new_model(a->n_features, a->n_classes > b->n_classes ? a->n_classes
                                                                                    : b->n_classes)
                             : NULL;
        if (error == NULL && both == NULL) {
            error = "out of memory";
        }
        if (error != NULL) {
            free(a);
            free(b);
            snprintf(message, sizeof message, "sefr_combine: %s", error);
            duckdb_scalar_function_set_error(info, message);
            return;
        }
        sefr_merge(both, a);
        sefr_merge(both, b);
        if (sefr_train(both) != SEFR_OK) {
            set_null(output, row);
        } else if (!write_model(both, output, row)) {
            duckdb_scalar_function_set_error(info, "sefr_combine: out of memory");
        }
        free(a);
        free(b);
        free(both);
    }
}

/* -------------------------------------------------------------- registration */

/* Registers an aggregate twice: with BIGINT labels, and with BOOLEAN labels for two classes.
 * parameters[label_index] is the label's place; its type there is not used. */
static void register_aggregate(duckdb_connection connection, const char *name,
                               duckdb_logical_type *parameters, idx_t parameter_count,
                               idx_t label_index, duckdb_logical_type result,
                               duckdb_aggregate_state_size size, duckdb_aggregate_init_t init,
                               duckdb_aggregate_update_t update, duckdb_aggregate_combine_t combine,
                               duckdb_aggregate_finalize_t finalize,
                               duckdb_aggregate_destroy_t destroy)
{
    duckdb_aggregate_function_set set = duckdb_create_aggregate_function_set(name);
    duckdb_logical_type label_types[2];
    int overload;
    label_types[0] = duckdb_create_logical_type(DUCKDB_TYPE_BIGINT);
    label_types[1] = duckdb_create_logical_type(DUCKDB_TYPE_BOOLEAN);
    for (overload = 0; overload < 2; overload++) {
        duckdb_aggregate_function function = duckdb_create_aggregate_function();
        idx_t i;
        duckdb_aggregate_function_set_name(function, name);
        for (i = 0; i < parameter_count; i++) {
            duckdb_aggregate_function_add_parameter(
                function, i == label_index ? label_types[overload] : parameters[i]);
        }
        duckdb_aggregate_function_set_return_type(function, result);
        duckdb_aggregate_function_set_functions(function, size, init, update, combine, finalize);
        duckdb_aggregate_function_set_destructor(function, destroy);
        if (overload == 1) {
            duckdb_aggregate_function_set_extra_info(function, &boolean_labels, NULL);
        }
        duckdb_add_aggregate_function_to_set(set, function);
        duckdb_destroy_aggregate_function(&function);
    }
    duckdb_register_aggregate_function_set(connection, set);
    duckdb_destroy_aggregate_function_set(&set);
    duckdb_destroy_logical_type(&label_types[0]);
    duckdb_destroy_logical_type(&label_types[1]);
}

/* takes_nulls: the function gets NULL arguments, instead of DuckDB answering NULL for it. */
static void register_scalar(duckdb_connection connection, const char *name,
                            duckdb_logical_type first, duckdb_logical_type second,
                            duckdb_logical_type result, duckdb_scalar_function_t body,
                            int takes_nulls)
{
    duckdb_scalar_function function = duckdb_create_scalar_function();
    duckdb_scalar_function_set_name(function, name);
    if (takes_nulls) {
        duckdb_scalar_function_set_special_handling(function);
    }
    duckdb_scalar_function_add_parameter(function, first);
    duckdb_scalar_function_add_parameter(function, second);
    duckdb_scalar_function_set_return_type(function, result);
    duckdb_scalar_function_set_function(function, body);
    duckdb_register_scalar_function(connection, function);
    duckdb_destroy_scalar_function(&function);
}

DUCKDB_EXTENSION_ENTRYPOINT(duckdb_connection connection, duckdb_extension_info info,
                            struct duckdb_extension_access *access)
{
    duckdb_logical_type bigint = duckdb_create_logical_type(DUCKDB_TYPE_BIGINT);
    duckdb_logical_type integer = duckdb_create_logical_type(DUCKDB_TYPE_INTEGER);
    duckdb_logical_type real = duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE);
    duckdb_logical_type blob = duckdb_create_logical_type(DUCKDB_TYPE_BLOB);
    duckdb_logical_type list = duckdb_create_list_type(real);
    duckdb_logical_type fit_parameters[2];
    duckdb_logical_type refine_parameters[3];
    (void)info;
    (void)access;

    fit_parameters[0] = bigint;
    fit_parameters[1] = list;
    register_aggregate(connection, "sefr_fit", fit_parameters, 2, 0, blob, fit_size, fit_init,
                       fit_update, fit_combine, fit_finalize, fit_destroy);
    refine_parameters[0] = blob;
    refine_parameters[1] = bigint;
    refine_parameters[2] = list;
    register_aggregate(connection, "sefr_refine", refine_parameters, 3, 1, blob, refine_size,
                       refine_init, refine_update, refine_combine, refine_finalize, refine_destroy);
    register_scalar(connection, "sefr_predict", blob, list, integer, predict_function, 0);
    register_scalar(connection, "sefr_scores", blob, list, list, scores_function, 0);
    /* A NULL model is no model, so combining it with one gives that one. */
    register_scalar(connection, "sefr_combine", blob, blob, blob, combine_function, 1);

    duckdb_destroy_logical_type(&bigint);
    duckdb_destroy_logical_type(&integer);
    duckdb_destroy_logical_type(&real);
    duckdb_destroy_logical_type(&blob);
    duckdb_destroy_logical_type(&list);
    return true;
}
