/*
 * cjson_check.c - small program that exercises the external cJSON library (data/external/cjson).
 *
 * Parses a JSON text, checks the values, builds a new object and prints both unformatted, so the
 * Python test can compare them with the json module. Prints "OK" and exits 0 when all checks pass.
 */
#include <stdio.h>
#include <string.h>

#include "cJSON.h"

static int fail(const char *what) {
    printf("FAIL %s\n", what);
    return 1;
}

int main(void) {
    const char *text =
        "{\"dataset\":\"CM1\",\"k\":4,\"alpha\":0.98438,"
        "\"metrics\":[\"CALL_PAIRS\",\"LOC_COMMENTS\",\"DESIGN_DENSITY\",\"NUM_UNIQUE_OPERANDS\"],"
        "\"optimal\":true,\"note\":null}";
    cJSON *doc = cJSON_Parse(text);
    if (doc == NULL) return fail("parse");

    const cJSON *k = cJSON_GetObjectItemCaseSensitive(doc, "k");
    const cJSON *alpha = cJSON_GetObjectItemCaseSensitive(doc, "alpha");
    const cJSON *metrics = cJSON_GetObjectItemCaseSensitive(doc, "metrics");
    const cJSON *name = cJSON_GetObjectItemCaseSensitive(doc, "dataset");
    if (!cJSON_IsNumber(k) || k->valueint != 4) return fail("k");
    if (!cJSON_IsNumber(alpha) || alpha->valuedouble < 0.98437 || alpha->valuedouble > 0.98439)
        return fail("alpha");
    if (!cJSON_IsArray(metrics) || cJSON_GetArraySize(metrics) != 4) return fail("metrics");
    if (!cJSON_IsString(name) || strcmp(name->valuestring, "CM1") != 0) return fail("dataset");
    if (!cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(doc, "optimal"))) return fail("optimal");
    if (!cJSON_IsNull(cJSON_GetObjectItemCaseSensitive(doc, "note"))) return fail("note");

    /* malformed input must be rejected */
    if (cJSON_Parse("{\"k\": 4,") != NULL) return fail("malformed accepted");

    cJSON *out = cJSON_CreateObject();
    cJSON_AddStringToObject(out, "solver", "simulated_annealing");
    cJSON_AddNumberToObject(out, "energy", -0.13487);
    cJSON_AddItemToObject(out, "selected", cJSON_Duplicate(metrics, 1));

    char *a = cJSON_PrintUnformatted(doc);
    char *b = cJSON_PrintUnformatted(out);
    printf("%s\n%s\nOK\n", a, b);
    cJSON_free(a);
    cJSON_free(b);
    cJSON_Delete(out);
    cJSON_Delete(doc);
    return 0;
}
