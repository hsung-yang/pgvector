/*
 * cscs.c - CPCS (Computational Storage) offload for pgvector
 *
 * Provides SQL-callable functions that offload vector distance
 * computations to a CPCS-capable NVMe device via libcs.
 *
 * Env vars (same as DuckDB integration):
 *   CPCS_ENABLE=1
 *   CPCS_DEVICE_URI=172.21.7.24:4420
 *   CPCS_SUBNQN=nqn.2024-01.io.spdk:two-node
 *   CPCS_XNVME_SUBNQN=nqn.2024-01.io.spdk:two-node
 *   CPCS_XNVME_ADRFAM=IPv4
 */
#include "postgres.h"
#include "fmgr.h"
#include "utils/builtins.h"

#include "vector.h"

#include <cs_helpers.h>
#include <cs_api.h>
#include <string.h>
#include <math.h>

/* PG_MODULE_MAGIC is in vector.c */

#define CHECK_DIMS(a, b) do { \
	if ((a)->dim != (b)->dim) \
		ereport(ERROR, \
				(errcode(ERRCODE_DATA_EXCEPTION), \
				 errmsg("different vector dimensions %d and %d", (a)->dim, (b)->dim))); \
} while(0)

static bool cpcs_ready = false;
static bool cpcs_checked = false;

static bool
cpcs_available(void)
{
	if (cpcs_checked)
		return cpcs_ready;
	cpcs_checked = true;

	if (getenv("CPCS_ENABLE") == NULL)
		return false;
	if (getenv("CPCS_DEVICE_URI") == NULL)
		return false;

	cpcs_ready = true;
	return cpcs_ready;
}

static const char *
cpcs_uri(void)
{
	return getenv("CPCS_DEVICE_URI");
}

/*
 * cs_inner_product(vector, vector) -> float8
 * Offloads dot product to CPCS device.
 */
PG_FUNCTION_INFO_V1(cs_inner_product);
Datum
cs_inner_product(PG_FUNCTION_ARGS)
{
	Vector	   *a = PG_GETARG_VECTOR_P(0);
	Vector	   *b = PG_GETARG_VECTOR_P(1);
	int			dim = a->dim;
	size_t		input_size = (size_t)dim * 2 * sizeof(float);
	float		input_buf[VECTOR_MAX_DIM * 2];
	float		result_f = 0.0f;
	uint32_t	result_bits;
	csComputeResult cs_result;
	csStatus	status;

	CHECK_DIMS(a, b);

	if (!cpcs_available())
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("CPCS not enabled (set CPCS_ENABLE=1 and CPCS_DEVICE_URI)")));

	memcpy(input_buf, a->x, dim * sizeof(float));
	memcpy(input_buf + dim, b->x, dim * sizeof(float));

	status = csRunComputeExCached(cpcs_uri(),
								  CS_CSF_DOT_PRODUCT,
								  input_buf, input_size,
								  &result_bits, sizeof(result_bits),
								  NULL, 0,
								  &cs_result);
	if (status != CS_STATUS_SUCCESS)
		ereport(ERROR,
				(errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION),
				 errmsg("CPCS dot product failed (status=%d)", status)));

	memcpy(&result_f, &result_bits, sizeof(result_f));
	PG_RETURN_FLOAT8((double) result_f);
}

/*
 * cs_l2_distance(vector, vector) -> float8
 * Offloads L2 squared distance to CPCS device, takes sqrt on host.
 */
PG_FUNCTION_INFO_V1(cs_l2_distance);
Datum
cs_l2_distance(PG_FUNCTION_ARGS)
{
	Vector	   *a = PG_GETARG_VECTOR_P(0);
	Vector	   *b = PG_GETARG_VECTOR_P(1);
	int			dim = a->dim;
	size_t		input_size = (size_t)dim * 2 * sizeof(float);
	float		input_buf[VECTOR_MAX_DIM * 2];
	float		result_f = 0.0f;
	uint32_t	result_bits;
	csComputeResult cs_result;
	csStatus	status;

	CHECK_DIMS(a, b);

	if (!cpcs_available())
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("CPCS not enabled")));

	memcpy(input_buf, a->x, dim * sizeof(float));
	memcpy(input_buf + dim, b->x, dim * sizeof(float));

	status = csRunComputeExCached(cpcs_uri(),
								  CS_CSF_L2_DISTANCE_SQ,
										   input_buf, input_size,
										   &result_bits, sizeof(result_bits),
										   NULL, 0,
										   &cs_result);
	if (status != CS_STATUS_SUCCESS)
		ereport(ERROR,
				(errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION),
				 errmsg("CPCS L2 distance failed (status=%d)", status)));

	memcpy(&result_f, &result_bits, sizeof(result_f));
	PG_RETURN_FLOAT8(sqrt((double) result_f));
}

/*
 * cs_cosine_distance(vector, vector) -> float8
 * Offloads cosine similarity to CPCS device, returns 1 - similarity.
 */
PG_FUNCTION_INFO_V1(cs_cosine_distance);
Datum
cs_cosine_distance(PG_FUNCTION_ARGS)
{
	Vector	   *a = PG_GETARG_VECTOR_P(0);
	Vector	   *b = PG_GETARG_VECTOR_P(1);
	int			dim = a->dim;
	size_t		input_size = (size_t)dim * 2 * sizeof(float);
	float		input_buf[VECTOR_MAX_DIM * 2];
	float		result_f = 0.0f;
	uint32_t	result_bits;
	csComputeResult cs_result;
	csStatus	status;
	double		similarity;

	CHECK_DIMS(a, b);

	if (!cpcs_available())
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("CPCS not enabled")));

	memcpy(input_buf, a->x, dim * sizeof(float));
	memcpy(input_buf + dim, b->x, dim * sizeof(float));

	status = csRunComputeExCached(cpcs_uri(),
								  CS_CSF_COSINE_SIMILARITY,
										   input_buf, input_size,
										   &result_bits, sizeof(result_bits),
										   NULL, 0,
										   &cs_result);
	if (status != CS_STATUS_SUCCESS)
		ereport(ERROR,
				(errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION),
				 errmsg("CPCS cosine similarity failed (status=%d)", status)));

	memcpy(&result_f, &result_bits, sizeof(result_f));
	similarity = (double) result_f;

	if (similarity > 1) similarity = 1.0;
	else if (similarity < -1) similarity = -1.0;

	PG_RETURN_FLOAT8(1.0 - similarity);
}
