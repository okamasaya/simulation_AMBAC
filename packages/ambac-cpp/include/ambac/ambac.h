/* ambac core: C ABI.
 *
 * Every platform binding (Python/nanobind, MuJoCo plugin, ROS2 node,
 * Unity C# P/Invoke, UE5) uses only the functions declared here.
 * Units are SI (m, kg, s, rad, N m).
 */
#ifndef AMBAC_AMBAC_H
#define AMBAC_AMBAC_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef AMBAC_BUILDING_DLL
#    define AMBAC_API __declspec(dllexport)
#  else
#    define AMBAC_API __declspec(dllimport)
#  endif
#else
#  define AMBAC_API __attribute__((visibility("default")))
#endif

/* Return codes */
#define AMBAC_OK 0
#define AMBAC_ERR_ARG -1        /* invalid argument (null, non-positive limit) */
#define AMBAC_ERR_NOT_FOUND -2  /* unknown joint */
#define AMBAC_ERR_DUPLICATE -3  /* joint registered twice */

AMBAC_API const char* ambac_version(void);

/* Limit list (counterpart of the Python LimitList). Opaque handle. */
typedef struct ambac_limits ambac_limits;

AMBAC_API ambac_limits* ambac_limits_create(void);
AMBAC_API void ambac_limits_destroy(ambac_limits* lim);
AMBAC_API int ambac_limits_add(ambac_limits* lim, const char* joint,
                               double torque_max, double speed_max);
AMBAC_API int ambac_limits_count(const ambac_limits* lim);
/* Smallest remaining fraction of the joint's limits:
 * 1 = idle, 0 = at a limit, < 0 = beyond. */
AMBAC_API int ambac_limits_margin(const ambac_limits* lim, const char* joint,
                                  double torque, double speed, double* margin_out);

#ifdef __cplusplus
}
#endif
#endif /* AMBAC_AMBAC_H */
