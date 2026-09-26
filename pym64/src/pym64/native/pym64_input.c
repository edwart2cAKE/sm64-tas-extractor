/*
 * pym64_input.c - Mupen64Plus input plugin + emulation-thread control hooks
 * for the pym64 Python frontend.
 *
 * One shared object plays two roles:
 *   1. A regular Mupen64Plus *input plugin* (GetKeys etc.). Controller data
 *      comes from values set by Python, from a queue of samples (movie
 *      playback), or from an optional C/Python poll callback.
 *   2. A set of hooks the Python frontend registers with the (patched) core:
 *        - interrupt hook (CoreSetInterruptHook): called at the end of every
 *          r4300 interrupt. This is where the emulation thread parks itself
 *          when a step is finished. Savestates can be taken/loaded there
 *          synchronously (CoreStateSaveMem/CoreStateLoadMem).
 *        - frame callback (M64CMD_SET_FRAME_CALLBACK): counts rendered frames.
 *
 * Python loads this library with ctypes (same dlopen handle as the core
 * uses, so the globals are shared), drives it via the pym64_* functions and
 * blocks in pym64_wait() with the GIL released.
 *
 * Threading model: the emulation thread runs CoreDoCommand(M64CMD_EXECUTE).
 * Whenever a stop condition is met at a *safe* interrupt, the emulation
 * thread blocks in park() and serves "tasks" posted by the controlling
 * thread (save/load state, read screen, arbitrary calls). Tasks run on the
 * emulation thread, so they may use the video plugin's GL context.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>

#define EXPORT __attribute__((visibility("default")))
#define CALL

/* ---- minimal copies of the Mupen64Plus API types we need ---- */
typedef enum { M64ERR_SUCCESS = 0, M64ERR_NOT_INIT, M64ERR_ALREADY_INIT, M64ERR_INCOMPATIBLE,
               M64ERR_INPUT_ASSERT, M64ERR_INPUT_INVALID } m64p_error;
typedef enum { M64PLUGIN_NULL = 0, M64PLUGIN_RSP, M64PLUGIN_GFX, M64PLUGIN_AUDIO,
               M64PLUGIN_INPUT, M64PLUGIN_CORE } m64p_plugin_type;
typedef void *m64p_dynlib_handle;

typedef struct { int Present; int RawData; int Plugin; int Type; } CONTROL;
typedef struct { CONTROL *Controls; } CONTROL_INFO;
typedef union { unsigned int Value; } BUTTONS;

#define PLUGIN_NONE 1
#define PLUGIN_MEMPAK 2
#define PLUGIN_RUMBLE_PAK 3
#define PLUGIN_TRANSFER_PAK 4
#define PLUGIN_RAW 5
#define CONT_TYPE_STANDARD 0

#define INPUT_API_VERSION 0x020101
#define PLUGIN_VERSION    0x000100

#define VI_INT 0x0001

typedef m64p_error (*ptr_CoreStateSaveMem)(unsigned char *, size_t, size_t *);
typedef m64p_error (*ptr_CoreStateLoadMem)(const unsigned char *, size_t);
typedef void (*ptr_ReadScreen2)(void *dest, int *width, int *height, int front);

/* ------------------------------------------------------------------ */
/* shared state                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t vi;               /* VI interrupts since power-on */
    uint64_t polls;            /* input samples (polls of the first present controller) */
    uint64_t frames;           /* gfx tasks / rendered frames (core frame callback) */
    uint64_t lag_vis;          /* VIs during which no poll happened */
    uint64_t frames_since_load;/* rendered frames since last state load (fb validity) */
    uint64_t polls_this_vi;    /* polls since the last VI */
} pym64_counters;

enum { MODE_FREE = 0, MODE_ANY = 1, MODE_VI = 2, MODE_POLL = 3, MODE_FRAME = 4 };
enum { WAIT_STOPPED = 1, WAIT_TIMEOUT = 0, WAIT_ENDED = -1 };
enum { TASK_NONE = 0, TASK_SAVE, TASK_LOAD, TASK_READSCREEN, TASK_CALL };

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;

static pym64_counters g_cnt;
static int g_mode = MODE_ANY;      /* stop at the very first safe interrupt */
static uint64_t g_target = 0;
static uint64_t g_max_vi = 0;      /* absolute VI limit for the current run (0 = none) */
static int g_pending_stop = 0;     /* condition met but interrupt was unsafe */
static int g_stopped = 0;
static int g_ended = 0;
static int g_hit_limit = 0;        /* last stop was caused by g_max_vi */
static unsigned int g_stop_event = 0;

/* task mailbox */
static int g_task = TASK_NONE;
static void *g_task_p0; static size_t g_task_n0; static int g_task_i0;
static size_t g_task_out_n; static int g_task_ret;
static int g_task_w, g_task_h;
static void (*g_task_fn)(void *);

static ptr_CoreStateSaveMem g_save_fn;
static ptr_CoreStateLoadMem g_load_fn;
static ptr_ReadScreen2 g_readscreen_fn;

/* input */
static CONTROL *g_controls;
static int g_present[4] = {1, 0, 0, 0};
static int g_pak[4] = {PLUGIN_NONE, PLUGIN_NONE, PLUGIN_NONE, PLUGIN_NONE};
static uint32_t g_cur[4];
static uint32_t g_last_polled[4];
static const uint32_t *g_queue;    /* n entries x 4 ports */
static size_t g_queue_len, g_queue_pos;
static uint32_t (*g_poll_cb)(int port, uint64_t poll_index, uint32_t current);
static uint32_t *g_rec;            /* recorded samples, n x 4 */
static size_t g_rec_len, g_rec_cap;
static int g_recording;

/* ------------------------------------------------------------------ */
/* emulation-thread side                                               */
/* ------------------------------------------------------------------ */

static void run_task_locked(void)
{
    int task = g_task;
    pthread_mutex_unlock(&g_mu);
    switch (task) {
    case TASK_SAVE: {
        size_t out = 0;
        g_task_ret = g_save_fn ? (int)g_save_fn((unsigned char *)g_task_p0, g_task_n0, &out) : -1;
        g_task_out_n = out;
        break;
    }
    case TASK_LOAD:
        g_task_ret = g_load_fn ? (int)g_load_fn((const unsigned char *)g_task_p0, g_task_n0) : -1;
        break;
    case TASK_READSCREEN: {
        int w = 0, h = 0;
        if (g_readscreen_fn) {
            g_readscreen_fn(g_task_p0, &w, &h, g_task_i0);
            g_task_ret = 0;
        } else {
            g_task_ret = -1;
        }
        g_task_w = w; g_task_h = h;
        break;
    }
    case TASK_CALL:
        if (g_task_fn) g_task_fn(g_task_p0);
        g_task_ret = 0;
        break;
    default:
        break;
    }
    pthread_mutex_lock(&g_mu);
    g_task = TASK_NONE;
    pthread_cond_broadcast(&g_cv);
}

static void park(unsigned int event_type)
{
    pthread_mutex_lock(&g_mu);
    g_stopped = 1;
    g_stop_event = event_type;
    g_mode = MODE_FREE;
    g_pending_stop = 0;
    pthread_cond_broadcast(&g_cv);
    while (g_stopped) {
        if (g_task != TASK_NONE)
            run_task_locked();
        else
            pthread_cond_wait(&g_cv, &g_mu);
    }
    pthread_mutex_unlock(&g_mu);
}

static int condition_met(void)
{
    switch (g_mode) {
    case MODE_ANY:   return 1;
    case MODE_VI:    return g_cnt.vi >= g_target;
    case MODE_POLL:  return g_cnt.polls >= g_target;
    case MODE_FRAME: return g_cnt.frames >= g_target;
    default:         return 0;
    }
}

/* Called by the patched core at the end of every interrupt. */
EXPORT void CALL pym64_interrupt_hook(void *ctx, unsigned int event_type, int safe)
{
    (void)ctx;
    int is_vi = (event_type & VI_INT) != 0;
    if (is_vi) {
        g_cnt.vi++;
        if (g_cnt.polls_this_vi == 0)
            g_cnt.lag_vis++;
        g_cnt.polls_this_vi = 0;
    }
    if (g_mode == MODE_FREE)
        return;
    if (!g_pending_stop) {
        int met = 0;
        if (g_mode == MODE_ANY)
            met = 1;
        else if (is_vi && condition_met())
            met = 1;
        else if (is_vi && g_max_vi && g_cnt.vi >= g_max_vi) {
            met = 1;
            g_hit_limit = 1;
        }
        if (met)
            g_pending_stop = 1;
    }
    if (g_pending_stop && safe)
        park(event_type);
}

/* Core frame callback (called once per gfx task). */
EXPORT void CALL pym64_frame_callback(unsigned int frame_index)
{
    (void)frame_index;
    g_cnt.frames++;
    g_cnt.frames_since_load++;
}

/* ------------------------------------------------------------------ */
/* controlling-thread side (called from Python via ctypes)             */
/* ------------------------------------------------------------------ */

EXPORT void pym64_set_core_functions(void *save_fn, void *load_fn)
{
    g_save_fn = (ptr_CoreStateSaveMem)save_fn;
    g_load_fn = (ptr_CoreStateLoadMem)load_fn;
}

EXPORT void pym64_set_readscreen(void *fn) { g_readscreen_fn = (ptr_ReadScreen2)fn; }

/* Reset everything before a new emulation run. The first safe interrupt
 * will park the emulation thread. */
EXPORT void pym64_reset_session(void)
{
    pthread_mutex_lock(&g_mu);
    memset(&g_cnt, 0, sizeof(g_cnt));
    g_mode = MODE_ANY;
    g_target = 0;
    g_max_vi = 0;
    g_pending_stop = 0;
    g_stopped = 0;
    g_ended = 0;
    g_hit_limit = 0;
    g_task = TASK_NONE;
    g_queue = NULL; g_queue_len = g_queue_pos = 0;
    memset(g_cur, 0, sizeof(g_cur));
    memset(g_last_polled, 0, sizeof(g_last_polled));
    g_rec_len = 0;
    pthread_mutex_unlock(&g_mu);
}

EXPORT void pym64_mark_ended(void)
{
    pthread_mutex_lock(&g_mu);
    g_ended = 1;
    g_stopped = 0;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
}

static void abs_deadline(struct timespec *ts, long timeout_ms)
{
    clock_gettime(CLOCK_REALTIME, ts);
    ts->tv_sec += timeout_ms / 1000;
    ts->tv_nsec += (timeout_ms % 1000) * 1000000L;
    if (ts->tv_nsec >= 1000000000L) { ts->tv_sec++; ts->tv_nsec -= 1000000000L; }
}

/* Wait until the emulation thread is parked. timeout_ms < 0: forever. */
EXPORT int pym64_wait(long timeout_ms)
{
    int r;
    struct timespec ts;
    if (timeout_ms >= 0) abs_deadline(&ts, timeout_ms);
    pthread_mutex_lock(&g_mu);
    while (!g_stopped && !g_ended) {
        if (timeout_ms >= 0) {
            if (pthread_cond_timedwait(&g_cv, &g_mu, &ts) == ETIMEDOUT)
                break;
        } else {
            pthread_cond_wait(&g_cv, &g_mu);
        }
    }
    r = g_stopped ? WAIT_STOPPED : (g_ended ? WAIT_ENDED : WAIT_TIMEOUT);
    pthread_mutex_unlock(&g_mu);
    return r;
}

/* Resume the parked emulation thread until 'mode' reaches absolute counter
 * value 'target' (checked at VI interrupts), or until absolute VI 'max_vi'
 * (0 = no limit). Returns 0 on success, -1 if not parked. */
EXPORT int pym64_resume(int mode, uint64_t target, uint64_t max_vi)
{
    pthread_mutex_lock(&g_mu);
    if (!g_stopped || g_ended) { pthread_mutex_unlock(&g_mu); return -1; }
    g_mode = mode;
    g_target = target;
    g_max_vi = max_vi;
    g_hit_limit = 0;
    g_pending_stop = 0;
    g_stopped = 0;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
    return 0;
}

/* resume + wait in one call (saves a ctypes round trip). */
EXPORT int pym64_run(int mode, uint64_t target, uint64_t max_vi, long timeout_ms)
{
    if (pym64_resume(mode, target, max_vi) != 0)
        return -2;
    return pym64_wait(timeout_ms);
}

/* Release the emulation thread for good (used when stopping the core). */
EXPORT void pym64_release(void)
{
    pthread_mutex_lock(&g_mu);
    g_mode = MODE_FREE;
    g_stopped = 0;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
}

static int post_task_locked(int task)
{
    g_task = task;
    pthread_cond_broadcast(&g_cv);
    while (g_task != TASK_NONE && !g_ended)
        pthread_cond_wait(&g_cv, &g_mu);
    return g_task_ret;
}

EXPORT int pym64_save_state(unsigned char *buf, size_t cap, size_t *out_size)
{
    int r;
    pthread_mutex_lock(&g_mu);
    if (!g_stopped) { pthread_mutex_unlock(&g_mu); return -100; }
    g_task_p0 = buf; g_task_n0 = cap; g_task_out_n = 0;
    r = post_task_locked(TASK_SAVE);
    if (out_size) *out_size = g_task_out_n;
    pthread_mutex_unlock(&g_mu);
    return r;
}

EXPORT int pym64_load_state(const unsigned char *buf, size_t size)
{
    int r;
    pthread_mutex_lock(&g_mu);
    if (!g_stopped) { pthread_mutex_unlock(&g_mu); return -100; }
    g_task_p0 = (void *)buf; g_task_n0 = size;
    r = post_task_locked(TASK_LOAD);
    if (r == 0)
        g_cnt.frames_since_load = 0;
    pthread_mutex_unlock(&g_mu);
    return r;
}

/* Read the screen through the video plugin's ReadScreen2 on the emulation
 * thread. dest == NULL only queries the size. */
EXPORT int pym64_read_screen(void *dest, int front, int *w, int *h)
{
    int r;
    pthread_mutex_lock(&g_mu);
    if (!g_stopped) { pthread_mutex_unlock(&g_mu); return -100; }
    g_task_p0 = dest; g_task_i0 = front;
    r = post_task_locked(TASK_READSCREEN);
    if (w) *w = g_task_w;
    if (h) *h = g_task_h;
    pthread_mutex_unlock(&g_mu);
    return r;
}

/* Run fn(arg) on the emulation thread while parked. */
EXPORT int pym64_call_on_emu_thread(void (*fn)(void *), void *arg)
{
    int r;
    pthread_mutex_lock(&g_mu);
    if (!g_stopped) { pthread_mutex_unlock(&g_mu); return -100; }
    g_task_fn = fn; g_task_p0 = arg;
    r = post_task_locked(TASK_CALL);
    pthread_mutex_unlock(&g_mu);
    return r;
}

EXPORT int pym64_is_stopped(void) { return g_stopped; }
EXPORT int pym64_is_ended(void) { return g_ended; }
EXPORT int pym64_hit_limit(void) { return g_hit_limit; }
EXPORT unsigned int pym64_stop_event(void) { return g_stop_event; }
EXPORT void pym64_get_counters(pym64_counters *out) { *out = g_cnt; }
EXPORT void pym64_set_counters(const pym64_counters *in) { g_cnt = *in; }

/* ---- input configuration ---- */

EXPORT void pym64_set_input(int port, uint32_t value)
{
    if (port >= 0 && port < 4) g_cur[port] = value;
}
EXPORT uint32_t pym64_get_input(int port) { return (port >= 0 && port < 4) ? g_cur[port] : 0; }
EXPORT uint32_t pym64_get_last_polled(int port) { return (port >= 0 && port < 4) ? g_last_polled[port] : 0; }

/* Queue of samples (n entries x 4 ports, uint32 each). Each poll of the first
 * present controller consumes one entry; afterwards the last entry is held.
 * The buffer must stay alive while queued (Python keeps a reference). */
EXPORT void pym64_set_queue(const uint32_t *entries, size_t n)
{
    g_queue = entries; g_queue_len = n; g_queue_pos = 0;
}
EXPORT size_t pym64_queue_remaining(void) { return g_queue_len - g_queue_pos; }

EXPORT void pym64_set_poll_callback(void *cb)
{
    g_poll_cb = (uint32_t (*)(int, uint64_t, uint32_t))cb;
}

EXPORT void pym64_set_present(int port, int present, int pak)
{
    if (port < 0 || port >= 4) return;
    g_present[port] = present;
    g_pak[port] = pak;
    if (g_controls) {
        g_controls[port].Present = present;
        g_controls[port].Plugin = pak;
    }
}

EXPORT void pym64_set_recording(int on) { g_recording = on; }
EXPORT void pym64_clear_recording(void) { g_rec_len = 0; }
EXPORT size_t pym64_recording_length(void) { return g_rec_len; }
EXPORT const uint32_t *pym64_recording_data(void) { return g_rec; }

static int first_present(void)
{
    int i;
    for (i = 0; i < 4; ++i) if (g_present[i]) return i;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Mupen64Plus input plugin API                                        */
/* ------------------------------------------------------------------ */

EXPORT m64p_error CALL PluginStartup(m64p_dynlib_handle core, void *ctx, void (*debug)(void *, int, const char *))
{
    (void)core; (void)ctx; (void)debug;
    return M64ERR_SUCCESS;
}

EXPORT m64p_error CALL PluginShutdown(void) { return M64ERR_SUCCESS; }

EXPORT m64p_error CALL PluginGetVersion(m64p_plugin_type *type, int *version, int *api, const char **name, int *caps)
{
    if (type) *type = M64PLUGIN_INPUT;
    if (version) *version = PLUGIN_VERSION;
    if (api) *api = INPUT_API_VERSION;
    if (name) *name = "pym64 programmatic input";
    if (caps) *caps = 0;
    return M64ERR_SUCCESS;
}

EXPORT void CALL InitiateControllers(CONTROL_INFO info)
{
    int i;
    g_controls = info.Controls;
    for (i = 0; i < 4; ++i) {
        g_controls[i].Present = g_present[i];
        g_controls[i].RawData = 0;
        g_controls[i].Plugin = g_pak[i];
        g_controls[i].Type = CONT_TYPE_STANDARD;
    }
}

EXPORT void CALL GetKeys(int port, BUTTONS *keys)
{
    uint32_t v;
    if (port < 0 || port >= 4 || !g_present[port]) { keys->Value = 0; return; }
    if (port == first_present()) {
        if (g_queue && g_queue_pos < g_queue_len) {
            const uint32_t *e = g_queue + 4 * g_queue_pos;
            memcpy(g_cur, e, sizeof(g_cur));
            g_queue_pos++;
        }
        if (g_poll_cb)
            g_cur[port] = g_poll_cb(port, g_cnt.polls, g_cur[port]);
        g_cnt.polls++;
        g_cnt.polls_this_vi++;
        if (g_recording) {
            if (g_rec_len == g_rec_cap) {
                size_t nc = g_rec_cap ? g_rec_cap * 2 : 4096;
                uint32_t *nr = (uint32_t *)realloc(g_rec, nc * 4 * sizeof(uint32_t));
                if (nr) { g_rec = nr; g_rec_cap = nc; }
            }
            if (g_rec_len < g_rec_cap) {
                memcpy(g_rec + 4 * g_rec_len, g_cur, sizeof(g_cur));
                g_rec_len++;
            }
        }
    } else if (g_poll_cb) {
        g_cur[port] = g_poll_cb(port, g_cnt.polls ? g_cnt.polls - 1 : 0, g_cur[port]);
    }
    v = g_cur[port];
    g_last_polled[port] = v;
    keys->Value = v;
}

EXPORT void CALL ControllerCommand(int control, unsigned char *command) { (void)control; (void)command; }
EXPORT void CALL ReadController(int control, unsigned char *command) { (void)control; (void)command; }
EXPORT int CALL RomOpen(void) { return 1; }
EXPORT void CALL RomClosed(void) {}
EXPORT void CALL SDL_KeyDown(int keymod, int keysym) { (void)keymod; (void)keysym; }
EXPORT void CALL SDL_KeyUp(int keymod, int keysym) { (void)keymod; (void)keysym; }
