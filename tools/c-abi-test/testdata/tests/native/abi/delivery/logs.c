// Queued log handlers. Every case changes the process-global handler, so each
// runs inside restoring_log_state().

#include <string.h>

#include "support/delivery.h"
#include "support/test_support.h"

static void restore_log_defaults(void) {
  (void)mln_log_set_callback(NULL, NULL);
  (void)mln_log_set_async_severity_mask(MLN_LOG_SEVERITY_FLAG_DEFAULT, NULL);
}

static void restoring_log_state(void (*body)(void)) {
  if (TEST_PROTECT()) {
    body();
  }
  restore_log_defaults();
}

#define LOG_STATE_CASE(name)                                   \
  static void name##_body(void);                               \
  static void name(void) { restoring_log_state(name##_body); } \
  static void name##_body(void)

static const char discarded_failure[] = "discarded command failed";

static bool is_discarded_failure(const char* message) {
  return strstr(message, discarded_failure) != NULL;
}

// Fails a command that has no completion, which logs one warning record,
// synchronously when the async mask leaves warnings synchronous.
static void log_one_warning(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  MLN_TEST_OK(
    mln_map_remove_style_layer(map, MLN_BUFFER_LITERAL("missing"), NULL, NULL)
  );
  MLN_TEST_OK(mln_test_map_fence(map));
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

enum { max_seen = 64 };

// What the queue ran: this case's warning records and every release, copied
// during each call. Dispatch runs on the case's thread.
typedef struct seen_calls {
  size_t count;
  bool unterminated;
  char kinds[max_seen];
  void* user_data[max_seen];
  mln_log_severity severities[max_seen];
  mln_log_event events[max_seen];
  int64_t codes[max_seen];
  char messages[max_seen][96];
} seen_calls;

static seen_calls seen;

static void record_log(
  void* user_data, mln_log_severity severity, mln_log_event event, int64_t code,
  mln_buffer_view message
) {
  if (!mln_test_lent_text_is_terminated(message)) seen.unterminated = true;
  if (!is_discarded_failure(message.data) || seen.count == max_seen) return;
  const size_t slot = seen.count++;
  seen.kinds[slot] = 'l';
  seen.user_data[slot] = user_data;
  seen.severities[slot] = severity;
  seen.events[slot] = event;
  seen.codes[slot] = code;
  strncpy(seen.messages[slot], message.data, sizeof(seen.messages[slot]) - 1);
}

static void record_log_release(void* user_data) {
  if (seen.count == max_seen) return;
  const size_t slot = seen.count++;
  seen.kinds[slot] = 'r';
  seen.user_data[slot] = user_data;
}

static mln_log_handler queue_handler(mln_delivery_queue queue, void* tag) {
  return (mln_log_handler){
    .size = sizeof(mln_log_handler),
    .callback = record_log,
    .user_data = tag,
    .release_user_data = record_log_release,
    .queue = queue,
  };
}

static void dispatch_all(mln_delivery_queue queue) {
  memset(&seen, 0, sizeof(seen));
  MLN_TEST_OK(mln_delivery_queue_dispatch(queue, NULL));
  TEST_ASSERT_FALSE(seen.unterminated);
}

LOG_STATE_CASE(a_queue_handler_copies_each_record) {
  MLN_TEST_OK(
    mln_log_set_async_severity_mask(MLN_LOG_SEVERITY_FLAG_ERROR, NULL)
  );
  static mln_test_delivery_queue queue;
  mln_test_delivery_queue_create(&queue);
  int tag = 0;
  const mln_log_handler handler = queue_handler(queue.handle, &tag);
  MLN_TEST_OK(mln_log_set_callback(&handler, NULL));

  log_one_warning();
  // The queue wakes inline on the logging thread, before the fence after the
  // failed command completes.
  TEST_ASSERT_GREATER_THAN_INT(0, atomic_load(&queue.wakes));
  MLN_TEST_OK(mln_log_set_callback(NULL, NULL));
  log_one_warning();

  dispatch_all(queue.handle);
  TEST_ASSERT_EQUAL_size_t(2, seen.count);
  TEST_ASSERT_EQUAL_CHAR('l', seen.kinds[0]);
  TEST_ASSERT_EQUAL_PTR(&tag, seen.user_data[0]);
  TEST_ASSERT_EQUAL_UINT32(MLN_LOG_SEVERITY_WARNING, seen.severities[0]);
  TEST_ASSERT_EQUAL_UINT32(MLN_LOG_EVENT_GENERAL, seen.events[0]);
  TEST_ASSERT_NOT_NULL(strstr(seen.messages[0], discarded_failure));
  TEST_ASSERT_EQUAL_CHAR('r', seen.kinds[1]);
  TEST_ASSERT_EQUAL_PTR(&tag, seen.user_data[1]);
  mln_test_delivery_queue_release(&queue);
}

LOG_STATE_CASE(replace_and_clear_release_a_queue_handler_once) {
  static mln_test_delivery_queue queue;
  mln_test_delivery_queue_create(&queue);
  int first = 0;
  int second = 0;
  const mln_log_handler first_handler = queue_handler(queue.handle, &first);
  MLN_TEST_OK(mln_log_set_callback(&first_handler, NULL));
  const mln_log_handler second_handler = queue_handler(queue.handle, &second);
  MLN_TEST_OK(mln_log_set_callback(&second_handler, NULL));
  MLN_TEST_OK(mln_log_set_callback(NULL, NULL));
  MLN_TEST_OK(mln_log_set_callback(NULL, NULL));

  dispatch_all(queue.handle);
  TEST_ASSERT_EQUAL_size_t(2, seen.count);
  TEST_ASSERT_EQUAL_CHAR('r', seen.kinds[0]);
  TEST_ASSERT_EQUAL_PTR(&first, seen.user_data[0]);
  TEST_ASSERT_EQUAL_CHAR('r', seen.kinds[1]);
  TEST_ASSERT_EQUAL_PTR(&second, seen.user_data[1]);
  mln_test_delivery_queue_release(&queue);
}

LOG_STATE_CASE(a_queue_handler_rejects_an_invalid_shape) {
  static mln_test_delivery_queue queue;
  mln_test_delivery_queue_create(&queue);
  int tag = 0;

  // A queue does not stand in for the callback.
  mln_log_handler handler = queue_handler(queue.handle, &tag);
  handler.callback = NULL;
  MLN_TEST_INVALID(mln_log_set_callback(&handler, NULL));
  handler.release_user_data = NULL;
  MLN_TEST_INVALID(mln_log_set_callback(&handler, NULL));

  mln_test_delivery_queue_release(&queue);
  handler = queue_handler(queue.handle, &tag);
  MLN_TEST_INVALID_STATE(mln_log_set_callback(&handler, NULL));
}

LOG_STATE_CASE(a_log_handler_keeps_its_data_after_queue_disposal_until_cleared) {
  MLN_TEST_OK(mln_log_set_async_severity_mask(0, NULL));
  static mln_test_delivery_queue queue;
  mln_test_delivery_queue_create_abandoning(
    &queue, mln_test_delivery_count_abandoned
  );
  static atomic_int abandoned;
  atomic_store(&abandoned, 0);
  const mln_log_handler handler = queue_handler(queue.handle, &abandoned);
  MLN_TEST_OK(mln_log_set_callback(&handler, NULL));
  mln_test_delivery_queue_release(&queue);

  log_one_warning();
  TEST_ASSERT_EQUAL_INT(0, atomic_load(&queue.wakes));
  TEST_ASSERT_EQUAL_INT(0, atomic_load(&abandoned));
  MLN_TEST_OK(mln_log_set_callback(NULL, NULL));
  TEST_ASSERT_TRUE(mln_test_wait_for_count(&abandoned, 1));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&abandoned));
}

// What a dispatched log handler saw. It runs on the dispatching thread, so
// plain fields suffice; a record that reaches another thread counts there.
typedef struct dispatched_log {
  atomic_int off_thread;
  size_t records;
  size_t refused_calls;
  size_t releases;
  size_t records_at_release;
} dispatched_log;

static MLN_TEST_THREAD_LOCAL bool dispatching_logs;

// Calls a status-returning function, which a log callback on a native thread
// may not.
static void record_dispatched_log(
  void* user_data, mln_log_severity severity, mln_log_event event, int64_t code,
  mln_buffer_view message
) {
  (void)severity;
  (void)event;
  (void)code;
  dispatched_log* log = user_data;
  if (!dispatching_logs) {
    atomic_fetch_add(&log->off_thread, 1);
    return;
  }
  if (!is_discarded_failure(message.data)) return;
  log->records += 1;
  if (
    mln_log_set_async_severity_mask(MLN_LOG_SEVERITY_FLAG_ERROR, NULL) !=
    MLN_STATUS_OK
  ) {
    log->refused_calls += 1;
  }
}

static void release_dispatched_log(void* user_data) {
  dispatched_log* log = user_data;
  if (!dispatching_logs) {
    atomic_fetch_add(&log->off_thread, 1);
    return;
  }
  log->releases += 1;
  log->records_at_release = log->records;
}

LOG_STATE_CASE(a_dispatched_handler_may_call_the_c_api) {
  MLN_TEST_OK(
    mln_log_set_async_severity_mask(MLN_LOG_SEVERITY_FLAG_ERROR, NULL)
  );
  dispatching_logs = true;
  static mln_test_delivery_queue queue;
  mln_test_delivery_queue_create(&queue);
  static dispatched_log log;
  memset(&log, 0, sizeof(log));
  mln_log_handler handler = queue_handler(queue.handle, &log);
  handler.callback = record_dispatched_log;
  handler.release_user_data = release_dispatched_log;
  MLN_TEST_OK(mln_log_set_callback(&handler, NULL));

  log_one_warning();
  MLN_TEST_OK(mln_log_set_callback(NULL, NULL));
  TEST_ASSERT_EQUAL_size_t(0, log.records);
  TEST_ASSERT_EQUAL_size_t(0, log.releases);
  MLN_TEST_OK(mln_delivery_queue_dispatch(queue.handle, NULL));
  TEST_ASSERT_EQUAL_size_t(1, log.records);
  TEST_ASSERT_EQUAL_size_t(0, log.refused_calls);
  TEST_ASSERT_EQUAL_size_t(1, log.releases);
  TEST_ASSERT_EQUAL_size_t(1, log.records_at_release);
  TEST_ASSERT_EQUAL_INT(0, atomic_load(&log.off_thread));
  mln_test_delivery_queue_release(&queue);
}

MLN_TEST_GROUP {
  RUN_TEST(a_queue_handler_copies_each_record);
  RUN_TEST(replace_and_clear_release_a_queue_handler_once);
  RUN_TEST(a_queue_handler_rejects_an_invalid_shape);
  RUN_TEST(a_log_handler_keeps_its_data_after_queue_disposal_until_cleared);
  RUN_TEST(a_dispatched_handler_may_call_the_c_api);
}
