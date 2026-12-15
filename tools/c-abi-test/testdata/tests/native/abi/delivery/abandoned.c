// A queue's release_abandoned_user_data callback.

#include "support/delivery.h"
#include "support/resources.h"
#include "support/test_support.h"

static void record_transform(
  void* user_data, mln_resource_kind kind, mln_buffer_view url,
  mln_resource_transform_request request
) {
  (void)kind;
  (void)url;
  (void)request;
  mln_test_record_call('t', user_data, MLN_STATUS_OK, 0);
}

static void record_request(
  void* user_data, const mln_resource_request_info* request,
  mln_resource_request handle
) {
  (void)request;
  (void)handle;
  mln_test_record_call('p', user_data, MLN_STATUS_OK, 0);
}

static void record_events(void* user_data, const mln_event_batch_view* events) {
  (void)events;
  mln_test_record_call('e', user_data, MLN_STATUS_OK, 0);
}

static mln_resource_transform queued_transform(
  mln_delivery_queue queue, void* user_data
) {
  return (mln_resource_transform){
    .size = sizeof(mln_resource_transform),
    .callback = record_transform,
    .user_data = user_data,
    .release_user_data = mln_test_record_release,
    .queue = queue,
  };
}

typedef struct release_wait {
  mln_delivery_queue queue;
  void* user_data;
  mln_status failure;
} release_wait;

static bool dispatched_release(void* context) {
  release_wait* wait = context;
  const mln_status status = mln_delivery_queue_dispatch(wait->queue, NULL);
  if (status != MLN_STATUS_OK) {
    wait->failure = status;
    return true;
  }
  return mln_test_count_calls('r', wait->user_data) != 0;
}

static void dispatch_until_released(mln_delivery_queue queue, void* user_data) {
  release_wait wait = {
    .queue = queue, .user_data = user_data, .failure = MLN_STATUS_OK
  };
  TEST_ASSERT_TRUE(mln_test_await(
    dispatched_release, &wait, mln_test_deadline_default(), "a release"
  ));
  MLN_TEST_OK(wait.failure);
}

static void release_reports_each_abandoned_user_data_once(void) {
  mln_test_calls_reset();
  atomic_int live = 0, retired = 0, queued_release = 0;
  atomic_int delivered = 0, pending = 0, unreleased = 0;
  mln_test_delivery_queue queue;
  mln_test_delivery_queue_create_abandoning(
    &queue, mln_test_delivery_count_abandoned
  );
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  const mln_resource_transform first = queued_transform(queue.handle, &retired);
  MLN_TEST_OK(mln_test_set_resource_transform(runtime, &first));
  MLN_TEST_OK(mln_test_set_resource_transform(runtime, NULL));
  dispatch_until_released(queue.handle, &retired);

  // The queue is empty, so the request's push wakes it.
  const int wakes = atomic_load(&queue.wakes);
  const mln_resource_provider provider = {
    .size = sizeof(provider),
    .callback = record_request,
    .user_data = &live,
    .release_user_data = mln_test_record_release,
    .queue = queue.handle,
  };
  MLN_TEST_OK(mln_test_set_resource_provider(runtime, &provider));
  MLN_TEST_OK(mln_test_map_set_style_url(map, "custom://abandoned.json"));
  TEST_ASSERT_TRUE(mln_test_wait_for_count(&queue.wakes, wakes + 1));

  const mln_resource_transform second =
    queued_transform(queue.handle, &queued_release);
  MLN_TEST_OK(mln_test_set_resource_transform(runtime, &second));
  MLN_TEST_OK(mln_test_set_resource_transform(runtime, NULL));

  const mln_completion completion =
    mln_test_queue_completion(queue.handle, &delivered);
  MLN_TEST_OK(mln_map_cancel_camera_transitions(map, NULL, &completion, NULL));
  MLN_TEST_OK(mln_test_map_fence(map));

  const mln_runtime_event_handler handler = {
    .size = sizeof(handler),
    .callback = record_events,
    .user_data = &unreleased,
    .queue = queue.handle,
  };
  MLN_TEST_OK(mln_runtime_set_event_handler(runtime, &handler, NULL, NULL));

  // The parked worker holds the queued completion behind the gate.
  mln_map parking = mln_test_create_map(runtime);
  mln_test_gate gate;
  mln_test_gate_init(&gate);
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_park_map_worker(parking, &gate), "the runtime worker never parked"
  );
  const mln_completion in_flight =
    mln_test_queue_completion(queue.handle, &pending);
  MLN_TEST_OK(mln_map_get_style_url(parking, &in_flight, NULL));

  const size_t before = mln_test_calls.count;
  mln_test_delivery_queue_release(&queue);
  const int while_parked = atomic_load(&pending);
  mln_test_gate_release(&gate);
  TEST_ASSERT_EQUAL_INT(0, while_parked);
  MLN_TEST_OK(mln_test_map_fence(parking));
  MLN_TEST_OK(mln_test_set_resource_provider(runtime, NULL));
  MLN_TEST_OK(mln_runtime_set_event_handler(runtime, NULL, NULL, NULL));
  mln_test_destroy_map(parking);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);

  TEST_ASSERT_TRUE(mln_test_wait_for_count(&live, 1));
  TEST_ASSERT_TRUE(mln_test_wait_for_count(&pending, 1));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&live));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&queued_release));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&delivered));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&pending));
  TEST_ASSERT_EQUAL_INT(0, atomic_load(&retired));
  TEST_ASSERT_EQUAL_INT(0, atomic_load(&unreleased));
  TEST_ASSERT_EQUAL_size_t(before, mln_test_calls.count);
  TEST_ASSERT_EQUAL_size_t(1, mln_test_count_calls('r', &retired));
}

static void record_abandoned(void* user_data) {
  mln_test_record_call('a', user_data, MLN_STATUS_OK, 0);
}

typedef struct releasing_call {
  mln_delivery_queue queue;
} releasing_call;

static void release_the_queue(
  void* user_data, const mln_completion_result* result
) {
  mln_test_record_completion(user_data, result);
  releasing_call* call = user_data;
  mln_handle_dispose(call->queue, NULL);
}

static void a_release_inside_dispatch_reports_the_calls_after_it(void) {
  mln_test_calls_reset();
  static releasing_call first;
  static char second;
  mln_test_delivery_queue queue;
  mln_test_delivery_queue_create_abandoning(&queue, record_abandoned);
  first.queue = queue.handle;
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  const mln_completion releasing = {
    .size = sizeof(mln_completion),
    .callback = release_the_queue,
    .user_data = &first,
    .release_user_data = mln_test_record_release,
    .queue = queue.handle,
  };
  const mln_completion later = {
    .size = sizeof(mln_completion),
    .callback = mln_test_record_completion,
    .user_data = &second,
    .release_user_data = mln_test_record_release,
    .queue = queue.handle,
  };
  MLN_TEST_OK(mln_map_cancel_camera_transitions(map, NULL, &releasing, NULL));
  MLN_TEST_OK(mln_map_cancel_camera_transitions(map, NULL, &later, NULL));
  MLN_TEST_OK(mln_test_map_fence(map));

  MLN_TEST_OK(mln_delivery_queue_dispatch(queue.handle, NULL));
  TEST_ASSERT_TRUE(mln_test_wait_for_count(&queue.wake_releases, 1));
  TEST_ASSERT_EQUAL_size_t(3, mln_test_calls.count);
  TEST_ASSERT_EQUAL_CHAR('c', mln_test_call_at(0)->kind);
  TEST_ASSERT_EQUAL_size_t(1, mln_test_count_calls('a', &second));
  TEST_ASSERT_EQUAL_size_t(1, mln_test_count_calls('r', &first));
  TEST_ASSERT_EQUAL_size_t(0, mln_test_count_calls('a', &first));

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(release_reports_each_abandoned_user_data_once);
  RUN_TEST(a_release_inside_dispatch_reports_the_calls_after_it);
}
