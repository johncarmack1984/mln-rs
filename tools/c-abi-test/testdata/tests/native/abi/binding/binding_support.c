// Binding support: Dart wakes and owner tokens. A Dart wake posts through the
// post_cobject function the host passes, so a fake of Dart's
// NativeApi.postCObject records the messages without a Dart VM. A message is
// an integer in the Dart_CObject layout of native API version 2.

#include "maplibre_native_c/binding_support.h"

#include "support/delivery.h"
#include "support/frames.h"
#include "support/host_graphics.h"
#include "support/test_support.h"

// The Dart_CObject integer type that a wake posts.
enum { dart_int64 = 3 };

typedef struct dart_cobject {
  int32_t type;
  union {
    int64_t as_int64;
  } value;
} dart_cobject;

typedef struct posted_message {
  int64_t port;
  int32_t type;
  int64_t integer;
} posted_message;

enum { posted_capacity = 16 };

static posted_message posted[posted_capacity];
static atomic_size_t posted_count;
// What the fake reports: true delivers, false stands for a closed port.
static atomic_bool delivers;

static bool fake_post_cobject(int64_t port, dart_cobject* message) {
  const size_t slot = atomic_fetch_add(&posted_count, 1);
  if (slot < posted_capacity) {
    posted[slot] = (posted_message){
      .port = port,
      .type = message->type,
      .integer = message->value.as_int64,
    };
  }
  return atomic_load(&delivers);
}

static void* fake_post_address(void) {
  bool (*function)(int64_t, dart_cobject*) = fake_post_cobject;
  void* address = NULL;
  memcpy(&address, &function, sizeof(address));
  return address;
}

static void reset_posts(bool deliver) {
  memset(posted, 0, sizeof(posted));
  atomic_store(&posted_count, 0);
  atomic_store(&delivers, deliver);
}

static void assert_integer_message(
  size_t slot, int64_t port, int64_t expected
) {
  const posted_message* message = &posted[slot];
  TEST_ASSERT_EQUAL_INT64(port, message->port);
  TEST_ASSERT_EQUAL_INT32(dart_int64, message->type);
  TEST_ASSERT_EQUAL_INT64(expected, message->integer);
}

static void dart_wakes_post_zero_per_wake_and_one_on_release(void) {
  mln_wake wake = {0};
  MLN_TEST_INVALID(mln_binding_dart_wake_create(NULL, 17, &wake, NULL));
  MLN_TEST_INVALID(
    mln_binding_dart_wake_create(fake_post_address(), 0, &wake, NULL)
  );
  for (int open = 1; open >= 0; open -= 1) {
    reset_posts(open == 1);
    MLN_TEST_OK(
      mln_binding_dart_wake_create(fake_post_address(), 17, &wake, NULL)
    );
    wake.callback(wake.user_data);
    wake.callback(wake.user_data);
    wake.release_user_data(wake.user_data);
    TEST_ASSERT_EQUAL_size_t(3, atomic_load(&posted_count));
    assert_integer_message(0, 17, 0);
    assert_integer_message(1, 17, 0);
    assert_integer_message(2, 17, 1);
  }
}

// Creates a map that the handle fixtures do not record, for a case that hands
// it to an owner token.
static mln_map create_untracked_map(mln_runtime runtime) {
  mln_test_completion completion = mln_test_completion_default(0);
  const mln_map_create_options options = mln_test_map_options();
  mln_map map = MLN_HANDLE_NULL;
  MLN_TEST_OK(mln_runtime_create_map(
    runtime, &options, &map, &completion.descriptor, NULL
  ));
  MLN_TEST_OK(mln_test_completion_settle(&completion));
  TEST_ASSERT_NOT_EQUAL_UINT64(MLN_HANDLE_NULL, map);
  return map;
}

static void an_owner_token_disposes_its_owner_only_when_finalized(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map released = create_untracked_map(runtime);
  mln_map finalized = create_untracked_map(runtime);

  void* token = mln_binding_owner_token_create(released);
  TEST_ASSERT_NOT_NULL(token);
  mln_binding_owner_token_destroy(token);
  TEST_ASSERT_TRUE(mln_test_map_is_live(released));
  mln_test_destroy_map(released);

  token = mln_binding_owner_token_create(finalized);
  TEST_ASSERT_NOT_NULL(token);
  mln_binding_owner_finalize(token);
  TEST_ASSERT_FALSE(mln_test_map_is_live(finalized));

  mln_test_delivery_queue queue;
  mln_test_delivery_queue_create(&queue);
  token = mln_binding_owner_token_create(queue.handle);
  TEST_ASSERT_NOT_NULL(token);
  mln_binding_owner_finalize(token);
  TEST_ASSERT_TRUE(mln_test_wait_for_count(&queue.wake_releases, 1));
  MLN_TEST_INVALID_STATE(mln_delivery_queue_dispatch(queue.handle, NULL));
  mln_test_destroy_runtime(runtime);
}

static void a_failed_finalization_does_not_crash(void) {
  // A value that the library never issued is no handle, so disposing of it
  // fails cleanly without crashing.
  const uint64_t not_a_handle = UINT64_C(0xFF00000000000001);
  void* token = mln_binding_owner_token_create(not_a_handle);
  TEST_ASSERT_NOT_NULL(token);
  mln_binding_owner_finalize(token);
}

static void an_acquired_frame_token_discards_before_or_after_its_map(void) {
  for (int map_first = 0; map_first <= 1; map_first += 1) {
    mln_runtime runtime = mln_test_create_runtime();
    mln_map map =
      map_first ? create_untracked_map(runtime) : mln_test_create_map(runtime);
    mln_test_render_prepare_map(map);
    mln_test_render_fixture fixture = {0};
    TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));

    mln_test_render_demand_forced(&fixture, 1);
    mln_render_frame_batch batch = mln_test_render_wait_for_results(&fixture);
    mln_handle_dispose(batch, NULL);

    mln_acquired_frame frame = MLN_HANDLE_NULL;
    MLN_TEST_OK(mln_map_acquire_frame(fixture.map, &frame, NULL));
    TEST_ASSERT_NOT_EQUAL_UINT64(MLN_HANDLE_NULL, frame);

    void* frame_token = mln_binding_owner_token_create(frame);
    TEST_ASSERT_NOT_NULL(frame_token);

    if (map_first) {
      void* map_token = mln_binding_owner_token_create(fixture.map);
      TEST_ASSERT_NOT_NULL(map_token);
      mln_binding_owner_finalize(map_token);
    }
    mln_binding_owner_finalize(frame_token);

    mln_render_frame_result result = {.size = sizeof(mln_render_frame_result)};
    MLN_TEST_INVALID_STATE(
      mln_acquired_frame_get_result(frame, &result, NULL)
    );
    if (!map_first) {
      mln_render_snapshot snapshot = {.size = sizeof(mln_render_snapshot)};
      MLN_TEST_OK(mln_map_get_render_snapshot(fixture.map, &snapshot, NULL));
      TEST_ASSERT_EQUAL_UINT32(0, snapshot.acquired_frame_count);
    }

#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
    mln_test_render_fixture_keep_graphics_until_exit(&fixture);
#endif
    mln_test_render_fixture_destroy(&fixture);
    if (!map_first) {
      mln_test_destroy_map(map);
    }
    mln_test_destroy_runtime(runtime);
  }
}

MLN_TEST_GROUP {
  RUN_TEST(dart_wakes_post_zero_per_wake_and_one_on_release);
  RUN_TEST(an_owner_token_disposes_its_owner_only_when_finalized);
  RUN_TEST(a_failed_finalization_does_not_crash);
  RUN_TEST(an_acquired_frame_token_discards_before_or_after_its_map);
}
