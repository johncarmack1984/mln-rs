// A render session's driver and lifecycle.

#include <stdatomic.h>
#include <string.h>

#include "support/frames.h"
#include "support/resources.h"
#include "support/test_support.h"

#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
#include "support/host_graphics.h"
#endif

static mln_render_snapshot read_snapshot(mln_map map) {
  mln_render_snapshot snapshot = {
    .size = sizeof(mln_render_snapshot)
  };
  MLN_TEST_OK(mln_map_get_render_snapshot(map, &snapshot, NULL));
  return snapshot;
}

typedef struct foreign_driver_probe {
  mln_map map;
  atomic_bool done;
  mln_status status;
} foreign_driver_probe;

static void service_from_foreign_thread(void* argument) {
  foreign_driver_probe* probe = argument;

  probe->status = mln_map_service_driver_work(probe->map, NULL);
  mln_test_flag_set(&probe->done);
}

static void an_attached_session_holds_its_map(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));

  mln_render_capabilities capabilities = {
    .size = sizeof(mln_render_capabilities)
  };
  MLN_TEST_OK(
    mln_map_get_render_capabilities(fixture.map, &capabilities, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(fixture.driver, capabilities.driver);
  TEST_ASSERT_EQUAL_UINT32(2, capabilities.texture_ring_depth);
  TEST_ASSERT_BITS_HIGH(
    MLN_RENDER_CAPABILITY_FRAME_ACQUISITION, capabilities.flags
  );
  // A caller driver attaches only when the host services it, so the session
  // is still attaching after submission, and wakes the host for its driver
  // work before any service.
  const bool caller =
    fixture.driver == MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD;
  if (caller) {
    TEST_ASSERT_TRUE(fixture.observed_attaching);
    TEST_ASSERT_TRUE(fixture.observed_driver_ready);
  }
  mln_render_snapshot snapshot = read_snapshot(fixture.map);
  TEST_ASSERT_EQUAL_UINT32(MLN_RENDER_STATE_ATTACHED, snapshot.state);

  foreign_driver_probe probe = {.map = fixture.map};
  atomic_init(&probe.done, false);
  mln_test_thread* thread =
    mln_test_thread_start(service_from_foreign_thread, &probe);
  TEST_ASSERT_TRUE(mln_test_wait_until(runtime, &probe.done));
  mln_test_thread_join(thread);
  MLN_TEST_STATUS(
    caller ? MLN_STATUS_WRONG_THREAD : MLN_STATUS_INVALID_STATE, probe.status
  );

  mln_test_render_fixture second = {0};
  TEST_ASSERT_FALSE(mln_test_render_fixture_create_borrowed(map, &second));
  TEST_ASSERT_NOT_NULL(
    strstr(mln_test_last_error(), "map already has an attached render target")
  );
  mln_map_snapshot before_resize = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &before_resize, NULL));
  mln_test_completion resize = mln_test_completion_default(0);
  const mln_logical_extent extent = {
    .width = 32, .height = 48, .scale_factor = 1.0
  };
  MLN_TEST_STATUS(
    MLN_STATUS_UNSUPPORTED,
    mln_map_resize(map, extent, &resize.descriptor, MLN_TEST_DIAGNOSTIC)
  );
  mln_test_completion_reject(&resize);
  mln_test_completion_destroy(&resize);
  mln_map_snapshot after_resize = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &after_resize, NULL));
  TEST_ASSERT_EQUAL_UINT32(
    before_resize.view.extent.width, after_resize.view.extent.width
  );
  TEST_ASSERT_EQUAL_UINT32(
    before_resize.view.extent.height, after_resize.view.extent.height
  );
  MLN_TEST_OK(mln_test_map_request_repaint(map));

  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ATTACHED, read_snapshot(fixture.map).state
  );
  mln_test_render_demand_forced(&fixture, 1);
  mln_render_frame_batch batch = mln_test_render_wait_for_results(&fixture);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_RESULT_RENDERED,
    mln_test_render_batch_result(batch, 0).disposition
  );
  mln_handle_dispose(batch, NULL);

  mln_test_render_fixture_destroy(&fixture);
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &second));
  mln_test_render_fixture_destroy(&second);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void a_detached_session_frees_its_map_and_refuses_work(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  MLN_TEST_RENDER_AWAIT(
    MLN_STATUS_OK, &fixture,
    mln_map_detach_target(fixture.map, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_DETACHED, read_snapshot(fixture.map).state
  );

  const mln_completion discard = mln_test_discard_completion();
  const mln_frame_demand demand = {.size = sizeof(mln_frame_demand)};
  const mln_logical_extent extent = {
    .width = 32, .height = 32, .scale_factor = 1.0
  };
  mln_acquired_frame frame = MLN_HANDLE_NULL;
  mln_render_abandon_result abandoned = {
    .size = sizeof(mln_render_abandon_result)
  };
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_demand_frame(map, &demand, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_render_barrier(map, &discard, NULL)
  );
  // Resizing a map without an active target still updates the map directly.
  MLN_TEST_AWAIT_OK(mln_map_resize(map, extent, &completion.descriptor, NULL));
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_reduce_memory_use(map, &discard, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_clear_data(map, &discard, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_acquire_frame(map, &frame, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_read_texture(map, &discard, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_detach_target(map, &discard, NULL)
  );
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE, mln_map_abandon_target(map, false, &abandoned, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(MLN_RENDER_STATE_DETACHED, read_snapshot(map).state);

  mln_test_render_fixture_destroy(&fixture);

  // Detaching freed the map for another target.
  mln_test_render_fixture other = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &other));
  mln_test_render_fixture_destroy(&other);

  MLN_TEST_INVALID(
    mln_map_reduce_memory_use(MLN_HANDLE_NULL, &discard, NULL)
  );
  MLN_TEST_INVALID(mln_map_clear_data(MLN_HANDLE_NULL, &discard, NULL));
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// What the frame-result queue held when a maintenance command completed. The
// completion runs on the driver, between the work items around it.
typedef struct maintenance_probe {
  mln_map map;
  atomic_bool completed;
  mln_status status;
  bool drain_failed;
  size_t token_count;
  // How many results the queue had given when the command completed.
  size_t tokens_at_completion;
  uint64_t tokens[4];
} maintenance_probe;

static void drain_tokens(maintenance_probe* probe) {
  mln_render_frame_batch batch = MLN_HANDLE_NULL;
  const mln_status drained =
    mln_test_drain_frame_results(probe->map, &batch, NULL);
  if (drained != MLN_STATUS_OK) {
    probe->drain_failed = true;
    return;
  }
  if (batch == MLN_HANDLE_NULL) return;
  const mln_render_frame_batch_view view = mln_test_render_batch_view(batch);
  for (size_t index = 0; index < view.result_count; index += 1) {
    if (
      probe->token_count == sizeof(probe->tokens) / sizeof(probe->tokens[0])
    ) {
      probe->drain_failed = true;
      break;
    }
    const mln_render_frame_result* result = MLN_STRIDED_AT(
      mln_render_frame_result, view.results, view.result_size, index
    );
    probe->tokens[probe->token_count] = result->token;
    probe->token_count += 1;
  }
  mln_handle_dispose(batch, NULL);
}

static void maintenance_completed(
  void* user_data, const mln_completion_result* result
) {
  maintenance_probe* probe = user_data;
  probe->status = result->status;
  drain_tokens(probe);
  probe->tokens_at_completion = probe->token_count;
  mln_test_flag_set(&probe->completed);
}

static void maintenance_released(void* user_data) { (void)user_data; }

typedef struct probe_wait {
  const mln_test_render_fixture* fixture;
  maintenance_probe* probe;
} probe_wait;

// Holds once the command completed and the later demand's result arrived.
static bool maintenance_settled(void* context) {
  probe_wait* wait = context;
  if (!atomic_load(&wait->probe->completed)) {
    return false;
  }
  drain_tokens(wait->probe);
  return wait->probe->drain_failed || wait->probe->token_count >= 2;
}

// Holds once the command completed and one demand's result arrived.
static bool maintenance_settled_after_one(void* context) {
  probe_wait* wait = context;
  if (!atomic_load(&wait->probe->completed)) {
    return false;
  }
  drain_tokens(wait->probe);
  return wait->probe->drain_failed || wait->probe->token_count >= 1;
}

// Every maintenance command queues the same way, so one stands for them.
static void maintenance_commands_run_in_order_with_frames(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));

  maintenance_probe probe = {.map = fixture.map};
  atomic_init(&probe.completed, false);
  const mln_completion completion = {
    .size = sizeof(mln_completion),
    .callback = maintenance_completed,
    .user_data = &probe,
    .release_user_data = maintenance_released,
  };
  mln_test_render_demand_forced(&fixture, 1);
  MLN_TEST_OK(
    mln_map_reduce_memory_use(fixture.map, &completion, NULL)
  );
  mln_test_render_demand_forced(&fixture, 2);
  probe_wait wait = {.fixture = &fixture, .probe = &probe};
  MLN_TEST_OK(mln_test_render_step_until(
    &fixture, maintenance_settled, &wait, mln_test_deadline_default(),
    "a maintenance command between two frames"
  ));
  TEST_ASSERT_FALSE(probe.drain_failed);
  MLN_TEST_OK(probe.status);
  TEST_ASSERT_EQUAL_size_t(2, probe.token_count);
  TEST_ASSERT_EQUAL_UINT64(1, probe.tokens[0]);
  TEST_ASSERT_EQUAL_UINT64(2, probe.tokens[1]);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The runtime worker parks while the map has a command to apply, so the demand
// waits for it. The maintenance command behind the demand still runs after
// its frame.
static void maintenance_waits_behind_a_demand_for_map_commands(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  mln_test_render_until_idle(runtime, map, &fixture);

  mln_test_gate gate;
  mln_test_gate_init(&gate);
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_park_map_worker_in_query(map, &gate),
    "the runtime worker never parked"
  );
  // No transition has this ID, so cancelling it publishes no update.
  mln_test_completion cancelled = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_cancel_camera_transitions(
    map, &(const uint64_t){1}, &cancelled.descriptor, NULL
  ));
  maintenance_probe probe = {.map = fixture.map};
  atomic_init(&probe.completed, false);
  const mln_completion completion = {
    .size = sizeof(mln_completion),
    .callback = maintenance_completed,
    .user_data = &probe,
    .release_user_data = maintenance_released,
  };
  mln_test_render_demand_forced(&fixture, 1);
  MLN_TEST_OK(
    mln_map_reduce_memory_use(fixture.map, &completion, NULL)
  );
  // A caller-driven session would run the command during this service if the
  // demand didn't hold it.
  MLN_TEST_OK(mln_test_render_fixture_service(&fixture));
  TEST_ASSERT_FALSE(atomic_load(&probe.completed));

  mln_test_gate_release(&gate);
  MLN_TEST_OK(mln_test_completion_finish(&cancelled));
  mln_test_completion_destroy(&cancelled);
  probe_wait wait = {.fixture = &fixture, .probe = &probe};
  MLN_TEST_OK(mln_test_render_step_until(
    &fixture, maintenance_settled_after_one, &wait, mln_test_deadline_default(),
    "a maintenance command behind a demand"
  ));
  TEST_ASSERT_FALSE(probe.drain_failed);
  MLN_TEST_OK(probe.status);
  TEST_ASSERT_EQUAL_size_t(1, probe.tokens_at_completion);
  TEST_ASSERT_EQUAL_UINT64(1, probe.tokens[0]);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A session that has rendered nothing holds a backend and no renderer. Abandon
// destroys a Vulkan or Metal backend, and keeps an OpenGL or WebGPU one, which
// only its graphics thread may destroy.
static void abandon_completes_pending_work_and_invalidates_accessors(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));

  // A caller driver runs nothing until the case services it, so the command
  // is still queued at abandon. A core worker may already have run it, and
  // with no frame rendered yet it has no renderer to act on.
  mln_test_completion pending = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_reduce_memory_use(
    fixture.map, &pending.descriptor, NULL
  ));
  mln_render_abandon_result abandoned = {
    .size = sizeof(mln_render_abandon_result)
  };
  MLN_TEST_OK(mln_map_abandon_target(fixture.map, false, &abandoned, NULL));
#if defined(MLN_FFI_TEST_BACKEND_VULKAN) || defined(MLN_FFI_TEST_BACKEND_METAL)
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_ABANDON_DISPOSITION_CLEAN, abandoned.disposition
  );
  TEST_ASSERT_EQUAL_UINT32(0, abandoned.quarantined_resource_count);
#else
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED, abandoned.disposition
  );
  TEST_ASSERT_EQUAL_UINT32(1, abandoned.quarantined_resource_count);
#endif
  TEST_ASSERT_TRUE(mln_test_completion_poll(&pending));
  if (fixture.driver == MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD) {
    MLN_TEST_STATUS(
      MLN_STATUS_TARGET_LOST, mln_test_completion_status(&pending)
    );
  }
  mln_test_completion_destroy(&pending);

  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ABANDONED, read_snapshot(fixture.map).state
  );
  mln_acquired_frame frame = MLN_HANDLE_NULL;
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_STATE,
    mln_map_acquire_frame(fixture.map, &frame, NULL)
  );

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A host runtime's shutdown hook abandons a session without graphics calls,
// because the host's own shutdown may already have destroyed the device: it
// keeps the renderer and the backend of a session that rendered, even on a
// backend whose objects an abandon without keep_graphics would destroy.
static void abandon_keeping_graphics_keeps_every_graphics_object(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  mln_test_render_demand_forced(&fixture, 1);
  mln_handle_dispose(mln_test_render_wait_for_results(&fixture), NULL);

  mln_render_abandon_result abandoned = {
    .size = sizeof(mln_render_abandon_result)
  };
  MLN_TEST_OK(mln_map_abandon_target(fixture.map, true, &abandoned, NULL));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_ABANDON_DISPOSITION_QUARANTINED, abandoned.disposition
  );
  TEST_ASSERT_EQUAL_UINT32(2, abandoned.quarantined_resource_count);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ABANDONED, read_snapshot(fixture.map).state
  );

#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
  mln_test_render_fixture_keep_graphics_until_exit(&fixture);
#endif
  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// What abandon returned from inside the completion of a command that the
// driver runs.
typedef struct reentrant_abandon_probe {
  mln_map map;
  atomic_bool completed;
  mln_status completion_status;
  mln_status abandon_status;
} reentrant_abandon_probe;

static void abandon_from_completion(
  void* user_data, const mln_completion_result* result
) {
  reentrant_abandon_probe* probe = user_data;
  probe->completion_status = result->status;
  mln_render_abandon_result abandoned = {
    .size = sizeof(mln_render_abandon_result)
  };
  probe->abandon_status = mln_map_abandon_target(probe->map, false, &abandoned, NULL);
  mln_test_flag_set(&probe->completed);
}

static bool reentrant_abandon_settled(void* context) {
  const reentrant_abandon_probe* probe = context;
  return atomic_load(&probe->completed);
}

typedef mln_status (*maintenance_submit)(
  mln_map map, const mln_completion* completion, mln_diagnostic* out_diagnostic
);

typedef struct maintenance_case {
  const char* label;
  maintenance_submit submit;
} maintenance_case;

static const maintenance_case driver_run_commands[] = {
  {"barrier", mln_map_render_barrier},
  {"reduce memory use", mln_map_reduce_memory_use},
};

// A completion that the driver delivers runs inside the session's driver
// call, on the core worker or on the thread servicing a caller driver, so
// abandon from there cannot wait for the call to end.
static void abandon_from_a_driver_completion_is_busy(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  // A rendered frame gives the maintenance command a renderer to act on.
  mln_test_render_demand_forced(&fixture, 1);
  mln_handle_dispose(mln_test_render_wait_for_results(&fixture), NULL);

  for (size_t row = 0;
       row < sizeof(driver_run_commands) / sizeof(driver_run_commands[0]);
       row += 1) {
    const maintenance_case* command = &driver_run_commands[row];
    reentrant_abandon_probe probe = {.map = fixture.map};
    atomic_init(&probe.completed, false);
    const mln_completion completion = {
      .size = sizeof(mln_completion),
      .callback = abandon_from_completion,
      .user_data = &probe,
      .release_user_data = maintenance_released,
    };
    MLN_TEST_OK_MESSAGE(
      command->submit(fixture.map, &completion, NULL), command->label
    );
    MLN_TEST_OK_MESSAGE(
      mln_test_render_step_until(
        &fixture, reentrant_abandon_settled, &probe,
        mln_test_deadline_default(), "a command whose completion abandons"
      ),
      command->label
    );
    MLN_TEST_OK_MESSAGE(probe.completion_status, command->label);
    TEST_ASSERT_EQUAL_INT_MESSAGE(
      MLN_STATUS_BUSY, probe.abandon_status, command->label
    );
    TEST_ASSERT_EQUAL_UINT32_MESSAGE(
      MLN_RENDER_STATE_ATTACHED, read_snapshot(fixture.map).state,
      command->label
    );
  }

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// What abandon returned from inside an attach completion, which can run
// before the attach call returns the session's handle.
typedef struct attach_abandon_probe {
  atomic_bool published;
  mln_map map;
  atomic_bool completed;
  bool saw_session;
  mln_status completion_status;
  mln_status abandon_status;
} attach_abandon_probe;

static void abandon_once_attach_returns(
  void* user_data, const mln_completion_result* result
) {
  attach_abandon_probe* probe = user_data;
  probe->completion_status = result->status;
  // The driver delivers the attach, so waiting here holds only the driver
  // until the case publishes the handle. A delivery on the attaching thread,
  // inside the attach call, would wait out the deadline.
  probe->saw_session = mln_test_wait_for_flag(&probe->published);
  if (probe->saw_session) {
    mln_render_abandon_result abandoned = {
      .size = sizeof(mln_render_abandon_result)
    };
    probe->abandon_status =
      mln_map_abandon_target(probe->map, false, &abandoned, NULL);
  }
  mln_test_flag_set(&probe->completed);
}

static bool attach_abandon_settled(void* context) {
  const attach_abandon_probe* probe = context;
  return atomic_load(&probe->completed);
}

// The driver delivers an attach completion inside its driver call, so abandon
// from it is busy and the session stays attached.
static void abandon_from_an_attach_completion_is_busy(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  attach_abandon_probe probe = {.abandon_status = MLN_STATUS_INVALID_STATE};
  atomic_init(&probe.published, false);
  atomic_init(&probe.completed, false);
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  options.frame_wake = mln_test_pulse_wake();
  options.driver_work_wake = mln_test_pulse_wake();
  const mln_completion completion = {
    .size = sizeof(mln_completion),
    .callback = abandon_once_attach_returns,
    .user_data = &probe,
    .release_user_data = maintenance_released,
  };
  mln_test_render_fixture fixture = {0};
  MLN_TEST_OK(
    mln_test_render_fixture_start_attach(map, &options, &completion, &fixture)
  );
  probe.map = fixture.map;
  mln_test_flag_set(&probe.published);

  MLN_TEST_OK(mln_test_render_step_until(
    &fixture, attach_abandon_settled, &probe, mln_test_deadline_default(),
    "an attach that abandons"
  ));
  TEST_ASSERT_TRUE_MESSAGE(
    probe.saw_session, "the attach completed inside the attach call"
  );
  MLN_TEST_OK(probe.completion_status);
  MLN_TEST_STATUS(MLN_STATUS_BUSY, probe.abandon_status);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ATTACHED, read_snapshot(fixture.map).state
  );

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// What the frame results held when an attach completed.
typedef struct attach_demand_probe {
  atomic_bool published;
  maintenance_probe results;
} attach_demand_probe;

static void drain_once_attach_returns(
  void* user_data, const mln_completion_result* result
) {
  attach_demand_probe* probe = user_data;
  probe->results.status = result->status;
  // The driver delivers the attach, so waiting here holds the demand behind
  // it until the case publishes the handle.
  if (mln_test_wait_for_flag(&probe->published)) {
    drain_tokens(&probe->results);
  } else {
    probe->results.drain_failed = true;
  }
  mln_test_flag_set(&probe->results.completed);
}

static bool attach_completed(void* context) {
  const attach_demand_probe* probe = context;
  return atomic_load(&probe->results.completed);
}

// A caller driver attaches only when the case services it, so the demand
// reaches a session that is still attaching; a core worker may have attached
// first.
static void a_demand_made_while_attaching_renders_after_the_attach(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  attach_demand_probe probe = {0};
  atomic_init(&probe.published, false);
  atomic_init(&probe.results.completed, false);
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  options.frame_wake = mln_test_pulse_wake();
  options.driver_work_wake = mln_test_pulse_wake();
  const mln_completion completion = {
    .size = sizeof(mln_completion),
    .callback = drain_once_attach_returns,
    .user_data = &probe,
    .release_user_data = maintenance_released,
  };
  mln_test_render_fixture fixture = {0};
  MLN_TEST_OK(
    mln_test_render_fixture_start_attach(map, &options, &completion, &fixture)
  );
  if (fixture.driver == MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD) {
    TEST_ASSERT_EQUAL_UINT32(
      MLN_RENDER_STATE_ATTACHING, read_snapshot(fixture.map).state
    );
  }
  mln_test_render_demand_forced(&fixture, 1);
  probe.results.map = fixture.map;
  mln_test_flag_set(&probe.published);

  MLN_TEST_OK(mln_test_render_step_until(
    &fixture, attach_completed, &probe, mln_test_deadline_default(),
    "an attach with a demand behind it"
  ));
  MLN_TEST_OK(probe.results.status);
  TEST_ASSERT_FALSE(probe.results.drain_failed);
  TEST_ASSERT_EQUAL_size_t(0, probe.results.token_count);
  const mln_render_frame_batch batch =
    mln_test_render_wait_for_results(&fixture);
  const mln_render_frame_result result = mln_test_render_batch_result(batch, 0);
  mln_handle_dispose(batch, NULL);
  TEST_ASSERT_EQUAL_UINT64(1, result.token);
  TEST_ASSERT_EQUAL_UINT32(MLN_RENDER_RESULT_RENDERED, result.disposition);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void count_nothing(void* context) { (void)context; }

static void flag_release(void* context) { mln_test_flag_set(context); }

// A caller driver has not attached yet, because the case never serviced it; a
// core worker may have.
static void a_session_disposed_while_attaching_frees_the_map(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  atomic_bool released;
  atomic_init(&released, false);
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  options.frame_wake = (mln_wake){
    .callback = count_nothing,
    .user_data = &released,
    .release_user_data = flag_release,
  };
  mln_test_completion attach = mln_test_completion_default(0);
  mln_test_render_fixture fixture = {0};
  MLN_TEST_OK(mln_test_render_fixture_start_attach(
    map, &options, &attach.descriptor, &fixture
  ));
  mln_render_abandon_result abandoned = {
    .size = sizeof(mln_render_abandon_result)
  };
  MLN_TEST_OK(mln_map_abandon_target(fixture.map, false, &abandoned, NULL));

  TEST_ASSERT_TRUE(mln_test_completion_wait(&attach, -1));
  const mln_status attach_status = mln_test_completion_status(&attach);
  if (fixture.driver == MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD) {
    MLN_TEST_STATUS(MLN_STATUS_TARGET_LOST, attach_status);
  } else {
    TEST_ASSERT_TRUE(
      attach_status == MLN_STATUS_OK || attach_status == MLN_STATUS_TARGET_LOST
    );
  }
  mln_test_completion_destroy(&attach);
  TEST_ASSERT_TRUE(mln_test_wait_for_flag(&released));

  mln_test_render_fixture other = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &other));
  mln_test_render_fixture_destroy(&other);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The wake's release marks the point after which the map makes no graphics
// call for its target, so the host may destroy its device then.
static void a_disposed_attached_session_releases_its_wakes_before_the_device(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  atomic_bool released;
  atomic_init(&released, false);
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  options.frame_wake = (mln_wake){
    .callback = count_nothing,
    .user_data = &released,
    .release_user_data = flag_release,
  };
  mln_test_completion attach = mln_test_completion_default(0);
  mln_test_render_fixture fixture = {0};
  MLN_TEST_OK(mln_test_render_fixture_start_attach(
    map, &options, &attach.descriptor, &fixture
  ));
  MLN_TEST_OK(mln_test_render_fixture_finish_operation(&fixture, &attach));
  mln_test_completion_destroy(&attach);
  mln_test_render_demand_forced(&fixture, 1);
  mln_handle_dispose(mln_test_render_wait_for_results(&fixture), NULL);

  mln_test_completion queued = mln_test_completion_default(0);
  MLN_TEST_OK(
    mln_map_reduce_memory_use(fixture.map, &queued.descriptor, NULL)
  );
  MLN_TEST_OK(mln_test_map_detach_target(fixture.map));
  // A core worker may run the command before it sees the detach.
  const mln_status queued_status = mln_test_completion_settle(&queued);
  TEST_ASSERT_TRUE(
    queued_status == MLN_STATUS_OK || queued_status == MLN_STATUS_TARGET_LOST
  );
  TEST_ASSERT_TRUE(mln_test_wait_for_flag(&released));
  mln_test_render_fixture_destroy(&fixture);

  mln_test_render_fixture other = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &other));
  mln_test_render_fixture_destroy(&other);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// How a release case leaves its map's target before releasing the map.
typedef enum disposed_state {
  DISPOSED_ATTACHED,
  DISPOSED_DETACHED,
  DISPOSED_ABANDONED,
} disposed_state;

// Once the map release completes, the host may destroy the target's graphics
// objects, which the fixture's teardown does.
static void release_completes_once_the_session_has_retired(
  disposed_state state
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  mln_test_render_demand_forced(&fixture, 1);
  mln_handle_dispose(mln_test_render_wait_for_results(&fixture), NULL);
  if (state == DISPOSED_DETACHED) {
    MLN_TEST_RENDER_AWAIT(
      MLN_STATUS_OK, &fixture,
      mln_map_detach_target(fixture.map, &completion.descriptor, NULL)
    );
  } else if (state == DISPOSED_ABANDONED) {
    mln_render_abandon_result abandoned = {
      .size = sizeof(mln_render_abandon_result)
    };
    MLN_TEST_OK(mln_map_abandon_target(fixture.map, false, &abandoned, NULL));
  }

  mln_test_completion disposed = {0};
  MLN_TEST_OK(mln_test_map_start_release(map, &disposed));
  mln_render_snapshot snapshot = {.size = sizeof(snapshot)};
  MLN_TEST_INVALID_STATE(
    mln_map_get_render_snapshot(fixture.map, &snapshot, NULL)
  );
  MLN_TEST_OK(mln_test_render_fixture_finish_disposal(&fixture, &disposed));
  mln_test_render_fixture_destroy(&fixture);

  mln_map other_map = mln_test_create_map(runtime);
  mln_test_render_fixture other = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(other_map, &other));
  mln_test_render_fixture_destroy(&other);
  mln_test_destroy_map(other_map);
  mln_test_destroy_runtime(runtime);
}

static void release_completes_after_retiring_an_attached_session(void) {
  release_completes_once_the_session_has_retired(DISPOSED_ATTACHED);
}

static void release_completes_after_retiring_a_detached_session(void) {
  release_completes_once_the_session_has_retired(DISPOSED_DETACHED);
}

static void release_completes_after_retiring_an_abandoned_session(void) {
  release_completes_once_the_session_has_retired(DISPOSED_ABANDONED);
}

static void release_rejects_an_invalid_completion_and_a_released_session(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  const mln_completion undersized = {0};
  MLN_TEST_INVALID(mln_map_detach_target(fixture.map, &undersized, NULL));
  MLN_TEST_INVALID(mln_map_detach_target(fixture.map, NULL, NULL));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ATTACHED, read_snapshot(fixture.map).state
  );

  MLN_TEST_OK(mln_test_map_detach_target(fixture.map));
  mln_test_completion again = mln_test_completion_default(0);
  MLN_TEST_INVALID_STATE(
    mln_map_detach_target(fixture.map, &again.descriptor, NULL)
  );
  mln_test_completion_reject(&again);
  mln_test_completion_destroy(&again);
  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Releasing a map or detaching its target would abandon a target whose frame
// the host holds, so both refuse until the host gives the frame back.
static void release_rejects_a_session_whose_frame_the_host_holds(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  mln_acquired_frame frame = mln_test_render_and_acquire(&fixture, 1);
  mln_test_completion refused = mln_test_completion_default(0);
  MLN_TEST_INVALID_STATE(
    mln_map_detach_target(fixture.map, &refused.descriptor, NULL)
  );
  mln_test_completion_reject(&refused);
  mln_test_completion_destroy(&refused);
  refused = mln_test_completion_default(0);
  MLN_TEST_INVALID_STATE(
    mln_map_release(fixture.map, &refused.descriptor, NULL)
  );
  mln_test_completion_reject(&refused);
  mln_test_completion_destroy(&refused);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_STATE_ATTACHED, read_snapshot(fixture.map).state
  );

  mln_test_render_release_frame(&frame);
  MLN_TEST_OK(mln_test_map_detach_target(fixture.map));
  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void retirement_provider(
  void* context, const mln_resource_request_info* request,
  mln_resource_request handle
) {
  (void)context;
  (void)request;
  mln_test_request_pass_through(handle);
}
static void retirement_release(void* context) {
  atomic_store((atomic_bool*)context, true);
}

static void parent_first_disposal_retires_a_native_render_attachment(void) {
  atomic_bool retired = false;
  mln_runtime_options options = {.size = sizeof(mln_runtime_options)};
  mln_runtime runtime = MLN_HANDLE_NULL;
  MLN_TEST_OK(mln_runtime_create(&options, &runtime, NULL));
  const mln_resource_provider provider = {
    .size = sizeof(provider),
    .callback = retirement_provider,
    .user_data = &retired,
    .release_user_data = retirement_release,
  };
  MLN_TEST_OK(mln_test_set_resource_provider(runtime, &provider));
  mln_map map = MLN_HANDLE_NULL;
  const mln_map_create_options map_options = mln_test_map_options();
  MLN_TEST_OK(mln_test_map_create_status(runtime, &map_options, &map));
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed(map, &fixture));
  MLN_TEST_OK(mln_handle_dispose(runtime, NULL));
  TEST_ASSERT_FALSE(atomic_load(&retired));
  MLN_TEST_OK(mln_handle_dispose(map, NULL));
  mln_render_snapshot snapshot = {.size = sizeof(snapshot)};
  MLN_TEST_INVALID_STATE(
    mln_map_get_render_snapshot(fixture.map, &snapshot, NULL)
  );
  TEST_ASSERT_TRUE(mln_test_wait_for_flag(&retired));
  mln_test_render_fixture_destroy(&fixture);
}

static void lock_nothing(void* context) { (void)context; }

// Only a Vulkan device takes a queue lock, because only the Vulkan driver
// submits to a queue that the host can share.
static void device_create_checks_the_queue_lock(void) {
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options)};
  mln_gpu_device device = MLN_HANDLE_NULL;
  options.queue_lock.release_user_data = lock_nothing;
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_ARGUMENT,
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.queue_lock.release_user_data = NULL;
  options.queue_lock.lock = lock_nothing;
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_ARGUMENT,
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.queue_lock.unlock = lock_nothing;
  static const struct {
    mln_render_backend backend;
    uint32_t flag;
  } others[] = {
    {MLN_RENDER_BACKEND_METAL, MLN_RENDER_BACKEND_FLAG_METAL},
    {MLN_RENDER_BACKEND_OPEN_GL, MLN_RENDER_BACKEND_FLAG_OPEN_GL},
    {MLN_RENDER_BACKEND_WEB_GPU, MLN_RENDER_BACKEND_FLAG_WEB_GPU},
  };
  for (size_t index = 0; index < sizeof(others) / sizeof(others[0]);
       index += 1) {
    if ((mln_test_library_capabilities().render_backends & others[index].flag) ==
        0) {
      continue;
    }
    options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
    options.backend = others[index].backend;
    MLN_TEST_STATUS(
      MLN_STATUS_UNSUPPORTED,
      mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
    );
  }
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
}

// Zero accepts the target's default.
static void attach_picks_a_producer_sync_kind(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  mln_test_completion attach = mln_test_completion_default(0);
  mln_test_render_fixture fixture = {0};
  options.producer_sync_kinds = 1U << 31U;
  MLN_TEST_STATUS(
    MLN_STATUS_INVALID_ARGUMENT, mln_test_render_fixture_start_attach(
                                   map, &options, &attach.descriptor, &fixture
                                 )
  );
  // The fixture's Metal target names no command queue, so it lacks queue
  // order.
#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
  const mln_gpu_sync_kind expected[] = {
    MLN_GPU_SYNC_CPU_COMPLETE, MLN_GPU_SYNC_QUEUE_ORDER
  };
  options.producer_sync_kinds = MLN_GPU_SYNC_KIND_FLAG_OPEN_GL_FENCE;
#else
  const mln_gpu_sync_kind expected[] = {
    MLN_GPU_SYNC_CPU_COMPLETE, MLN_GPU_SYNC_CPU_COMPLETE
  };
  options.producer_sync_kinds = MLN_GPU_SYNC_KIND_FLAG_QUEUE_ORDER;
#endif
  MLN_TEST_STATUS(
    MLN_STATUS_UNSUPPORTED, mln_test_render_fixture_start_attach(
                              map, &options, &attach.descriptor, &fixture
                            )
  );
  const mln_gpu_sync_kind_flags accepted[] = {
    0, MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE | MLN_GPU_SYNC_KIND_FLAG_QUEUE_ORDER
  };
  for (size_t index = 0; index < 2; index += 1) {
    options.producer_sync_kinds = accepted[index];
    mln_test_completion attached = mln_test_completion_default(0);
    MLN_TEST_OK(mln_test_render_fixture_start_attach(
      map, &options, &attached.descriptor, &fixture
    ));
    mln_render_capabilities capabilities = {
      .size = sizeof(mln_render_capabilities)
    };
    MLN_TEST_OK(
      mln_map_get_render_capabilities(fixture.map, &capabilities, NULL)
    );
    TEST_ASSERT_EQUAL_UINT32(expected[index], capabilities.producer_sync_kind);
    MLN_TEST_OK(mln_test_render_fixture_finish_operation(&fixture, &attached));
    mln_test_completion_destroy(&attached);
    mln_test_render_fixture_destroy(&fixture);
  }
  mln_test_completion_reject(&attach);
  mln_test_completion_destroy(&attach);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A host whose wakes call back into the session instead of scheduling. It has
// file scope because a wake fired on another thread can outlast the case.
typedef struct reentrant_host {
  mln_map map;
  uint64_t token;
  atomic_bool armed;
  atomic_bool rendered;
  atomic_bool service_requested;
  atomic_uint inline_services;
  atomic_uint failures;
} reentrant_host;

static reentrant_host reentrant;
static MLN_TEST_THREAD_LOCAL bool on_graphics_thread;

static void drain_inside_frame_wake(void* context) {
  reentrant_host* host = context;
  if (atomic_load(&host->armed)) {
    mln_render_frame_batch batch = MLN_HANDLE_NULL;
    mln_status status = MLN_STATUS_OK;
    while (
      (status = mln_test_drain_frame_results(host->map, &batch, NULL)) ==
        MLN_STATUS_OK &&
      batch != MLN_HANDLE_NULL) {
      const mln_render_frame_batch_view view =
        mln_test_render_batch_view(batch);
      for (size_t index = 0; index < view.result_count; index += 1) {
        const mln_render_frame_result* result = MLN_STRIDED_AT(
          mln_render_frame_result, view.results, view.result_size, index
        );
        if (
          result->token == host->token &&
          result->disposition == MLN_RENDER_RESULT_RENDERED
        )
          atomic_store(&host->rendered, true);
      }
      mln_handle_dispose(batch, NULL);
      batch = MLN_HANDLE_NULL;
    }
    if (status != MLN_STATUS_OK) atomic_fetch_add(&host->failures, 1U);
  }
  mln_test_pulse();
}

static mln_status service_on_graphics_thread(reentrant_host* host) {
  const mln_status status = mln_map_service_driver_work(host->map, NULL);
  if (status != MLN_STATUS_OK && status != MLN_STATUS_BUSY)
    atomic_fetch_add(&host->failures, 1U);
  return status;
}

// Services inline on the graphics thread, the one thread that a caller driver
// takes service from. A wake on that thread while a service runs further up its
// stack finds the driver busy, and the running service takes the work. A wake
// on another thread, which can hold a lock of the library's that the service
// needs, reads the snapshot without waiting and leaves the service to the
// case's wait.
static void service_inside_driver_wake(void* context) {
  reentrant_host* host = context;
  if (atomic_load(&host->armed)) {
    if (!on_graphics_thread) {
      mln_render_snapshot snapshot = {
        .size = sizeof(mln_render_snapshot)
      };
      if (
        mln_map_get_render_snapshot(host->map, &snapshot, NULL) != MLN_STATUS_OK
      )
        atomic_fetch_add(&host->failures, 1U);
      atomic_store(&host->service_requested, true);
    } else if (service_on_graphics_thread(host) == MLN_STATUS_OK) {
      atomic_fetch_add(&host->inline_services, 1U);
    }
  }
  mln_test_pulse();
}

static bool reentrant_frame_rendered(void* context) {
  reentrant_host* host = context;
  if (atomic_exchange(&host->service_requested, false))
    (void)service_on_graphics_thread(host);
  return atomic_load(&host->rendered) || atomic_load(&host->failures) != 0;
}

// Attaches `map` with the reentrant host's wakes, on the calling thread as the
// graphics thread, and arms the host.
static void attach_reentrant_host(
  mln_map map, mln_test_render_fixture* fixture
) {
  reentrant = (reentrant_host){.token = 7};
  on_graphics_thread = true;
  mln_render_attach_options options = {
    .size = sizeof(mln_render_attach_options)
  };
  options.frame_wake = (mln_wake){
    .callback = drain_inside_frame_wake,
    .user_data = &reentrant,
  };
  options.driver_work_wake = (mln_wake){
    .callback = service_inside_driver_wake,
    .user_data = &reentrant,
  };
  mln_test_completion attach = mln_test_completion_default(0);
  MLN_TEST_OK(mln_test_render_fixture_start_attach(
    map, &options, &attach.descriptor, fixture
  ));
  MLN_TEST_OK(mln_test_render_fixture_finish_operation(fixture, &attach));
  mln_test_completion_destroy(&attach);
  reentrant.map = fixture->map;
  atomic_store(&reentrant.armed, true);
}

static void disarm_reentrant_host(void) {
  atomic_store(&reentrant.armed, false);
  on_graphics_thread = false;
  TEST_ASSERT_EQUAL_UINT(0, atomic_load(&reentrant.failures));
}

// Native code invokes wakes outside the session's locks, so a host may drain
// results inside its frame wake and service a caller driver inside its
// driver-work wake.
static void wakes_may_call_back_into_the_session(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  attach_reentrant_host(map, &fixture);
  // The map applies its setup commands first, so the demand's work is ready
  // and its wake runs on this thread.
  MLN_TEST_OK(mln_test_map_fence(map));

  mln_test_render_demand_forced(&fixture, reentrant.token);
  TEST_ASSERT_TRUE(mln_test_await(
    reentrant_frame_rendered, &reentrant, mln_test_deadline_default(),
    "a frame result drained inside the frame wake"
  ));
  disarm_reentrant_host();
  if (fixture.driver == MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD) {
    TEST_ASSERT_NOT_EQUAL_UINT(0, atomic_load(&reentrant.inline_services));
  }

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static bool driver_woken(void* context) {
  const mln_test_render_fixture* fixture = context;
  return atomic_load(&fixture->driver_wakes) != 0;
}

// Attaches a caller-driven session to `map` and renders one frame.
static void attach_caller_driven(
  mln_map map, mln_test_render_fixture* fixture
) {
  mln_test_render_prepare_map(map);
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_borrowed_ring(
    map, fixture, 2, MLN_RENDER_DRIVER_CALLER_GRAPHICS_THREAD
  ));
  mln_test_render_demand_forced(fixture, 1);
  mln_handle_dispose(mln_test_render_wait_for_results(fixture), NULL);
}

// A release hands an attached caller-driven map's detach to its driver and
// wakes it. The next service detaches the target on the host's thread, which
// frees its graphics objects rather than quarantining them, and the handle is
// stale once the map retires.
static void a_released_caller_driven_session_detaches_at_its_next_service(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_fixture fixture = {0};
  attach_caller_driven(map, &fixture);
  // A service leaves no wake pending, so the next wake is the release's.
  MLN_TEST_OK(mln_test_render_fixture_service(&fixture));
  atomic_store(&fixture.driver_wakes, 0U);

  mln_test_completion disposed = {0};
  MLN_TEST_OK(mln_test_map_start_release(map, &disposed));
  TEST_ASSERT_TRUE(mln_test_await(
    driver_woken, &fixture, mln_test_deadline_default(),
    "the disposal's driver wake"
  ));
  TEST_ASSERT_FALSE_MESSAGE(
    mln_test_completion_poll(&disposed),
    "a caller-driven map retired before its detach was serviced"
  );
  MLN_TEST_OK(mln_map_service_driver_work(fixture.map, NULL));
  MLN_TEST_OK(mln_test_completion_settle(&disposed));
  MLN_TEST_INVALID_STATE(mln_map_service_driver_work(fixture.map, NULL));
  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_runtime(runtime);
}

// Disposing a caller-driven map without servicing abandons its target so the
// runtime can tear down without waiting for service.
static void a_released_caller_driven_session_is_abandoned_when_its_map_releases(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = MLN_HANDLE_NULL;
  const mln_map_create_options map_options = mln_test_map_options();
  MLN_TEST_OK(mln_test_map_create_status(runtime, &map_options, &map));
  mln_test_render_fixture fixture = {0};
  attach_caller_driven(map, &fixture);
  MLN_TEST_OK(mln_handle_dispose(map, NULL));
  MLN_TEST_INVALID_STATE(mln_map_service_driver_work(fixture.map, NULL));
  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(an_attached_session_holds_its_map);
  RUN_TEST(a_detached_session_frees_its_map_and_refuses_work);
  RUN_TEST(maintenance_commands_run_in_order_with_frames);
  RUN_TEST(maintenance_waits_behind_a_demand_for_map_commands);
  RUN_TEST(abandon_completes_pending_work_and_invalidates_accessors);
  RUN_TEST(abandon_keeping_graphics_keeps_every_graphics_object);
  RUN_TEST(abandon_from_a_driver_completion_is_busy);
  RUN_TEST(abandon_from_an_attach_completion_is_busy);
  RUN_TEST(a_demand_made_while_attaching_renders_after_the_attach);
  RUN_TEST(a_session_disposed_while_attaching_frees_the_map);
  RUN_TEST(a_disposed_attached_session_releases_its_wakes_before_the_device);
  RUN_TEST(release_completes_after_retiring_an_attached_session);
  RUN_TEST(release_completes_after_retiring_a_detached_session);
  RUN_TEST(release_completes_after_retiring_an_abandoned_session);
  RUN_TEST(release_rejects_an_invalid_completion_and_a_released_session);
  RUN_TEST(release_rejects_a_session_whose_frame_the_host_holds);
  RUN_TEST(parent_first_disposal_retires_a_native_render_attachment);
  RUN_TEST(wakes_may_call_back_into_the_session);
  RUN_TEST(device_create_checks_the_queue_lock);
  RUN_TEST(attach_picks_a_producer_sync_kind);
  RUN_TEST(a_released_caller_driven_session_detaches_at_its_next_service);
  RUN_TEST(a_released_caller_driven_session_is_abandoned_when_its_map_releases);
}
