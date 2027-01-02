// GPU devices that the library creates, what they report, and the sessions
// that render on them. Every build validates the options before it reports
// that it lacks a backend.

#include <string.h>

#include "support/frames.h"
#include "support/host_graphics.h"
#include "support/test_support.h"

#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
#include <vulkan/vulkan_core.h>
#endif

static void create_rejects_malformed_options(void) {
  static const uint8_t short_id[7] = {0};
  mln_gpu_device device = MLN_HANDLE_NULL;
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options) - 1};
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.size = sizeof(mln_gpu_device_options);
  options.fields = 1U << 31U;
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
  options.backend = (mln_render_backend)0;
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.fields = MLN_GPU_DEVICE_OPTION_ADAPTER_UUID;
  options.adapter_uuid =
    (mln_buffer_view){.data = short_id, .size = sizeof(short_id)};
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.fields = MLN_GPU_DEVICE_OPTION_ADAPTER_LUID;
  options.adapter_luid =
    (mln_buffer_view){.data = short_id, .size = sizeof(short_id)};
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  // At most one of the adapter options names the GPU.
  options.fields =
    MLN_GPU_DEVICE_OPTION_ADAPTER_INDEX | MLN_GPU_DEVICE_OPTION_ADAPTER_UUID;
  options.adapter_uuid =
    (mln_buffer_view){.data = short_id, .size = sizeof(short_id)};
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.fields = MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API;
  options.open_gl_client_api = MLN_OPEN_GL_CLIENT_API_UNSPECIFIED;
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  options.fields = MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE;
  options.power_preference = (mln_gpu_power_preference)0;
  MLN_TEST_INVALID(
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  MLN_TEST_INVALID(mln_gpu_device_create(NULL, NULL, MLN_TEST_DIAGNOSTIC));
  device = UINT64_C(1);
  MLN_TEST_INVALID(mln_gpu_device_create(NULL, &device, MLN_TEST_DIAGNOSTIC));
  mln_gpu_device_capabilities capabilities = {.size = sizeof(capabilities)};
  MLN_TEST_INVALID(mln_gpu_device_get_capabilities(
    MLN_HANDLE_NULL, &capabilities, MLN_TEST_DIAGNOSTIC
  ));
  mln_gpu_device_native_context context = {.size = sizeof(context)};
  MLN_TEST_INVALID(mln_gpu_device_get_native_context(
    MLN_HANDLE_NULL, &context, MLN_TEST_DIAGNOSTIC
  ));
}

static void wrap_rejects_malformed_descriptors(void) {
  mln_gpu_device device = MLN_HANDLE_NULL;
  MLN_TEST_INVALID(mln_gpu_device_wrap(NULL, &device, MLN_TEST_DIAGNOSTIC));
  mln_gpu_device_descriptor descriptor = {
    .size = sizeof(mln_gpu_device_descriptor) - 1,
    .kind = MLN_GPU_DEVICE_KIND_WEB_GL,
    .data.web_gl = {.context = 1},
  };
  MLN_TEST_INVALID(
    mln_gpu_device_wrap(&descriptor, &device, MLN_TEST_DIAGNOSTIC)
  );
  descriptor.size = sizeof(mln_gpu_device_descriptor);
  descriptor.kind = (mln_gpu_device_kind)0;
  MLN_TEST_INVALID(
    mln_gpu_device_wrap(&descriptor, &device, MLN_TEST_DIAGNOSTIC)
  );
  descriptor.kind = (mln_gpu_device_kind)UINT32_MAX;
  MLN_TEST_INVALID(
    mln_gpu_device_wrap(&descriptor, &device, MLN_TEST_DIAGNOSTIC)
  );
  descriptor.kind = MLN_GPU_DEVICE_KIND_WEB_GL;
  descriptor.data.web_gl.context = 0;
  // Only a browser build wraps a WebGL2 context; unbuilt kinds report
  // UNSUPPORTED before checking variant fields, while output handles are still
  // validated.
  MLN_TEST_STATUS(
    MLN_STATUS_UNSUPPORTED,
    mln_gpu_device_wrap(&descriptor, &device, MLN_TEST_DIAGNOSTIC)
  );
  descriptor.data.web_gl.context = 1;
  MLN_TEST_INVALID(mln_gpu_device_wrap(&descriptor, NULL, MLN_TEST_DIAGNOSTIC));
  MLN_TEST_STATUS(
    MLN_STATUS_UNSUPPORTED,
    mln_gpu_device_wrap(&descriptor, &device, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
}

static const mln_render_backend all_backends[] = {
  MLN_RENDER_BACKEND_METAL,
  MLN_RENDER_BACKEND_VULKAN,
  MLN_RENDER_BACKEND_OPEN_GL,
  MLN_RENDER_BACKEND_WEB_GPU,
};

static mln_render_backend_flags backend_flag(mln_render_backend backend) {
  return 1U << ((uint32_t)backend - 1U);
}

static void create_reports_each_backend_that_the_build_lacks(void) {
  const mln_render_backend_flags supported =
    mln_test_library_capabilities().render_backends;
  for (size_t index = 0; index < sizeof(all_backends) / sizeof(all_backends[0]);
       index += 1) {
    if ((supported & backend_flag(all_backends[index])) != 0) continue;
    mln_gpu_device_options options = {.size = sizeof(options)};
    options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
    options.backend = all_backends[index];
    mln_gpu_device device = MLN_HANDLE_NULL;
    MLN_TEST_STATUS(
      MLN_STATUS_UNSUPPORTED,
      mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
    );
    TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
  }
}

static mln_gpu_device create_device(const mln_gpu_device_options* options) {
  mln_gpu_device device = MLN_HANDLE_NULL;
  MLN_TEST_OK(mln_gpu_device_create(options, &device, MLN_TEST_DIAGNOSTIC));
  TEST_ASSERT_NOT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
  return device;
}

static mln_gpu_device_capabilities capabilities_of(mln_gpu_device device) {
  mln_gpu_device_capabilities capabilities = {.size = sizeof(capabilities)};
  MLN_TEST_OK(
    mln_gpu_device_get_capabilities(device, &capabilities, MLN_TEST_DIAGNOSTIC)
  );
  return capabilities;
}

// A device renders offscreen on every backend, and reports one of the build's
// backends: the one that the options name.
static void a_device_reports_its_backend_and_renders_offscreen(void) {
  const mln_gpu_device native = create_device(NULL);
  const mln_gpu_device_capabilities capabilities = capabilities_of(native);
  mln_handle_dispose(native, NULL);
  TEST_ASSERT_NOT_EQUAL_UINT32(
    0, mln_test_library_capabilities().render_backends &
         backend_flag(capabilities.backend)
  );
  TEST_ASSERT_NOT_EQUAL_UINT32(
    0, capabilities.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN
  );

  const mln_render_backend_flags supported =
    mln_test_library_capabilities().render_backends;
  for (size_t index = 0; index < sizeof(all_backends) / sizeof(all_backends[0]);
       index += 1) {
    if ((supported & backend_flag(all_backends[index])) == 0) continue;
    mln_gpu_device_options options = {.size = sizeof(options)};
    options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
    options.backend = all_backends[index];
    mln_gpu_device device = MLN_HANDLE_NULL;
    const mln_status created =
      mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC);
    // A backend of the build may have no GPU on this host.
    if (
      created == MLN_STATUS_NATIVE_ERROR || created == MLN_STATUS_UNSUPPORTED
    ) {
      continue;
    }
    MLN_TEST_OK(created);
    const mln_gpu_device_capabilities named = capabilities_of(device);
    TEST_ASSERT_EQUAL_UINT32(all_backends[index], named.backend);
    TEST_ASSERT_NOT_EQUAL_UINT32(
      0, named.target_kinds & MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN
    );
    // Of these backends, only a Vulkan device reports its native objects.
    mln_gpu_device_native_context context = {.size = sizeof(context)};
    const mln_status got =
      mln_gpu_device_get_native_context(device, &context, MLN_TEST_DIAGNOSTIC);
    if (all_backends[index] == MLN_RENDER_BACKEND_VULKAN) {
      MLN_TEST_OK(got);
      TEST_ASSERT_EQUAL_UINT32(MLN_GPU_DEVICE_KIND_VULKAN, context.kind);
    } else {
      TEST_ASSERT_EQUAL_INT(MLN_STATUS_UNSUPPORTED, got);
    }
    mln_handle_dispose(device, NULL);
  }
}

static mln_gpu_texture_kind texture_kind_of(mln_render_backend backend) {
  switch (backend) {
    case MLN_RENDER_BACKEND_METAL: return MLN_GPU_TEXTURE_KIND_METAL;
    case MLN_RENDER_BACKEND_VULKAN: return MLN_GPU_TEXTURE_KIND_VULKAN;
    case MLN_RENDER_BACKEND_OPEN_GL: return MLN_GPU_TEXTURE_KIND_OPEN_GL;
    case MLN_RENDER_BACKEND_WEB_GPU: return MLN_GPU_TEXTURE_KIND_WEB_GPU;
    case MLN_RENDER_BACKEND_D3D12: return MLN_GPU_TEXTURE_KIND_D3D12;
  }
  TEST_FAIL_MESSAGE("unknown render backend");
  return 0;
}

// A view keeps a texture's native objects after a dispose retires its handle,
// so a binding can read them until the view ends.
static void a_texture_view_outlasts_the_textures_dispose(void) {
  const mln_gpu_device device = create_device(NULL);
  const mln_gpu_texture_kind kind =
    texture_kind_of(capabilities_of(device).backend);
  mln_gpu_texture texture = MLN_HANDLE_NULL;
  MLN_TEST_OK(
    mln_gpu_texture_create(device, 4, 2, NULL, &texture, MLN_TEST_DIAGNOSTIC)
  );

  MLN_TEST_INVALID(
    mln_gpu_texture_view_begin(texture, NULL, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_NOT_NULL_MESSAGE(
    strstr(mln_test_last_error(), "out_scope must not be null"),
    mln_test_last_error()
  );
  void* scopes[2] = {NULL, NULL};
  for (size_t index = 0; index < 2; index += 1) {
    MLN_TEST_OK(mln_gpu_texture_view_begin(texture, &scopes[index], NULL));
    TEST_ASSERT_NOT_NULL(scopes[index]);
  }
  mln_gpu_texture_info info = {.size = sizeof(info)};
  MLN_TEST_OK(
    mln_gpu_texture_get_info(texture, kind, &info, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT32(kind, info.kind);

  MLN_TEST_OK(mln_handle_dispose(texture, MLN_TEST_DIAGNOSTIC));
  void* stale = NULL;
  MLN_TEST_INVALID_STATE(mln_gpu_texture_view_begin(texture, &stale, NULL));
  TEST_ASSERT_NULL(stale);
  for (size_t index = 0; index < 2; index += 1) {
    mln_gpu_texture_view_end(scopes[index]);
  }
  mln_gpu_texture_view_end(NULL);
  mln_handle_dispose(device, NULL);
}

// A power preference picks among the GPUs that a backend can render on, so
// it never keeps a backend from making a device. An OpenGL device ignores it.
static void each_power_preference_makes_a_device_on_each_backend(void) {
  static const mln_gpu_power_preference preferences[] = {
    MLN_GPU_POWER_PREFERENCE_LOW_POWER,
    MLN_GPU_POWER_PREFERENCE_HIGH_PERFORMANCE,
  };
  const mln_render_backend_flags supported =
    mln_test_library_capabilities().render_backends;
  for (size_t index = 0; index < sizeof(all_backends) / sizeof(all_backends[0]);
       index += 1) {
    if ((supported & backend_flag(all_backends[index])) == 0) continue;
    mln_gpu_device_options options = {.size = sizeof(options)};
    options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
    options.backend = all_backends[index];
    mln_gpu_device device = MLN_HANDLE_NULL;
    const mln_status created =
      mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC);
    // A backend of the build may have no GPU on this host.
    if (
      created == MLN_STATUS_NATIVE_ERROR || created == MLN_STATUS_UNSUPPORTED
    ) {
      continue;
    }
    MLN_TEST_OK(created);
    mln_handle_dispose(device, NULL);
    options.fields |= MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE;
    for (size_t preference = 0;
         preference < sizeof(preferences) / sizeof(preferences[0]);
         preference += 1) {
      options.power_preference = preferences[preference];
      device = MLN_HANDLE_NULL;
      MLN_TEST_OK(
        mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
      );
      TEST_ASSERT_EQUAL_UINT32(
        all_backends[index], capabilities_of(device).backend
      );
      mln_handle_dispose(device, NULL);
    }
  }
}

static void create_reports_a_missing_adapter(void) {
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options)};
  options.fields = MLN_GPU_DEVICE_OPTION_ADAPTER_INDEX;
  options.adapter_index = UINT32_MAX;
  mln_gpu_device device = MLN_HANDLE_NULL;
  MLN_TEST_STATUS(
    MLN_STATUS_NOT_FOUND,
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
}

// Only an EGL device renders with either OpenGL API. A WGL device renders
// with desktop OpenGL alone, a WebGL device with OpenGL ES alone, and other
// devices with no OpenGL API.
#if !defined(MLN_FFI_TEST_OPENGL_EGL)
static void create_reports_an_unusable_client_api(void) {
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options)};
  options.fields = MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API;
#if defined(MLN_FFI_TEST_OPENGL_WGL)
  options.open_gl_client_api = MLN_OPEN_GL_CLIENT_API_GLES;
#else
  options.open_gl_client_api = MLN_OPEN_GL_CLIENT_API_GL;
#endif
#if !defined(MLN_FFI_TEST_BACKEND_OPENGL)
  options.fields |= MLN_GPU_DEVICE_OPTION_BACKEND;
#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
  options.backend = MLN_RENDER_BACKEND_VULKAN;
#else
  options.backend = MLN_RENDER_BACKEND_METAL;
#endif
#endif
  mln_gpu_device device = MLN_HANDLE_NULL;
  MLN_TEST_STATUS(
    MLN_STATUS_UNSUPPORTED,
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
}
#endif

#if defined(MLN_FFI_TEST_BACKEND_VULKAN)

enum { pixel_count = MLN_TEST_HOST_TARGET_SIZE * MLN_TEST_HOST_TARGET_SIZE };

static mln_gpu_device create_vulkan_device(const uint8_t* uuid) {
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options)};
  options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
  options.backend = MLN_RENDER_BACKEND_VULKAN;
  if (uuid != NULL) {
    options.fields |= MLN_GPU_DEVICE_OPTION_ADAPTER_UUID;
    options.adapter_uuid =
      (mln_buffer_view){.data = uuid, .size = VK_UUID_SIZE};
  }
  return create_device(&options);
}

static mln_vulkan_context_descriptor device_context(mln_gpu_device device) {
  mln_gpu_device_native_context context = {.size = sizeof(context)};
  MLN_TEST_OK(
    mln_gpu_device_get_native_context(device, &context, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT32(MLN_GPU_DEVICE_KIND_VULKAN, context.kind);
  return context.data.vulkan;
}

static PFN_vkVoidFunction instance_function(
  const mln_vulkan_context_descriptor* context, const char* name
) {
  const PFN_vkGetInstanceProcAddr get_instance_proc_addr =
    (PFN_vkGetInstanceProcAddr)(uintptr_t)context->get_instance_proc_addr;
  return get_instance_proc_addr((VkInstance)context->instance, name);
}

// The deviceUUID of `physical_device` on the context's instance.
static void physical_device_uuid(
  const mln_vulkan_context_descriptor* context, void* physical_device,
  uint8_t out_uuid[VK_UUID_SIZE]
) {
  const PFN_vkGetPhysicalDeviceProperties2 get_properties =
    (PFN_vkGetPhysicalDeviceProperties2)instance_function(
      context, "vkGetPhysicalDeviceProperties2"
    );
  TEST_ASSERT_NOT_NULL(get_properties);
  VkPhysicalDeviceIDProperties ids = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
  };
  VkPhysicalDeviceProperties2 properties = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    .pNext = &ids,
  };
  get_properties((VkPhysicalDevice)physical_device, &properties);
  memcpy(out_uuid, ids.deviceUUID, VK_UUID_SIZE);
}

static mln_test_graphics* borrow_graphics(
  const mln_vulkan_context_descriptor* context
) {
  const mln_test_graphics_context borrowed = {
    .backend = MLN_TEST_GRAPHICS_BACKEND_VULKAN,
    .vulkan_queue_family_index = context->graphics_queue_family_index,
    .vulkan_instance = context->instance,
    .vulkan_physical_device = context->physical_device,
    .vulkan_device = context->device,
    .vulkan_queue = context->graphics_queue,
    .vulkan_get_instance_proc_addr = context->get_instance_proc_addr,
    .vulkan_get_device_proc_addr = context->get_device_proc_addr,
  };
  mln_test_graphics* graphics =
    mln_test_graphics_create_vulkan_borrowed(&borrowed);
  TEST_ASSERT_NOT_NULL_MESSAGE(graphics, mln_test_graphics_last_error());
  return graphics;
}

static void render_one_frame(
  const mln_test_render_fixture* fixture, uint64_t token
) {
  mln_test_render_demand_forced(fixture, token);
  const mln_render_frame_batch batch =
    mln_test_render_wait_for_results(fixture);
  const mln_render_frame_result result = mln_test_render_batch_result(batch, 0);
  mln_handle_dispose(batch, NULL);
  TEST_ASSERT_EQUAL_UINT64(token, result.token);
  TEST_ASSERT_EQUAL_UINT32(MLN_RENDER_RESULT_RENDERED, result.disposition);
}

static void detach(const mln_test_render_fixture* fixture) {
  MLN_TEST_RENDER_AWAIT(
    MLN_STATUS_OK, fixture,
    mln_map_detach_target(fixture->map, &completion.descriptor, NULL)
  );
}

static void a_session_renders_with_the_device_context(void) {
  const mln_gpu_device device = create_vulkan_device(NULL);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_RENDER_BACKEND_VULKAN, capabilities_of(device).backend
  );
  const mln_vulkan_context_descriptor context = device_context(device);
  TEST_ASSERT_NOT_NULL(context.instance);
  TEST_ASSERT_NOT_NULL(context.physical_device);
  TEST_ASSERT_NOT_NULL(context.device);
  TEST_ASSERT_NOT_NULL(context.graphics_queue);
  mln_test_graphics* graphics = borrow_graphics(&context);
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_red_background_style_json);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_render_fixture_create_vulkan_on(map, &fixture, graphics, device),
    mln_test_graphics_last_error()
  );

  render_one_frame(&fixture, 1);
  detach(&fixture);
  static uint8_t pixels[pixel_count * 4];
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_render_fixture_read_texture(&fixture, pixels, sizeof(pixels)),
    mln_test_graphics_last_error()
  );
  static const uint8_t red[4] = {255, 0, 0, 255};
  size_t matching = 0;
  for (size_t index = 0; index < pixel_count; index += 1) {
    matching += memcmp(&pixels[index * 4], red, 4) == 0;
  }
  TEST_ASSERT_EQUAL_size_t(pixel_count, matching);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_graphics_destroy(graphics);
  mln_handle_dispose(device, NULL);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

enum { max_gpus = 8 };

// The GPUs of the context's instance, with their UUIDs and whether each has a
// graphics queue.
typedef struct gpu_list {
  uint32_t count;
  VkPhysicalDevice gpus[max_gpus];
  uint8_t uuids[max_gpus][VK_UUID_SIZE];
  bool graphics[max_gpus];
} gpu_list;

static gpu_list list_gpus(const mln_vulkan_context_descriptor* context) {
  const PFN_vkEnumeratePhysicalDevices enumerate =
    (PFN_vkEnumeratePhysicalDevices)instance_function(
      context, "vkEnumeratePhysicalDevices"
    );
  const PFN_vkGetPhysicalDeviceQueueFamilyProperties get_families =
    (PFN_vkGetPhysicalDeviceQueueFamilyProperties)instance_function(
      context, "vkGetPhysicalDeviceQueueFamilyProperties"
    );
  TEST_ASSERT_NOT_NULL(enumerate);
  TEST_ASSERT_NOT_NULL(get_families);
  gpu_list list = {.count = max_gpus};
  MLN_TEST_STATUS(
    VK_SUCCESS, enumerate((VkInstance)context->instance, &list.count, list.gpus)
  );
  for (uint32_t index = 0; index < list.count; index += 1) {
    physical_device_uuid(context, list.gpus[index], list.uuids[index]);
    VkQueueFamilyProperties families[16];
    uint32_t family_count = sizeof(families) / sizeof(families[0]);
    get_families(list.gpus[index], &family_count, families);
    for (uint32_t family = 0; family < family_count; family += 1) {
      list.graphics[index] |=
        (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 &&
        families[family].queueCount > 0;
    }
  }
  return list;
}

// Each GPU, whichever one the default would pick, and none for a UUID that no
// GPU has.
static void create_picks_the_gpu_that_adapter_uuid_names(void) {
  const mln_gpu_device first = create_vulkan_device(NULL);
  const mln_vulkan_context_descriptor context = device_context(first);
  const gpu_list list = list_gpus(&context);
  mln_handle_dispose(first, NULL);
  for (uint32_t index = 0; index < list.count; index += 1) {
    if (!list.graphics[index]) continue;
    const mln_gpu_device named = create_vulkan_device(list.uuids[index]);
    const mln_vulkan_context_descriptor named_context = device_context(named);
    uint8_t picked[VK_UUID_SIZE];
    physical_device_uuid(&named_context, named_context.physical_device, picked);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(list.uuids[index], picked, VK_UUID_SIZE);
    mln_handle_dispose(named, NULL);
  }

  // Byte `index` differs from that byte of GPU `index`'s UUID, so it matches
  // no GPU.
  uint8_t unknown[VK_UUID_SIZE];
  for (uint32_t index = 0; index < VK_UUID_SIZE; index += 1) {
    unknown[index] = (uint8_t)~list.uuids[index % list.count][index];
  }
  mln_gpu_device_options options = {.size = sizeof(mln_gpu_device_options)};
  options.fields =
    MLN_GPU_DEVICE_OPTION_BACKEND | MLN_GPU_DEVICE_OPTION_ADAPTER_UUID;
  options.backend = MLN_RENDER_BACKEND_VULKAN;
  options.adapter_uuid =
    (mln_buffer_view){.data = unknown, .size = VK_UUID_SIZE};
  mln_gpu_device device = MLN_HANDLE_NULL;
  MLN_TEST_STATUS(
    MLN_STATUS_NOT_FOUND,
    mln_gpu_device_create(&options, &device, MLN_TEST_DIAGNOSTIC)
  );
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, device);
}

// A session keeps its device after the host releases it, so the renderer's
// objects on the device outlive the release.
static void a_released_device_lasts_until_its_session_detaches(void) {
  const mln_gpu_device device = create_vulkan_device(NULL);
  const mln_vulkan_context_descriptor context = device_context(device);
  mln_test_graphics* graphics = borrow_graphics(&context);
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_render_prepare_map(map);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_render_fixture_create_vulkan_on(map, &fixture, graphics, device),
    mln_test_graphics_last_error()
  );
  render_one_frame(&fixture, 1);

  mln_handle_dispose(device, NULL);
  render_one_frame(&fixture, 2);
  // The host's own objects on the device go before the session does.
  MLN_TEST_RENDER_AWAIT(
    MLN_STATUS_OK, &fixture,
    mln_map_release_target(
      fixture.map, &completion.descriptor, NULL
    )
  );
  mln_test_render_fixture_destroy_textures(&fixture);
  mln_test_graphics_destroy(graphics);
  detach(&fixture);

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}
#endif

MLN_TEST_GROUP {
  RUN_TEST(create_rejects_malformed_options);
  RUN_TEST(create_reports_each_backend_that_the_build_lacks);
  RUN_TEST(wrap_rejects_malformed_descriptors);
  RUN_TEST(a_device_reports_its_backend_and_renders_offscreen);
  RUN_TEST(a_texture_view_outlasts_the_textures_dispose);
  RUN_TEST(each_power_preference_makes_a_device_on_each_backend);
  RUN_TEST(create_reports_a_missing_adapter);
#if !defined(MLN_FFI_TEST_OPENGL_EGL)
  RUN_TEST(create_reports_an_unusable_client_api);
#endif
#if defined(MLN_FFI_TEST_BACKEND_VULKAN)
  RUN_TEST(a_session_renders_with_the_device_context);
  RUN_TEST(create_picks_the_gpu_that_adapter_uuid_names);
  RUN_TEST(a_released_device_lasts_until_its_session_detaches);
#endif
}
