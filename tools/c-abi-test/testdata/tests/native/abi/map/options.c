// Map option commands, resize, and the generations their commits publish.

#include <math.h>

#include "support/style.h"
#include "support/test_support.h"

static mln_map_snapshot read_snapshot(mln_map map) {
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  return snapshot;
}

// Waits for a submitted option command, expects it to commit with a generation
// past `*previous`, and returns the snapshot, which must carry that
// generation.
static mln_map_snapshot settle_commit(
  mln_map map, mln_test_completion* completion, uint64_t* previous,
  const char* label
) {
  MLN_TEST_OK_MESSAGE(mln_test_completion_finish(completion), label);
  const uint64_t committed = mln_test_completion_generation(completion);
  mln_test_completion_destroy(completion);
  TEST_ASSERT_GREATER_THAN_UINT64_MESSAGE(*previous, committed, label);
  *previous = committed;
  const mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_GREATER_OR_EQUAL_UINT64_MESSAGE(
    committed, snapshot.generation, label
  );
  return snapshot;
}

// Submits an option command through `expression`, which passes
// `&completion.descriptor`, and leaves the committed snapshot in `snapshot`.
#define COMMIT(label, expression)                                    \
  do {                                                               \
    mln_test_completion completion = mln_test_completion_default(0); \
    MLN_TEST_OK_MESSAGE((expression), (label));                      \
    snapshot = settle_commit(map, &completion, &previous, (label));  \
  } while (false)

// Every enum value is committed once, so each mapping to MapLibre and back is
// exercised. The free camera precedes the constraints, which would move its
// position.
static void every_option_command_round_trips_through_the_snapshot(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = read_snapshot(map);
  uint64_t previous = snapshot.generation;

  static const struct {
    const char* label;
    uint32_t field;
    uint32_t value;
  } viewport_rows[] = {
    {"north right", MLN_MAP_OPTION_NORTH_ORIENTATION,
     MLN_NORTH_ORIENTATION_RIGHT},
    {"north down", MLN_MAP_OPTION_NORTH_ORIENTATION,
     MLN_NORTH_ORIENTATION_DOWN},
    {"north left", MLN_MAP_OPTION_NORTH_ORIENTATION,
     MLN_NORTH_ORIENTATION_LEFT},
    {"north up", MLN_MAP_OPTION_NORTH_ORIENTATION, MLN_NORTH_ORIENTATION_UP},
    {"constrain none", MLN_MAP_OPTION_CONSTRAIN_MODE, MLN_CONSTRAIN_MODE_NONE},
    {"constrain width and height", MLN_MAP_OPTION_CONSTRAIN_MODE,
     MLN_CONSTRAIN_MODE_WIDTH_AND_HEIGHT},
    {"constrain screen", MLN_MAP_OPTION_CONSTRAIN_MODE,
     MLN_CONSTRAIN_MODE_SCREEN},
    {"constrain height only", MLN_MAP_OPTION_CONSTRAIN_MODE,
     MLN_CONSTRAIN_MODE_HEIGHT_ONLY},
  };
  for (size_t index = 0;
       index < sizeof(viewport_rows) / sizeof(viewport_rows[0]); index += 1) {
    mln_map_options viewport = {.size = sizeof(mln_map_options)};
    viewport.fields = viewport_rows[index].field;
    viewport.north_orientation = viewport_rows[index].value;
    viewport.constrain_mode = viewport_rows[index].value;
    const char* label = viewport_rows[index].label;
    COMMIT(
      label, mln_map_set_options(map, &viewport, &completion.descriptor, NULL)
    );
    const uint32_t field = viewport_rows[index].field;
    const uint32_t committed = field == MLN_MAP_OPTION_NORTH_ORIENTATION
                                 ? snapshot.view.viewport.north_orientation
                                 : snapshot.camera_settings.constrain_mode;
    TEST_ASSERT_EQUAL_UINT32_MESSAGE(
      viewport_rows[index].value, committed, label
    );
  }
  mln_map_options viewport = {.size = sizeof(mln_map_options)};
  viewport.fields = MLN_MAP_OPTION_PADDING | MLN_MAP_OPTION_FRUSTUM_OFFSET;
  viewport.padding = (mln_edge_insets){4.0, 3.0, 2.0, 1.0};
  viewport.frustum_offset = (mln_edge_insets){1.0, 2.0, 3.0, 4.0};
  COMMIT(
    "padding and frustum offset",
    mln_map_set_options(map, &viewport, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_MEMORY(
    &viewport.padding, &snapshot.view.viewport.padding,
    sizeof(viewport.padding)
  );
  TEST_ASSERT_EQUAL_MEMORY(
    &viewport.frustum_offset, &snapshot.view.viewport.frustum_offset,
    sizeof(viewport.frustum_offset)
  );
  // Ground clamping is on and globe pan mode is turntable by default, so the
  // first pass flips each. Each changes only with its bit, and the frustum
  // offset stays.
  TEST_ASSERT_TRUE(snapshot.view.viewport.center_clamped_to_ground);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_GLOBE_PAN_MODE_TURNTABLE, snapshot.camera_settings.globe_pan_mode
  );
  for (size_t pass = 0; pass < 2; pass += 1) {
    const bool clamped = pass != 0;
    const mln_globe_pan_mode next_mode =
      pass == 0 ? MLN_GLOBE_PAN_MODE_TRACKBALL : MLN_GLOBE_PAN_MODE_TURNTABLE;
    const mln_globe_pan_mode prev_mode =
      pass == 0 ? MLN_GLOBE_PAN_MODE_TURNTABLE : MLN_GLOBE_PAN_MODE_TRACKBALL;
    mln_map_options flags = {
      .size = sizeof(mln_map_options),
      .fields = MLN_MAP_OPTION_CENTER_CLAMPED_TO_GROUND,
      .center_clamped_to_ground = clamped,
      .globe_pan_mode = MLN_GLOBE_PAN_MODE_TRACKBALL,
    };
    COMMIT(
      "center clamped to ground",
      mln_map_set_options(map, &flags, &completion.descriptor, NULL)
    );
    TEST_ASSERT_EQUAL(clamped, snapshot.view.viewport.center_clamped_to_ground);
    TEST_ASSERT_EQUAL_UINT32(prev_mode, snapshot.camera_settings.globe_pan_mode);
    // The map draws Mercator, so the setting changes only the snapshot.
    flags.fields = MLN_MAP_OPTION_GLOBE_PAN_MODE;
    flags.center_clamped_to_ground = !clamped;
    flags.globe_pan_mode = next_mode;
    COMMIT(
      "globe pan mode",
      mln_map_set_options(map, &flags, &completion.descriptor, NULL)
    );
    TEST_ASSERT_EQUAL_UINT32(next_mode, snapshot.camera_settings.globe_pan_mode);
    TEST_ASSERT_EQUAL(clamped, snapshot.view.viewport.center_clamped_to_ground);
    TEST_ASSERT_FALSE(snapshot.globe_rendering);
    TEST_ASSERT_EQUAL_MEMORY(
      &viewport.frustum_offset, &snapshot.view.viewport.frustum_offset,
      sizeof(viewport.frustum_offset)
    );
  }

  TEST_ASSERT_EQUAL_DOUBLE(2.5, snapshot.tile.lod_zoom_tolerance);
  mln_map_options tile = {.size = sizeof(mln_map_options)};
  tile.fields = MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA |
                MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE |
                MLN_MAP_OPTION_LOD_ZOOM_SHIFT;
  tile.prefetch_zoom_delta = 3;
  tile.lod_zoom_tolerance = 1.5;
  tile.lod_zoom_shift = -1.25;
  for (size_t pass = 0; pass < 2; pass += 1) {
    COMMIT(
      "tile options",
      mln_map_set_options(map, &tile, &completion.descriptor, NULL)
    );
    TEST_ASSERT_EQUAL_UINT32(
      tile.prefetch_zoom_delta, snapshot.tile.prefetch_zoom_delta
    );
    TEST_ASSERT_EQUAL_DOUBLE(
      tile.lod_zoom_tolerance, snapshot.tile.lod_zoom_tolerance
    );
    TEST_ASSERT_EQUAL_DOUBLE(tile.lod_zoom_shift, snapshot.tile.lod_zoom_shift);
    tile.fields = MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE;
    tile.lod_zoom_tolerance = 0.0;
  }

  mln_map_options camera_projection = {.size = sizeof(mln_map_options)};
  camera_projection.fields = MLN_MAP_OPTION_CAMERA_PROJECTION;
  camera_projection.camera_projection = (mln_camera_projection){
    .kind = MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
    .data.oblique = {.height_offset = {.x = 0.25, .y = -0.125}},
  };
  for (size_t pass = 0; pass < 2; pass += 1) {
    COMMIT(
      "camera projection",
      mln_map_set_options(map, &camera_projection, &completion.descriptor, NULL)
    );
    TEST_ASSERT_EQUAL_UINT32(
      camera_projection.camera_projection.kind,
      snapshot.view.viewport.camera_projection.kind
    );
    if (pass == 0) {
      TEST_ASSERT_EQUAL_DOUBLE(
        0.25, snapshot.view.viewport.camera_projection.data.oblique.height_offset.x
      );
      TEST_ASSERT_EQUAL_DOUBLE(
        -0.125, snapshot.view.viewport.camera_projection.data.oblique.height_offset.y
      );
    }
    camera_projection.camera_projection = (mln_camera_projection){
      .kind = MLN_CAMERA_PROJECTION_KIND_PERSPECTIVE,
    };
  }

  // Free-camera orientation rotates freely once bearing is unconstrained.
  mln_map_options free_bearing = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_BEARING_LIMIT,
    .bearing_limit = {.kind = MLN_BEARING_LIMIT_KIND_FREE},
  };
  COMMIT(
    "free bearing before orientation",
    mln_map_set_options(map, &free_bearing, &completion.descriptor, NULL)
  );
  // MapLibre renormalizes the altitude of a free-camera position, so only the
  // ground position round-trips. The orientation is a quarter turn about the
  // vertical axis.
  mln_free_camera_options free_camera = {
    .size = sizeof(mln_free_camera_options)
  };
  free_camera.fields = MLN_FREE_CAMERA_OPTION_POSITION;
  free_camera.position = (mln_vec3){.x = 0.25, .y = 0.25, .z = 0.5};
  COMMIT(
    "free camera position", mln_map_set_free_camera_options(
                              map, &free_camera, &completion.descriptor, NULL
                            )
  );
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 0.25, snapshot.free_camera.position.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 0.25, snapshot.free_camera.position.y);
  TEST_ASSERT_GREATER_THAN_DOUBLE(0.0, snapshot.free_camera.position.z);
  free_camera.fields = MLN_FREE_CAMERA_OPTION_ORIENTATION;
  free_camera.orientation =
    (mln_quaternion){0.0, 0.0, 0.7071067811865476, 0.7071067811865476};
  COMMIT(
    "free camera orientation", mln_map_set_free_camera_options(
                                 map, &free_camera, &completion.descriptor, NULL
                               )
  );
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 0.0, snapshot.free_camera.orientation.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 0.0, snapshot.free_camera.orientation.y);
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, free_camera.orientation.z, snapshot.free_camera.orientation.z
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, free_camera.orientation.w, snapshot.free_camera.orientation.w
  );

  mln_map_options bounds = {.size = sizeof(mln_map_options)};
  bounds.fields = MLN_MAP_OPTION_MIN_ZOOM | MLN_MAP_OPTION_MAX_ZOOM |
                  MLN_MAP_OPTION_MIN_PITCH | MLN_MAP_OPTION_MAX_PITCH |
                  MLN_MAP_OPTION_BEARING_LIMIT;
  bounds.min_zoom = 2.0;
  bounds.max_zoom = 15.0;
  bounds.min_pitch = 10.0;
  bounds.max_pitch = (mln_pitch_limit){
    .kind = MLN_PITCH_LIMIT_KIND_FIXED,
    .data.fixed = 45.0,
  };
  bounds.bearing_limit = (mln_bearing_limit){
    .kind = MLN_BEARING_LIMIT_KIND_LOCKED_BELOW,
    .data.locked_below = {.min_zoom = 6.0, .bearing = 15.0},
  };
  COMMIT(
    "zoom, pitch, and bearing limits",
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_DOUBLE(2.0, snapshot.camera_settings.min_zoom);
  TEST_ASSERT_EQUAL_DOUBLE(15.0, snapshot.camera_settings.max_zoom);
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 10.0, snapshot.camera_settings.min_pitch);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_PITCH_LIMIT_KIND_FIXED, snapshot.camera_settings.max_pitch.kind
  );
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 45.0, snapshot.camera_settings.max_pitch.data.fixed);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_BEARING_LIMIT_KIND_LOCKED_BELOW, snapshot.camera_settings.bearing.kind
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 6.0, snapshot.camera_settings.bearing.data.locked_below.min_zoom
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 15.0, snapshot.camera_settings.bearing.data.locked_below.bearing
  );
  bounds.fields = MLN_MAP_OPTION_MAX_PITCH | MLN_MAP_OPTION_BEARING_LIMIT;
  bounds.max_pitch = (mln_pitch_limit){
    .kind = MLN_PITCH_LIMIT_KIND_CURVE,
    .data.curve =
      {.low_zoom = 4.0,
       .high_zoom = 14.0,
       .low_pitch = 10.0,
       .high_pitch = 55.0,
       .curve = {0.25, 0.1, 0.25, 1.0}},
  };
  bounds.bearing_limit = (mln_bearing_limit){
    .kind = MLN_BEARING_LIMIT_KIND_LOCKED,
    .data.locked = 90.0,
  };
  COMMIT(
    "curved pitch and locked bearing",
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(
    MLN_PITCH_LIMIT_KIND_CURVE, snapshot.camera_settings.max_pitch.kind
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 4.0, snapshot.camera_settings.max_pitch.data.curve.low_zoom
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 14.0, snapshot.camera_settings.max_pitch.data.curve.high_zoom
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 10.0, snapshot.camera_settings.max_pitch.data.curve.low_pitch
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 55.0, snapshot.camera_settings.max_pitch.data.curve.high_pitch
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.25, snapshot.camera_settings.max_pitch.data.curve.curve.x1
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.1, snapshot.camera_settings.max_pitch.data.curve.curve.y1
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.25, snapshot.camera_settings.max_pitch.data.curve.curve.x2
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 1.0, snapshot.camera_settings.max_pitch.data.curve.curve.y2
  );
  TEST_ASSERT_EQUAL_UINT32(
    MLN_BEARING_LIMIT_KIND_LOCKED, snapshot.camera_settings.bearing.kind
  );
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 90.0, snapshot.camera_settings.bearing.data.locked);
  bounds.fields = MLN_MAP_OPTION_BEARING_LIMIT;
  bounds.bearing_limit = (mln_bearing_limit){
    .kind = MLN_BEARING_LIMIT_KIND_FREE,
  };
  COMMIT(
    "free bearing",
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(
    MLN_BEARING_LIMIT_KIND_FREE, snapshot.camera_settings.bearing.kind
  );
  // Default elasticity is enabled on a fresh map.
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.75, snapshot.camera_settings.elasticity.zoom.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 12.0, snapshot.camera_settings.elasticity.pitch.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 15.0, snapshot.camera_settings.elasticity.bearing.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 120.0, snapshot.camera_settings.elasticity.pan.max_overscroll
  );
  bounds.fields = MLN_MAP_OPTION_ELASTICITY;
  bounds.elasticity = (mln_camera_elasticity){
    .zoom =
      {.max_overscroll = 0.5,
       .resistance = 0.6,
       .response_ms = 280,
       .damping_ratio = 0.9},
    .pitch =
      {.max_overscroll = 8.0,
       .resistance = 0.4,
       .response_ms = 350,
       .damping_ratio = 1.0},
    .bearing = {0},
    .pan =
      {.max_overscroll = 90.0,
       .resistance = 0.5,
       .response_ms = 300,
       .damping_ratio = 1.0},
  };
  COMMIT(
    "custom elasticity",
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.5, snapshot.camera_settings.elasticity.zoom.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.6, snapshot.camera_settings.elasticity.zoom.resistance
  );
  TEST_ASSERT_EQUAL_UINT64(280, snapshot.camera_settings.elasticity.zoom.response_ms);
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.9, snapshot.camera_settings.elasticity.zoom.damping_ratio
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 8.0, snapshot.camera_settings.elasticity.pitch.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 0.0, snapshot.camera_settings.elasticity.bearing.max_overscroll
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 90.0, snapshot.camera_settings.elasticity.pan.max_overscroll
  );
  bounds.fields = MLN_MAP_OPTION_BOUNDS;
  bounds.bounds = (mln_lat_lng_bounds){{-45.0, -120.0}, {45.0, 120.0}};
  COMMIT(
    "geographic bounds",
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_FALSE(snapshot.camera_settings.unbounded);
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, -45.0, snapshot.camera_settings.bounds.southwest.latitude
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, -120.0, snapshot.camera_settings.bounds.southwest.longitude
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 45.0, snapshot.camera_settings.bounds.northeast.latitude
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, 120.0, snapshot.camera_settings.bounds.northeast.longitude
  );
  bounds.fields = MLN_MAP_OPTION_UNBOUNDED;
  COMMIT(
    "unbounded", mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  TEST_ASSERT_TRUE(snapshot.camera_settings.unbounded);

  const uint64_t camera_events = MLN_RUNTIME_EVENT_FLAG_MAP_CAMERA_DID_CHANGE |
                                 MLN_RUNTIME_EVENT_FLAG_MAP_STYLE_LOADED;
  COMMIT(
    "event mask", mln_map_set_options(
                    map,
                    &(mln_map_options){
                      .size = sizeof(mln_map_options),
                      .fields = MLN_MAP_OPTION_EVENT_MASK,
                      .event_mask = camera_events
                    },
                    &completion.descriptor, NULL
                  )
  );
  TEST_ASSERT_EQUAL_UINT64(camera_events, snapshot.event_mask);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static mln_status submit_options_row(
  void* context, const void* descriptor, mln_diagnostic* diagnostic
) {
  const mln_completion discard = mln_test_discard_completion();
  return mln_map_set_options(
    *(const mln_map*)context, descriptor, &discard, diagnostic
  );
}

static void options_undersized(void* descriptor) {
  ((mln_map_options*)descriptor)->size -= 1;
}
static void options_unknown_field(void* descriptor) {
  ((mln_map_options*)descriptor)->fields = UINT32_C(1) << 31;
}
static void options_bad_north(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_NORTH_ORIENTATION;
  options->north_orientation = MLN_NORTH_ORIENTATION_LEFT + 1;
}
static void options_negative_padding(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_PADDING;
  options->padding.bottom = -1.0;
}
static void options_bad_padding_keep(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_PADDING | MLN_MAP_OPTION_PADDING_KEEP;
  options->padding_keep = MLN_PADDING_KEEP_PICTURE + 1;
}
// A padding without its keep mode's bit doesn't read the keep mode.
static void options_padding_without_keep(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_PADDING;
  options->padding_keep = MLN_PADDING_KEEP_PICTURE + 1;
}
static void options_infinite_offset(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_FRUSTUM_OFFSET;
  options->frustum_offset.bottom = INFINITY;
}
static void options_negative_offset(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_FRUSTUM_OFFSET;
  options->frustum_offset.left = -1.0;
}
static void options_prefetch_past_a_byte(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_PREFETCH_ZOOM_DELTA;
  options->prefetch_zoom_delta = 256;
}
static void options_nan_lod_zoom_shift(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_LOD_ZOOM_SHIFT;
  options->lod_zoom_shift = NAN;
}
static void options_negative_lod_zoom_tolerance(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE;
  options->lod_zoom_tolerance = -1.0;
}
static void options_bounds_and_unbounded(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_BOUNDS | MLN_MAP_OPTION_UNBOUNDED;
  options->bounds = (mln_lat_lng_bounds){{-1.0, -1.0}, {1.0, 1.0}};
}
static void options_nan_oblique_offset(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_CAMERA_PROJECTION;
  options->camera_projection = (mln_camera_projection){
    .kind = MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
    .data.oblique = {.height_offset = {.x = NAN, .y = 0.0}},
  };
}
static void options_unknown_camera_projection(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_CAMERA_PROJECTION;
  options->camera_projection.kind = MLN_CAMERA_PROJECTION_KIND_OBLIQUE + 1;
}
static void options_unknown_event(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_EVENT_MASK;
  options->event_mask = UINT64_C(1) << 63;
}
static void options_easing_past_the_unit_square(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_TRANSITION_EASING;
  options->transition_easing = (mln_unit_bezier){1.5, 0.0, 0.5, 1.0};
}
static void options_clear_color_out_of_range(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_CLEAR_COLOR;
  options->clear_color = (mln_color){0.25f, 0.5f, 1.5f, 1.0f};
}
static void options_nan_clear_color(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_CLEAR_COLOR;
  options->clear_color = (mln_color){NAN, 0.0f, 0.0f, 1.0f};
}
static void options_unknown_pitch_limit_kind(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_MAX_PITCH;
  options->max_pitch.kind = MLN_PITCH_LIMIT_KIND_CURVE + 1;
}
static void options_inverted_pitch_curve_zooms(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_MAX_PITCH;
  options->max_pitch = (mln_pitch_limit){
    .kind = MLN_PITCH_LIMIT_KIND_CURVE,
    .data.curve =
      {.low_zoom = 10.0,
       .high_zoom = 10.0,
       .low_pitch = 0.0,
       .high_pitch = 60.0,
       .curve = {0.42, 0.0, 0.58, 1.0}},
  };
}
static void options_inverted_pitch_curve_pitches(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_MAX_PITCH;
  options->max_pitch = (mln_pitch_limit){
    .kind = MLN_PITCH_LIMIT_KIND_CURVE,
    .data.curve =
      {.low_zoom = 3.0,
       .high_zoom = 16.0,
       .low_pitch = 45.0,
       .high_pitch = 30.0,
       .curve = {0.42, 0.0, 0.58, 1.0}},
  };
}
static void options_unknown_bearing_limit_kind(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_BEARING_LIMIT;
  options->bearing_limit.kind = MLN_BEARING_LIMIT_KIND_LOCKED_BELOW + 1;
}
static void options_nan_bearing_limit(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_BEARING_LIMIT;
  options->bearing_limit = (mln_bearing_limit){
    .kind = MLN_BEARING_LIMIT_KIND_LOCKED,
    .data.locked = NAN,
  };
}
static void options_unknown_globe_pan_mode(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_GLOBE_PAN_MODE;
  options->globe_pan_mode = MLN_GLOBE_PAN_MODE_TRACKBALL + 1;
}
static void dummy_transition_end(
  void* user_data, const mln_camera_transition_end* end
) {
  (void)user_data;
  (void)end;
}
static void options_bounds_animation_with_end_handler(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_BOUNDS_ANIMATION;
  options->bounds_animation = (mln_animation_options){
    .fields = MLN_ANIMATION_OPTION_DURATION,
    .duration_ms = 200.0,
    .end_handler = {.callback = dummy_transition_end},
  };
}
static void options_negative_elasticity_overscroll(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_ELASTICITY;
  options->elasticity.zoom = (mln_axis_elasticity){
    .max_overscroll = -0.5,
    .resistance = 0.5,
    .response_ms = 320,
    .damping_ratio = 1.0,
  };
}
static void options_zero_elasticity_response(void* descriptor) {
  mln_map_options* options = descriptor;
  options->fields = MLN_MAP_OPTION_ELASTICITY;
  options->elasticity.pitch = (mln_axis_elasticity){
    .max_overscroll = 10.0,
    .resistance = 0.5,
    .response_ms = 0,
    .damping_ratio = 1.0,
  };
}

static const mln_test_validation_case options_cases[] = {
  {"undersized", options_undersized, MLN_STATUS_INVALID_ARGUMENT,
   "size is too small"},
  {"unknown field", options_unknown_field, MLN_STATUS_INVALID_ARGUMENT,
   "unknown bits"},
  {"north orientation out of range", options_bad_north,
   MLN_STATUS_INVALID_ARGUMENT, "north_orientation is invalid"},
  {"negative padding", options_negative_padding, MLN_STATUS_INVALID_ARGUMENT,
   "padding values must be finite and greater than or equal to 0"},
  {"padding keep out of range", options_bad_padding_keep,
   MLN_STATUS_INVALID_ARGUMENT, "padding_keep is invalid"},
  {"padding without its keep mode", options_padding_without_keep,
   MLN_STATUS_OK, NULL},
  {"infinite frustum offset", options_infinite_offset,
   MLN_STATUS_INVALID_ARGUMENT, "must be finite"},
  {"negative frustum offset", options_negative_offset,
   MLN_STATUS_INVALID_ARGUMENT, "greater than or equal to 0"},
  {"prefetch delta past a byte", options_prefetch_past_a_byte,
   MLN_STATUS_INVALID_ARGUMENT, "at most 255"},
  {"NaN lod zoom shift", options_nan_lod_zoom_shift,
   MLN_STATUS_INVALID_ARGUMENT, "must be finite"},
  {"negative lod zoom tolerance", options_negative_lod_zoom_tolerance,
   MLN_STATUS_INVALID_ARGUMENT, "not negative"},
  {"bounds and unbounded", options_bounds_and_unbounded,
   MLN_STATUS_INVALID_ARGUMENT, "mutually exclusive"},
  {"NaN oblique height offset", options_nan_oblique_offset,
   MLN_STATUS_INVALID_ARGUMENT, "must be finite"},
  {"unknown camera projection", options_unknown_camera_projection,
   MLN_STATUS_INVALID_ARGUMENT, "is invalid"},
  {"unknown event", options_unknown_event, MLN_STATUS_INVALID_ARGUMENT,
   "unknown bits"},
  {"easing past the unit square", options_easing_past_the_unit_square,
   MLN_STATUS_INVALID_ARGUMENT, "transition_easing"},
  {"clear color out of range", options_clear_color_out_of_range,
   MLN_STATUS_INVALID_ARGUMENT, "clear_color"},
  {"NaN clear color", options_nan_clear_color, MLN_STATUS_INVALID_ARGUMENT,
   "clear_color"},
  {"unknown pitch limit kind", options_unknown_pitch_limit_kind,
   MLN_STATUS_INVALID_ARGUMENT, "max_pitch kind"},
  {"inverted pitch curve zooms", options_inverted_pitch_curve_zooms,
   MLN_STATUS_INVALID_ARGUMENT, "low_zoom must be less than high_zoom"},
  {"inverted pitch curve pitches", options_inverted_pitch_curve_pitches,
   MLN_STATUS_INVALID_ARGUMENT, "low_pitch must be at most high_pitch"},
  {"unknown bearing limit kind", options_unknown_bearing_limit_kind,
   MLN_STATUS_INVALID_ARGUMENT, "bearing_limit kind"},
  {"NaN bearing limit", options_nan_bearing_limit, MLN_STATUS_INVALID_ARGUMENT,
   "must be finite"},
  {"unknown globe pan mode", options_unknown_globe_pan_mode,
   MLN_STATUS_INVALID_ARGUMENT, "globe_pan_mode is invalid"},
  {"bounds animation with end handler",
   options_bounds_animation_with_end_handler, MLN_STATUS_INVALID_ARGUMENT,
   "does not support end_handler"},
  {"negative elasticity overscroll", options_negative_elasticity_overscroll,
   MLN_STATUS_INVALID_ARGUMENT, "max_overscroll must be finite"},
  {"zero elasticity response", options_zero_elasticity_response,
   MLN_STATUS_INVALID_ARGUMENT, "response_ms and damping_ratio must be positive"},
};

static void option_descriptors_reject_what_they_cannot_express(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  const mln_map_options options = {.size = sizeof(mln_map_options)};
  mln_test_run_validation_table(
    options_cases, sizeof(options_cases) / sizeof(*options_cases), &options,
    sizeof(options), submit_options_row, &map
  );

  mln_completion discard = mln_test_discard_completion();
  MLN_TEST_INVALID(mln_map_set_options(map, NULL, &discard, NULL));

  // A rejected command publishes nothing, so the snapshot keeps the defaults.
  MLN_TEST_OK(mln_test_map_fence(map));
  const mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_NORTH_ORIENTATION_UP, snapshot.view.viewport.north_orientation
  );
  TEST_ASSERT_EQUAL_DOUBLE(2.5, snapshot.tile.lod_zoom_tolerance);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A limit that the map rejects when the command applies fails the whole
// command, so the settings beside it keep their values.
static void a_rejected_limit_leaves_the_other_settings_as_they_were(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  MLN_TEST_AWAIT_OK(mln_map_set_options(
    map,
    &(mln_map_options){
      .size = sizeof(mln_map_options),
      .fields = MLN_MAP_OPTION_MIN_ZOOM,
      .min_zoom = 5.0
    },
    &completion.descriptor, NULL
  ));
  const mln_map_snapshot before = read_snapshot(map);

  // The maximum zoom alone is valid, so only the map sees that it falls below
  // the minimum zoom.
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "minimum zoom",
    mln_map_set_options(
      map,
      &(mln_map_options){
        .size = sizeof(mln_map_options),
        .fields = MLN_MAP_OPTION_MAX_ZOOM | MLN_MAP_OPTION_NORTH_ORIENTATION |
                  MLN_MAP_OPTION_LOD_ZOOM_TOLERANCE |
                  MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS,
        .max_zoom = 3.0,
        .north_orientation = MLN_NORTH_ORIENTATION_RIGHT,
        .lod_zoom_tolerance = 0.0,
        .enable_placement_transitions = false
      },
      &completion.descriptor, NULL
    )
  );

  MLN_TEST_OK(mln_test_map_fence(map));
  const mln_map_snapshot after = read_snapshot(map);
  TEST_ASSERT_EQUAL_DOUBLE(before.camera_settings.max_zoom, after.camera_settings.max_zoom);
  TEST_ASSERT_EQUAL_UINT32(
    MLN_NORTH_ORIENTATION_UP, after.view.viewport.north_orientation
  );
  TEST_ASSERT_EQUAL_DOUBLE(2.5, after.tile.lod_zoom_tolerance);
  TEST_ASSERT_TRUE(after.transitions.enable_placement_transitions);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A command that sets the limits or what decides the lowest zoom checks the
// limits against the viewport it sets, not the one the map had; other viewport
// settings check nothing. Each map takes a maximum zoom of 1 at 256 pixels
// tall, then grows to 1536 pixels, where the world's height shows at zoom
// log2(1536 / 512), so the height constraint rules that maximum out.
static void limits_are_checked_against_the_viewport_their_command_sets(void) {
  static const struct {
    const char* label;
    mln_constrain_mode initial_mode;
    uint32_t fields;
    mln_constrain_mode requested_mode;
    mln_status expected;
    mln_constrain_mode expected_mode;
  } rows[] = {
    {"lifting the constraint", MLN_CONSTRAIN_MODE_HEIGHT_ONLY,
     MLN_MAP_OPTION_CONSTRAIN_MODE | MLN_MAP_OPTION_MAX_ZOOM,
     MLN_CONSTRAIN_MODE_NONE, MLN_STATUS_OK, MLN_CONSTRAIN_MODE_NONE},
    {"imposing the constraint", MLN_CONSTRAIN_MODE_NONE,
     MLN_MAP_OPTION_CONSTRAIN_MODE | MLN_MAP_OPTION_MAX_ZOOM,
     MLN_CONSTRAIN_MODE_HEIGHT_ONLY, MLN_STATUS_INVALID_ARGUMENT,
     MLN_CONSTRAIN_MODE_NONE},
    {"a frustum offset under limits the resize outgrew",
     MLN_CONSTRAIN_MODE_HEIGHT_ONLY, MLN_MAP_OPTION_FRUSTUM_OFFSET,
     MLN_CONSTRAIN_MODE_NONE, MLN_STATUS_OK, MLN_CONSTRAIN_MODE_HEIGHT_ONLY},
  };
  mln_runtime runtime = mln_test_create_runtime();
  for (size_t index = 0; index < sizeof(rows) / sizeof(rows[0]); index += 1) {
    const char* label = rows[index].label;
    mln_map_create_options create = mln_test_map_options();
    create.initial_extent.height = 256;
    mln_map map = mln_test_create_map_with_options(runtime, &create);
    MLN_TEST_AWAIT_OK(mln_map_set_options(
      map,
      &(mln_map_options){
        .size = sizeof(mln_map_options),
        .fields = MLN_MAP_OPTION_CONSTRAIN_MODE | MLN_MAP_OPTION_MAX_ZOOM,
        .constrain_mode = rows[index].initial_mode,
        .max_zoom = 1.0
      },
      &completion.descriptor, NULL
    ));
    MLN_TEST_AWAIT_OK(mln_map_resize(
      map,
      (mln_logical_extent){
        .width = create.initial_extent.width,
        .height = 1536,
        .scale_factor = 1.0
      },
      &completion.descriptor, NULL
    ));

    MLN_TEST_AWAIT_COMMAND(
      rows[index].expected,
      mln_map_set_options(
        map,
        &(mln_map_options){
          .size = sizeof(mln_map_options),
          .fields = rows[index].fields,
          .constrain_mode = rows[index].requested_mode,
          .frustum_offset = {.top = 8.0},
          .max_zoom = 1.0
        },
        &completion.descriptor, NULL
      )
    );

    MLN_TEST_OK_MESSAGE(mln_test_map_fence(map), label);
    const mln_map_snapshot after = read_snapshot(map);
    TEST_ASSERT_EQUAL_DOUBLE_MESSAGE(1.0, after.camera_settings.max_zoom, label);
    TEST_ASSERT_EQUAL_UINT32_MESSAGE(
      rows[index].expected_mode, after.camera_settings.constrain_mode, label
    );
    const bool offset_applied =
      (rows[index].fields & MLN_MAP_OPTION_FRUSTUM_OFFSET) != 0;
    TEST_ASSERT_EQUAL_DOUBLE_MESSAGE(
      offset_applied ? 8.0 : 0.0, after.view.viewport.frustum_offset.top, label
    );
    mln_test_destroy_map(map);
  }
  mln_test_destroy_runtime(runtime);
}

static mln_screen_point pixel_of(mln_map map, mln_lat_lng coordinate) {
  mln_projected_point projected = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, NULL, &coordinate, 1, &projected, NULL)
  );
  return projected.point;
}

// Sets the padding, and the keep mode when `keep` isn't null.
static void set_padding_keeping(
  mln_map map, mln_edge_insets padding, const mln_padding_keep* keep
) {
  mln_map_options options = {.size = sizeof(mln_map_options)};
  options.fields = MLN_MAP_OPTION_PADDING;
  options.padding = padding;
  if (keep != NULL) {
    options.fields |= MLN_MAP_OPTION_PADDING_KEEP;
    options.padding_keep = *keep;
  }
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &options, &completion.descriptor, NULL)
  );
}

// A change of the padding without a keep mode keeps the center's location,
// which then draws at the new focal point. Keeping the picture instead leaves
// every location where it drew, and the one at the new focal point becomes
// the center.
static void a_padding_change_keeps_the_center_or_the_picture(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_camera_update update = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)}
  };
  update.camera.fields = MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM;
  update.camera.center = (mln_lat_lng){.latitude = 37.0, .longitude = -122.0};
  update.camera.zoom = 10.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );
  const mln_lat_lng center = update.camera.center;

  // The map is 64 pixels square, so a sheet over its lower half moves the
  // focal point to (32, 16).
  const mln_edge_insets sheet = {.bottom = 32.0};
  set_padding_keeping(map, sheet, NULL);
  mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_MEMORY(
    &sheet, &snapshot.view.viewport.padding, sizeof(sheet)
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, center.latitude, snapshot.view.camera.center.latitude
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, center.longitude, snapshot.view.camera.center.longitude
  );
  mln_screen_point drawn = pixel_of(map, center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 32.0, drawn.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 16.0, drawn.y);

  const mln_padding_keep picture = MLN_PADDING_KEEP_PICTURE;
  set_padding_keeping(map, (mln_edge_insets){0}, &picture);
  snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_DOUBLE(0.0, snapshot.view.viewport.padding.bottom);
  drawn = pixel_of(map, center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 32.0, drawn.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 16.0, drawn.y);
  TEST_ASSERT_LESS_THAN_DOUBLE(
    center.latitude, snapshot.view.camera.center.latitude
  );
  const mln_screen_point new_center =
    pixel_of(map, snapshot.view.camera.center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 32.0, new_center.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 32.0, new_center.y);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void map_extent_snapshot_tracks_resize_and_scale_factor(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map_create_options options = mln_test_map_options();
  options.initial_extent.width = 512;
  options.initial_extent.scale_factor = 1.1;
  mln_map map = mln_test_create_map_with_options(runtime, &options);

  mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_UINT32(512, snapshot.view.extent.width);
  TEST_ASSERT_EQUAL_UINT32(256, snapshot.view.extent.height);
  TEST_ASSERT_EQUAL_DOUBLE(1.1, snapshot.view.extent.scale_factor);
  const uint64_t initial_generation = snapshot.generation;

  MLN_TEST_AWAIT_OK(mln_map_resize(
    map, (mln_logical_extent){.width = 96, .height = 48, .scale_factor = 2.0},
    &completion.descriptor, NULL
  ));
  MLN_TEST_OK(mln_test_map_fence(map));
  snapshot = read_snapshot(map);
  TEST_ASSERT_GREATER_THAN_UINT64(initial_generation, snapshot.generation);
  TEST_ASSERT_EQUAL_UINT32(96, snapshot.view.extent.width);
  TEST_ASSERT_EQUAL_UINT32(48, snapshot.view.extent.height);
  TEST_ASSERT_EQUAL_DOUBLE(2.0, snapshot.view.extent.scale_factor);

  const uint64_t render_update = snapshot.latest_render_update_generation;
  MLN_TEST_AWAIT_OK(mln_map_resize(
    map, (mln_logical_extent){.width = 96, .height = 48, .scale_factor = 2.0},
    &completion.descriptor, NULL
  ));
  MLN_TEST_OK(mln_test_map_fence(map));
  snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_UINT64(
    render_update, snapshot.latest_render_update_generation
  );

  // A rejected resize leaves the size and the scale factor as they were.
  const mln_logical_extent invalid[] = {
    {.width = 0, .height = 48, .scale_factor = 2.0},
    {.width = 96, .height = 48, .scale_factor = 0.0},
    {.width = 96, .height = 48, .scale_factor = -1.0},
    {.width = 96, .height = 48, .scale_factor = NAN},
    {.width = 96, .height = 48, .scale_factor = INFINITY},
  };
  for (size_t index = 0; index < sizeof(invalid) / sizeof(invalid[0]);
       index += 1) {
    mln_completion rejected = mln_test_discard_completion();
    MLN_TEST_INVALID(mln_map_resize(map, invalid[index], &rejected, NULL));
  }
  MLN_TEST_OK(mln_test_map_fence(map));
  snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_UINT32(96, snapshot.view.extent.width);
  TEST_ASSERT_EQUAL_DOUBLE(2.0, snapshot.view.extent.scale_factor);

  MLN_TEST_INVALID(mln_map_get_snapshot(MLN_HANDLE_NULL, &snapshot, NULL));
  mln_map_snapshot undersized = {.size = sizeof(mln_map_snapshot) - 1};
  MLN_TEST_INVALID(mln_map_get_snapshot(map, &undersized, NULL));
  MLN_TEST_INVALID(mln_map_get_snapshot(map, NULL, NULL));
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The transition settings are the map's, so a style that loads keeps them.
static void transition_settings_read_back_and_outlast_a_style_load(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_TRUE(snapshot.transitions.enable_placement_transitions);
  TEST_ASSERT_EQUAL_DOUBLE(0.65, snapshot.transitions.easing.x1);
  TEST_ASSERT_EQUAL_DOUBLE(0.35, snapshot.transitions.easing.x2);

  const mln_map_options transitions = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_TRANSITION_EASING |
              MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS,
    .transition_easing = {.x1 = 0.0, .y1 = 0.0, .x2 = 0.25, .y2 = 1.0},
    .enable_placement_transitions = false,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &transitions, &completion.descriptor, NULL)
  );
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  snapshot = read_snapshot(map);
  TEST_ASSERT_FALSE(snapshot.transitions.enable_placement_transitions);
  TEST_ASSERT_EQUAL_DOUBLE(0.0, snapshot.transitions.easing.x1);
  TEST_ASSERT_EQUAL_DOUBLE(0.25, snapshot.transitions.easing.x2);
  TEST_ASSERT_EQUAL_DOUBLE(1.0, snapshot.transitions.easing.y2);

  // Settings that the options don't set keep their values.
  const mln_map_options placement = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS,
    .enable_placement_transitions = true,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &placement, &completion.descriptor, NULL)
  );
  snapshot = read_snapshot(map);
  TEST_ASSERT_TRUE(snapshot.transitions.enable_placement_transitions);
  TEST_ASSERT_EQUAL_DOUBLE(0.25, snapshot.transitions.easing.x2);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The clear color is the map's, defaults to transparent, and outlasts a style
// load and unrelated option changes.
static void clear_color_reads_back_and_outlasts_a_style_load(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, snapshot.clear_color.r);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, snapshot.clear_color.g);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, snapshot.clear_color.b);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, snapshot.clear_color.a);

  const mln_map_options clear = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_CLEAR_COLOR,
    .clear_color = {.r = 0.25f, .g = 0.5f, .b = 0.75f, .a = 1.0f},
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &clear, &completion.descriptor, NULL)
  );
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_FLOAT(0.25f, snapshot.clear_color.r);
  TEST_ASSERT_EQUAL_FLOAT(0.5f, snapshot.clear_color.g);
  TEST_ASSERT_EQUAL_FLOAT(0.75f, snapshot.clear_color.b);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, snapshot.clear_color.a);

  // Unrelated option changes keep the clear color.
  const mln_map_options unrelated = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_ENABLE_PLACEMENT_TRANSITIONS,
    .enable_placement_transitions = false,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &unrelated, &completion.descriptor, NULL)
  );
  snapshot = read_snapshot(map);
  TEST_ASSERT_EQUAL_FLOAT(0.25f, snapshot.clear_color.r);
  TEST_ASSERT_EQUAL_FLOAT(0.5f, snapshot.clear_color.g);
  TEST_ASSERT_EQUAL_FLOAT(0.75f, snapshot.clear_color.b);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, snapshot.clear_color.a);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void antialiasing_sample_count_reads_back_from_create_and_set_options(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map default_map = mln_test_create_map(runtime);
  TEST_ASSERT_EQUAL_UINT32(
    1u, read_snapshot(default_map).antialiasing_sample_count
  );
  mln_test_destroy_map(default_map);

  const mln_map_create_options create = {
    .size = sizeof(mln_map_create_options),
    .fields = MLN_MAP_CREATE_OPTION_ANTIALIASING_SAMPLE_COUNT,
    .initial_extent = {.width = 64, .height = 64, .scale_factor = 1.0},
    .map_mode = MLN_MAP_MODE_STATIC,
    .antialiasing_sample_count = 4u,
  };
  mln_map map = MLN_HANDLE_NULL;
  MLN_TEST_AWAIT_OK(mln_runtime_create_map(
    runtime, &create, &map, &completion.descriptor, NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(4u, read_snapshot(map).antialiasing_sample_count);

  const mln_map_options disable = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_ANTIALIASING_SAMPLE_COUNT,
    .antialiasing_sample_count = 0u,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &disable, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(1u, read_snapshot(map).antialiasing_sample_count);

  const mln_map_options enable = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_ANTIALIASING_SAMPLE_COUNT,
    .antialiasing_sample_count = 4u,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &enable, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL_UINT32(4u, read_snapshot(map).antialiasing_sample_count);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void resizes_apply_in_order_and_the_last_sets_the_extent(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  mln_test_completion first = mln_test_completion_default(0);
  mln_test_completion last = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_resize(
    map, (mln_logical_extent){.width = 96, .height = 48, .scale_factor = 1.0},
    &first.descriptor, NULL
  ));
  MLN_TEST_OK(mln_map_resize(
    map, (mln_logical_extent){.width = 64, .height = 32, .scale_factor = 1.0},
    &last.descriptor, NULL
  ));

  MLN_TEST_OK(mln_test_completion_finish(&first));
  const uint64_t earlier = mln_test_completion_generation(&first);
  mln_test_completion_destroy(&first);

  MLN_TEST_OK(mln_test_completion_finish(&last));
  const uint64_t committed = mln_test_completion_generation(&last);
  mln_test_completion_destroy(&last);
  TEST_ASSERT_GREATER_THAN_UINT64(earlier, committed);

  const mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_GREATER_OR_EQUAL_UINT64(committed, snapshot.generation);
  TEST_ASSERT_EQUAL_UINT32(64, snapshot.view.extent.width);
  TEST_ASSERT_EQUAL_UINT32(32, snapshot.view.extent.height);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

enum { submitting_threads = 4, commands_per_thread = 16 };

// What one submitting thread observed. The thread records rather than asserts,
// because an assertion must not unwind a thread the test did not start it on.
typedef struct submitter {
  mln_map map;
  mln_status statuses[commands_per_thread];
  uint64_t generations[commands_per_thread];
  uint64_t snapshot_generations[commands_per_thread];
} submitter;

static void submit_commands(void* argument) {
  submitter* state = argument;
  for (size_t index = 0; index < commands_per_thread; index += 1) {
    mln_test_completion completion = mln_test_completion_default(0);
    mln_status status = mln_map_cancel_camera_transitions(
      state->map, NULL, &completion.descriptor, NULL
    );
    if (status == MLN_STATUS_OK) {
      status = mln_test_completion_finish(&completion);
      state->generations[index] = mln_test_completion_generation(&completion);
    } else {
      completion.descriptor.release_user_data(completion.descriptor.user_data);
    }
    mln_test_completion_destroy(&completion);
    state->statuses[index] = status;
    mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
    if (mln_map_get_snapshot(state->map, &snapshot, NULL) == MLN_STATUS_OK) {
      state->snapshot_generations[index] = snapshot.generation;
    }
  }
}

static int compare_generations(const void* left, const void* right) {
  const uint64_t a = *(const uint64_t*)left;
  const uint64_t b = *(const uint64_t*)right;
  return (a > b) - (a < b);
}

static void generations_increase_across_submitting_threads(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  static submitter submitters[submitting_threads];
  mln_test_thread* threads[submitting_threads] = {0};
  for (size_t thread = 0; thread < submitting_threads; thread += 1) {
    submitters[thread] = (submitter){.map = map};
    threads[thread] =
      mln_test_thread_start(submit_commands, &submitters[thread]);
  }
  for (size_t thread = 0; thread < submitting_threads; thread += 1) {
    mln_test_thread_join(threads[thread]);
  }

  uint64_t all[submitting_threads * commands_per_thread];
  size_t count = 0;
  for (size_t thread = 0; thread < submitting_threads; thread += 1) {
    const submitter* state = &submitters[thread];
    for (size_t index = 0; index < commands_per_thread; index += 1) {
      MLN_TEST_OK(state->statuses[index]);
      TEST_ASSERT_GREATER_OR_EQUAL_UINT64(
        state->generations[index], state->snapshot_generations[index]
      );
      if (index > 0) {
        TEST_ASSERT_GREATER_THAN_UINT64(
          state->generations[index - 1], state->generations[index]
        );
      }
      all[count] = state->generations[index];
      count += 1;
    }
  }
  qsort(all, count, sizeof(*all), compare_generations);
  for (size_t index = 1; index < count; index += 1) {
    TEST_ASSERT_GREATER_THAN_UINT64(all[index - 1], all[index]);
  }
  TEST_ASSERT_GREATER_OR_EQUAL_UINT64(
    all[count - 1], read_snapshot(map).generation
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(every_option_command_round_trips_through_the_snapshot);
  RUN_TEST(option_descriptors_reject_what_they_cannot_express);
  RUN_TEST(a_rejected_limit_leaves_the_other_settings_as_they_were);
  RUN_TEST(limits_are_checked_against_the_viewport_their_command_sets);
  RUN_TEST(a_padding_change_keeps_the_center_or_the_picture);
  RUN_TEST(map_extent_snapshot_tracks_resize_and_scale_factor);
  RUN_TEST(transition_settings_read_back_and_outlast_a_style_load);
  RUN_TEST(clear_color_reads_back_and_outlasts_a_style_load);
  RUN_TEST(antialiasing_sample_count_reads_back_from_create_and_set_options);
  RUN_TEST(resizes_apply_in_order_and_the_last_sets_the_extent);
  RUN_TEST(generations_increase_across_submitting_threads);
}
