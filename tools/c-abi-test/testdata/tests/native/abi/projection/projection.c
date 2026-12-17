// Map view conversions and their coordinate, location info, and world-point
// queries, in the map's current view or in an explicit view.

#include <math.h>
#include <string.h>

#include "support/test_support.h"

static void set_projection_name(
  char dst[MLN_PROJECTION_NAME_CAPACITY], const char* name
) {
  memset(dst, 0, MLN_PROJECTION_NAME_CAPACITY);
  const size_t len = strlen(name);
  TEST_ASSERT_LESS_THAN_size_t(MLN_PROJECTION_NAME_CAPACITY, len);
  memcpy(dst, name, len);
}

static mln_screen_point projected_pixel(
  mln_map map, const mln_map_view* view, mln_lat_lng coordinate
) {
  mln_projected_point projected = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, view, &coordinate, 1, &projected, NULL)
  );
  return projected.point;
}

// Null view converts for the map's current view, agreeing with its snapshot's
// view. Without terrain it has no ground to read, and a released map rejects
// further conversions.
static void null_view_converts_for_the_maps_view(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_camera_update pitched = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)}
  };
  pitched.mode = MLN_CAMERA_UPDATE_MODE_JUMP;
  pitched.camera.fields = MLN_CAMERA_OPTION_ZOOM | MLN_CAMERA_OPTION_PITCH;
  pitched.camera.zoom = 4.0;
  pitched.camera.pitch = 50.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &pitched, &completion.descriptor, NULL)
  );

  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));

  const mln_lat_lng coordinates[] = {
    {.latitude = 0.0, .longitude = 0.0},
    {.latitude = 10.0, .longitude = 20.0},
    {.latitude = -5.0, .longitude = -8.0},
  };
  for (size_t index = 0; index < 3; index += 1) {
    const mln_screen_point expected =
      projected_pixel(map, &snapshot.view, coordinates[index]);
    const mln_screen_point actual =
      projected_pixel(map, NULL, coordinates[index]);
    TEST_ASSERT_DOUBLE_WITHIN(1e-9, expected.x, actual.x);
    TEST_ASSERT_DOUBLE_WITHIN(1e-9, expected.y, actual.y);
  }

  const mln_lat_lng origin = {.latitude = 0.0, .longitude = 0.0};
  mln_view_location_info info = {
    .size = sizeof(mln_view_location_info),
    .fields = MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION,
  };
  MLN_TEST_OK(mln_map_get_location_info(
    map, NULL, &origin, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, &info, NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(0, info.fields);
  mln_view_location_info undersized = {
    .size = sizeof(mln_view_location_info) - 1,
    .fields = MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION,
  };
  MLN_TEST_INVALID(mln_map_get_location_info(
    map, NULL, &origin, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, &undersized,
    NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, undersized.fields
  );
  MLN_TEST_INVALID(mln_map_get_location_info(
    map, NULL, &origin, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, NULL, NULL
  ));

  mln_test_destroy_map(map);
  mln_projected_point point = {0};
  MLN_TEST_INVALID_STATE(
    mln_map_pixels_for_lat_lngs(map, NULL, &origin, 1, &point, NULL)
  );
  MLN_TEST_INVALID_STATE(
    mln_map_pixels_for_lat_lngs(map, &snapshot.view, &origin, 1, &point, NULL)
  );
  MLN_TEST_INVALID_STATE(mln_map_get_location_info(
    map, NULL, &origin, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, &info, NULL
  ));
  mln_test_destroy_runtime(runtime);
}

static void conversions_follow_committed_extent_viewport_and_camera_projection(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot initial = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &initial, NULL));

  MLN_TEST_AWAIT_OK(mln_map_resize(
    map, (mln_logical_extent){512, 256, 1.0}, &completion.descriptor, NULL
  ));
  mln_map_options viewport = {.size = sizeof(mln_map_options)};
  viewport.fields = MLN_MAP_OPTION_PADDING | MLN_MAP_OPTION_NORTH_ORIENTATION |
                    MLN_MAP_OPTION_CAMERA_PROJECTION;
  viewport.padding = (mln_edge_insets){.top = 40.0, .left = 100.0};
  viewport.north_orientation = MLN_NORTH_ORIENTATION_RIGHT;
  viewport.camera_projection = (mln_camera_projection){
    .kind = MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
    .data.oblique = {.height_offset = {.x = 0.0, .y = -1.0}},
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &viewport, &completion.descriptor, NULL)
  );

  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
    snapshot.view.viewport.camera_projection.kind
  );
  TEST_ASSERT_EQUAL_MEMORY(
    &viewport.padding, &snapshot.view.viewport.padding,
    sizeof(viewport.padding)
  );

  const mln_lat_lng center = snapshot.view.camera.center;
  // The center draws at the focal point, the middle of the visible area, at
  // (306, 148), in oblique mode as in perspective.
  const mln_screen_point centered = projected_pixel(map, &snapshot.view, center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 306.0, centered.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 148.0, centered.y);
  // With a raised center altitude at 0 pitch, perspective keeps sea level at
  // the focal point while oblique (height_offset (0, -1)) shifts sea level
  // downward.
  mln_map_view raised = snapshot.view;
  raised.camera.center_altitude = 1000000.0;
  const mln_screen_point oblique_raised = projected_pixel(map, &raised, center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, centered.x, oblique_raised.x);
  TEST_ASSERT_GREATER_THAN_DOUBLE(centered.y + 1.0, oblique_raised.y);
  raised.viewport.camera_projection = (mln_camera_projection){
    .kind = MLN_CAMERA_PROJECTION_KIND_PERSPECTIVE,
  };
  const mln_screen_point perspective_raised =
    projected_pixel(map, &raised, center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, centered.x, perspective_raised.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, centered.y, perspective_raised.y);
  // North points right, so a coordinate north of the center lies to its right.
  const mln_screen_point northward = projected_pixel(
    map, &snapshot.view,
    (mln_lat_lng){
      .latitude = center.latitude + 10.0, .longitude = center.longitude
    }
  );
  TEST_ASSERT_GREATER_THAN_DOUBLE(centered.x + 1.0, northward.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, centered.y, northward.y);

  // Passing the earlier snapshot view keeps its earlier extent and viewport.
  const mln_screen_point earlier =
    projected_pixel(map, &initial.view, initial.view.camera.center);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, initial.view.extent.width / 2.0, earlier.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, initial.view.extent.height / 2.0, earlier.y);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

typedef struct view_call {
  mln_map map;
  mln_map_view view;
  bool null_view;
} view_call;

static void null_map(void* call) { ((view_call*)call)->map = MLN_HANDLE_NULL; }
static void null_view(void* call) { ((view_call*)call)->null_view = true; }
static void undersized(void* call) {
  ((view_call*)call)->view.size = sizeof(mln_map_view) - 1;
}
static void latitude_past_the_pole(void* call) {
  ((view_call*)call)->view.camera.center.latitude = 90.5;
}
static void negative_padding(void* call) {
  ((view_call*)call)->view.viewport.padding.left = -1.0;
}
static void focus_past_the_edge(void* call) {
  ((view_call*)call)->view.camera.focus.x = 1.5;
}
static void nan_bearing(void* call) {
  ((view_call*)call)->view.camera.bearing = NAN;
}
static void zoom_past_the_limit(void* call) {
  ((view_call*)call)->view.camera.zoom = 26.0;
}
static void zero_width(void* call) {
  ((view_call*)call)->view.extent.width = 0;
}
static void zero_scale_factor(void* call) {
  ((view_call*)call)->view.extent.scale_factor = 0.0;
}
static void infinite_oblique_offset(void* call) {
  ((view_call*)call)->view.viewport.camera_projection = (mln_camera_projection){
    .kind = MLN_CAMERA_PROJECTION_KIND_OBLIQUE,
    .data.oblique = {.height_offset = {.x = INFINITY, .y = 0.0}},
  };
}
static void unknown_camera_projection(void* call) {
  ((view_call*)call)->view.viewport.camera_projection.kind = 9;
}
static void negative_frustum_offset(void* call) {
  ((view_call*)call)->view.viewport.frustum_offset.top = -1.0;
}
static void unknown_orientation(void* call) {
  ((view_call*)call)->view.viewport.north_orientation = 9;
}
static void unknown_projection_name(void* call) {
  set_projection_name(
    ((view_call*)call)->view.projection.to, "test:unregistered"
  );
}
static void unterminated_projection_name(void* call) {
  memset(
    ((view_call*)call)->view.projection.from, 'a', MLN_PROJECTION_NAME_CAPACITY
  );
}
static void nan_projection_transition(void* call) {
  view_call* conv = call;
  set_projection_name(conv->view.projection.to, "vertical-perspective");
  conv->view.projection.transition = NAN;
}
static void halfway_to_the_globe(void* call) {
  view_call* conv = call;
  set_projection_name(conv->view.projection.to, "vertical-perspective");
  conv->view.projection.transition = 0.5;
}
static void globe_projection(void* call) {
  view_call* conv = call;
  set_projection_name(conv->view.projection.from, "globe");
  set_projection_name(conv->view.projection.to, "globe");
}
static void done_leaving_the_globe(void* call) {
  view_call* conv = call;
  set_projection_name(conv->view.projection.from, "globe");
  conv->view.projection.transition = 1.0;
}
static void zeroed_projection(void* call) {
  view_call* conv = call;
  conv->view.projection = (mln_projection_definition){0};
}

static mln_status submit_view(
  void* context, const void* descriptor, mln_diagnostic* diagnostic
) {
  (void)context;
  const view_call* call = descriptor;
  const mln_lat_lng origin = {0.0, 0.0};
  mln_projected_point projected = {.point = {-1.0, -2.0}};
  const mln_status status = mln_map_pixels_for_lat_lngs(
    call->map, call->null_view ? NULL : &call->view, &origin, 1, &projected,
    diagnostic
  );
  if (status != MLN_STATUS_OK) {
    TEST_ASSERT_EQUAL_DOUBLE(-1.0, projected.point.x);
    TEST_ASSERT_EQUAL_DOUBLE(-2.0, projected.point.y);
  }
  return status;
}

static void conversions_reject_invalid_views(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  const view_call defaults = {.map = map, .view = snapshot.view};

  static const mln_test_validation_case cases[] = {
    {"a snapshot's view", NULL, MLN_STATUS_OK, NULL},
    {"the map's view", null_view, MLN_STATUS_OK, NULL},
    {"null map", null_map, MLN_STATUS_INVALID_ARGUMENT, "must not be null"},
    {"undersized view", undersized, MLN_STATUS_INVALID_ARGUMENT, "size"},
    {"latitude past the pole", latitude_past_the_pole,
     MLN_STATUS_INVALID_ARGUMENT, "within [-90, 90]"},
    {"negative padding", negative_padding, MLN_STATUS_INVALID_ARGUMENT,
     "padding"},
    {"focus past the edge", focus_past_the_edge, MLN_STATUS_INVALID_ARGUMENT,
     "focus must be within 0 and 1"},
    {"non-finite bearing", nan_bearing, MLN_STATUS_INVALID_ARGUMENT, "finite"},
    {"zoom past the limit", zoom_past_the_limit, MLN_STATUS_INVALID_ARGUMENT,
     "limits"},
    {"zero width", zero_width, MLN_STATUS_INVALID_ARGUMENT, "extent"},
    {"zero scale factor", zero_scale_factor, MLN_STATUS_INVALID_ARGUMENT,
     "extent"},
    {"infinite oblique offset", infinite_oblique_offset,
     MLN_STATUS_INVALID_ARGUMENT, "height_offset"},
    {"unknown camera projection", unknown_camera_projection,
     MLN_STATUS_INVALID_ARGUMENT, "camera_projection"},
    {"negative frustum offset", negative_frustum_offset,
     MLN_STATUS_INVALID_ARGUMENT, "frustum offset"},
    {"unknown orientation", unknown_orientation, MLN_STATUS_INVALID_ARGUMENT,
     "north_orientation"},
    {"unknown projection name", unknown_projection_name,
     MLN_STATUS_INVALID_ARGUMENT, "isn't registered"},
    {"unterminated projection name", unterminated_projection_name,
     MLN_STATUS_INVALID_ARGUMENT, "NUL-terminated"},
    {"non-finite projection transition", nan_projection_transition,
     MLN_STATUS_INVALID_ARGUMENT, "projection transition"},
    {"done leaving the globe", done_leaving_the_globe, MLN_STATUS_OK, NULL},
    {"zeroed projection", zeroed_projection, MLN_STATUS_OK, NULL},
  };
  mln_test_run_validation_table(
    cases, sizeof(cases) / sizeof(cases[0]), &defaults, sizeof(defaults),
    submit_view, NULL
  );
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A view whose style projection draws a globe, alone or halfway from
// Mercator, projects. Centered on the null island, it shows the center and
// hides the antipode.
static void a_globe_view_hides_the_far_side(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));

  static const struct {
    const char* label;
    void (*mutate)(void* call);
  } views[] = {
    {"halfway to the globe", halfway_to_the_globe},
    {"globe projection", globe_projection},
  };
  for (size_t index = 0; index < sizeof(views) / sizeof(views[0]); index += 1) {
    view_call call = {.view = snapshot.view};
    call.view.camera.center = (mln_lat_lng){0.0, 0.0};
    views[index].mutate(&call);
    const mln_lat_lng near_side = {0.0, 0.0};
    const mln_lat_lng far_side = {0.0, 180.0};
    mln_view_location_info info = {
      .size = sizeof(mln_view_location_info),
      .occluded = true,
    };
    MLN_TEST_OK_MESSAGE(
      mln_map_get_location_info(
        map, &call.view, &near_side, MLN_VIEW_LOCATION_INFO_OCCLUDED, &info,
        NULL
      ),
      views[index].label
    );
    TEST_ASSERT_EQUAL_UINT32(MLN_VIEW_LOCATION_INFO_OCCLUDED, info.fields);
    TEST_ASSERT_FALSE_MESSAGE(info.occluded, views[index].label);
    MLN_TEST_OK_MESSAGE(
      mln_map_get_location_info(
        map, &call.view, &far_side, MLN_VIEW_LOCATION_INFO_OCCLUDED, &info, NULL
      ),
      views[index].label
    );
    TEST_ASSERT_EQUAL_UINT32(MLN_VIEW_LOCATION_INFO_OCCLUDED, info.fields);
    TEST_ASSERT_TRUE_MESSAGE(info.occluded, views[index].label);

    const mln_lat_lng sides[] = {near_side, far_side};
    mln_projected_point projected[2] = {0};
    MLN_TEST_OK_MESSAGE(
      mln_map_pixels_for_lat_lngs(map, &call.view, sides, 2, projected, NULL),
      views[index].label
    );
    TEST_ASSERT_FALSE_MESSAGE(projected[0].occluded, views[index].label);
    TEST_ASSERT_TRUE_MESSAGE(projected[1].occluded, views[index].label);
  }
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A view pitched to look north has its center at a camera distance of 1 and
// the ground past it farther. A coordinate to the southwest is behind the
// camera, where its point is a mirror image, up and to the right of the
// center's.
static void a_pitched_view_tells_a_coordinate_behind_the_camera_apart(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));

  mln_map_view pitched = snapshot.view;
  pitched.camera.center = (mln_lat_lng){38.0, -77.0};
  pitched.camera.zoom = 18.0;
  pitched.camera.pitch = 60.0;
  const mln_lat_lng coordinates[] = {
    {38.0, -77.0}, {38.0001, -77.0}, {37.9, -77.1}
  };
  mln_projected_point projected[3] = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, &pitched, coordinates, 3, projected, NULL)
  );
  const mln_projected_point center = projected[0];
  const mln_projected_point ahead = projected[1];
  const mln_projected_point behind = projected[2];
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 1.0, center.camera_distance);
  TEST_ASSERT_GREATER_THAN_DOUBLE(1.0, ahead.camera_distance);
  TEST_ASSERT_LESS_THAN_DOUBLE(center.point.y, ahead.point.y);
  TEST_ASSERT_LESS_THAN_DOUBLE(0.0, behind.camera_distance);
  TEST_ASSERT_GREATER_THAN_DOUBLE(center.point.x, behind.point.x);
  TEST_ASSERT_LESS_THAN_DOUBLE(center.point.y, behind.point.y);
  for (size_t index = 0; index < 3; index += 1) {
    TEST_ASSERT_FALSE(projected[index].occluded);
  }

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A Mercator view hides no location.
static void a_mercator_view_hides_no_location(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  TEST_ASSERT_FALSE(snapshot.globe_rendering);
  TEST_ASSERT_EQUAL_STRING("mercator", snapshot.view.projection.from);
  TEST_ASSERT_EQUAL_STRING("mercator", snapshot.view.projection.to);

  const mln_lat_lng locations[] = {{0.0, 0.0}, {0.0, 180.0}, {-80.0, 90.0}};
  for (size_t index = 0; index < sizeof(locations) / sizeof(locations[0]);
       index += 1) {
    mln_view_location_info info = {
      .size = sizeof(mln_view_location_info),
      .occluded = true,
    };
    MLN_TEST_OK(mln_map_get_location_info(
      map, &snapshot.view, &locations[index], MLN_VIEW_LOCATION_INFO_OCCLUDED,
      &info, NULL
    ));
    TEST_ASSERT_EQUAL_UINT32(MLN_VIEW_LOCATION_INFO_OCCLUDED, info.fields);
    TEST_ASSERT_FALSE(info.occluded);
  }

  const mln_lat_lng invalid_coord = {91.0, 0.0};
  const mln_lat_lng origin = {0.0, 0.0};
  mln_view_location_info unchanged = {
    .size = sizeof(mln_view_location_info),
    .occluded = true,
  };
  MLN_TEST_INVALID(mln_map_get_location_info(
    map, &snapshot.view, &invalid_coord, MLN_VIEW_LOCATION_INFO_OCCLUDED,
    &unchanged, NULL
  ));
  TEST_ASSERT_TRUE(unchanged.occluded);
  MLN_TEST_INVALID(mln_map_get_location_info(
    map, &snapshot.view, &origin, MLN_VIEW_LOCATION_INFO_OCCLUDED, NULL, NULL
  ));
  MLN_TEST_INVALID(mln_map_get_location_info(
    MLN_HANDLE_NULL, &snapshot.view, &origin, MLN_VIEW_LOCATION_INFO_OCCLUDED,
    &unchanged, NULL
  ));
  TEST_ASSERT_TRUE(unchanged.occluded);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Explicit views ignore the map's camera limits, so a frame view from before a
// limit change still converts.
static void explicit_view_ignores_the_maps_constraints(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_options bounds = {.size = sizeof(mln_map_options)};
  bounds.fields = MLN_MAP_OPTION_MAX_ZOOM | MLN_MAP_OPTION_MAX_PITCH;
  bounds.max_zoom = 4.0;
  bounds.max_pitch = (mln_pitch_limit){
    .kind = MLN_PITCH_LIMIT_KIND_FIXED,
    .data.fixed = 10.0,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &bounds, &completion.descriptor, NULL)
  );
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));

  mln_map_view beyond = snapshot.view;
  beyond.camera.zoom = 24.0;
  beyond.camera.pitch = 70.0;
  mln_view_location_info info = {.size = sizeof(info)};
  MLN_TEST_OK(mln_map_get_location_info(
    map, &beyond, NULL, MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL, &info, NULL
  ));
  TEST_ASSERT_TRUE(info.meters_per_pixel > 0.0);
  TEST_ASSERT_TRUE(info.meters_per_pixel < 1.0);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static mln_lat_lng coordinate_for_pixel(
  mln_map map, mln_screen_point point, bool unwrapped
) {
  mln_lat_lng coordinate = {0};
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, NULL, &point, 1, !unwrapped, &coordinate, NULL
  ));
  return coordinate;
}

// Converts a batch and checks that each element agrees with the single call.
static void coordinates_for_pixels(
  mln_map map, const mln_screen_point* points, size_t count, bool unwrapped,
  mln_lat_lng* out_coordinates
) {
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, NULL, points, count, !unwrapped, out_coordinates, NULL
  ));
  for (size_t index = 0; index < count; ++index) {
    const mln_lat_lng single =
      coordinate_for_pixel(map, points[index], unwrapped);
    TEST_ASSERT_EQUAL_DOUBLE(single.latitude, out_coordinates[index].latitude);
    TEST_ASSERT_EQUAL_DOUBLE(
      single.longitude, out_coordinates[index].longitude
    );
  }
}

static void jump_to(mln_map map, double longitude, double zoom) {
  mln_camera_update update = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)}
  };
  update.camera.fields = MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM;
  update.camera.center.latitude = 0.0;
  update.camera.center.longitude = longitude;
  update.camera.zoom = zoom;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );
}

static void unwrapped_conversion_preserves_world_copies(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map_create_options options = mln_test_map_options();
  options.initial_extent.width = 1024;
  options.initial_extent.height = 512;
  mln_map map = mln_test_create_map_with_options(runtime, &options);
  jump_to(map, 179.0, 0.0);

  // At zoom 0 the world is 512 pixels wide, so the viewport shows two copies.
  const mln_screen_point points[] = {
    {.x = 0.0, .y = 256.0},
    {.x = 512.0, .y = 256.0},
    {.x = 1024.0, .y = 256.0},
  };
  mln_lat_lng wrapped[3] = {0};
  mln_lat_lng unwrapped[3] = {0};
  coordinates_for_pixels(map, points, 3, false, wrapped);
  coordinates_for_pixels(map, points, 3, true, unwrapped);
  for (size_t index = 0; index < 3; index++) {
    TEST_ASSERT_TRUE(wrapped[index].longitude >= -180.0);
    TEST_ASSERT_TRUE(wrapped[index].longitude <= 180.0);
  }
  TEST_ASSERT_DOUBLE_WITHIN(1e-10, 179.0, unwrapped[1].longitude);
  TEST_ASSERT_TRUE(unwrapped[2].longitude - unwrapped[0].longitude > 360.0);

  const mln_lat_lng wrapped_right = coordinate_for_pixel(map, points[2], false);
  TEST_ASSERT_TRUE(wrapped_right.longitude >= -180.0);
  TEST_ASSERT_TRUE(wrapped_right.longitude <= 180.0);
  const mln_lat_lng unwrapped_right =
    coordinate_for_pixel(map, points[2], true);
  TEST_ASSERT_EQUAL_DOUBLE(unwrapped[2].longitude, unwrapped_right.longitude);

  // The right edge sits a full world east of the left edge, so the wrapped
  // conversion folds it back across the antimeridian and the unwrapped one
  // keeps the visible copy.
  TEST_ASSERT_TRUE(unwrapped_right.longitude > 180.0);
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, wrapped_right.latitude, unwrapped_right.latitude
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-9, wrapped_right.longitude, unwrapped_right.longitude - 360.0
  );

  // At zoom 2 the viewport spans less than a world but still crosses the
  // antimeridian, so its edges unwrap onto either side of 180.
  jump_to(map, 179.0, 2.0);
  const mln_screen_point edges[] = {points[0], points[2]};
  mln_lat_lng edges_wrapped[2] = {0};
  mln_lat_lng edges_unwrapped[2] = {0};
  coordinates_for_pixels(map, edges, 2, false, edges_wrapped);
  coordinates_for_pixels(map, edges, 2, true, edges_unwrapped);
  TEST_ASSERT_TRUE(edges_unwrapped[0].longitude < edges_unwrapped[1].longitude);
  TEST_ASSERT_TRUE(edges_unwrapped[0].longitude < 180.0);
  TEST_ASSERT_TRUE(edges_unwrapped[1].longitude > 180.0);
  TEST_ASSERT_TRUE(
    edges_unwrapped[1].longitude - edges_unwrapped[0].longitude < 360.0
  );
  TEST_ASSERT_TRUE(edges_wrapped[0].longitude > 0.0);
  TEST_ASSERT_TRUE(edges_wrapped[1].longitude < 0.0);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static double meters_per_pixel(
  mln_map map, const mln_map_view* view, double latitude
) {
  const mln_lat_lng coordinate = {.latitude = latitude, .longitude = 0.0};
  mln_view_location_info info = {.size = sizeof(mln_view_location_info)};
  MLN_TEST_OK(mln_map_get_location_info(
    map, view, &coordinate, MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL, &info, NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL, info.fields);
  return info.meters_per_pixel;
}

static void meters_per_pixel_follows_the_camera_and_explicit_views(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_camera_update update = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)}
  };
  update.camera.fields = MLN_CAMERA_OPTION_ZOOM;
  update.camera.zoom = 3.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );
  mln_map_snapshot at_zoom_3 = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &at_zoom_3, NULL));

  const double at_creation = meters_per_pixel(map, NULL, 45.0);
  TEST_ASSERT_EQUAL_DOUBLE(
    at_creation, meters_per_pixel(map, &at_zoom_3.view, 45.0)
  );
  TEST_ASSERT_GREATER_THAN_DOUBLE(
    at_creation, meters_per_pixel(map, NULL, 0.0)
  );

  update.camera.zoom = 4.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    at_creation * 1e-9, at_creation / 2.0, meters_per_pixel(map, NULL, 45.0)
  );
  TEST_ASSERT_EQUAL_DOUBLE(
    at_creation, meters_per_pixel(map, &at_zoom_3.view, 45.0)
  );

  mln_view_location_info untouched = {
    .size = sizeof(mln_view_location_info),
    .meters_per_pixel = -1.0,
  };
  const mln_lat_lng invalid[] = {
    {.latitude = 90.5, .longitude = 0.0},
    {.latitude = NAN, .longitude = 0.0},
    {.latitude = 0.0, .longitude = NAN},
  };
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
    MLN_TEST_INVALID(mln_map_get_location_info(
      map, NULL, &invalid[i], MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL,
      &untouched, NULL
    ));
  }
  TEST_ASSERT_EQUAL_DOUBLE(-1.0, untouched.meters_per_pixel);
  const mln_lat_lng origin = {0};
  MLN_TEST_INVALID(mln_map_get_location_info(
    map, NULL, &origin, MLN_VIEW_LOCATION_INFO_METERS_PER_PIXEL, NULL, NULL
  ));

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

typedef struct view_thread_probe {
  mln_map map;
  mln_map_view view;
  mln_status pixel_status;
  mln_status coordinate_status;
  double round_trip_latitude;
} view_thread_probe;

static void view_foreign_thread(void* argument) {
  view_thread_probe* probe = argument;
  mln_projected_point projected = {0};
  probe->pixel_status = mln_map_pixels_for_lat_lngs(
    probe->map, &probe->view, &(mln_lat_lng){.latitude = 15.0, .longitude = 25.0},
    1, &projected, NULL
  );
  mln_lat_lng coordinate = {0};
  probe->coordinate_status = mln_map_lat_lngs_for_pixels(
    probe->map, &probe->view, &projected.point, 1, true, &coordinate, NULL
  );
  probe->round_trip_latitude = coordinate.latitude;
}

static void map_conversions_are_callable_from_foreign_threads(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  snapshot.view.camera.center = (mln_lat_lng){.latitude = 15.0, .longitude = 25.0};
  snapshot.view.camera.zoom = 3.0;
  view_thread_probe probe = {
    .map = map,
    .view = snapshot.view,
    .pixel_status = MLN_STATUS_INVALID_STATE,
    .coordinate_status = MLN_STATUS_INVALID_STATE,
    .round_trip_latitude = 0.0,
  };
  mln_test_thread* thread = mln_test_thread_start(view_foreign_thread, &probe);
  mln_test_thread_join(thread);

  MLN_TEST_OK(probe.pixel_status);
  MLN_TEST_OK(probe.coordinate_status);
  TEST_ASSERT_DOUBLE_WITHIN(1e-7, 15.0, probe.round_trip_latitude);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void conversions_reject_invalid_inputs_without_writing_outputs(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  const mln_lat_lng coordinates[] = {{0.0, 0.0}, {10.0, 20.0}, {91.0, 0.0}};
  mln_projected_point points[3] = {0};
  points[0].point = (mln_screen_point){-1.0, -2.0};
  points[1].point = (mln_screen_point){-3.0, -4.0};
  points[2].point = (mln_screen_point){-5.0, -6.0};
  mln_projected_point points_before[3];
  memcpy(points_before, points, sizeof(points));
  MLN_TEST_INVALID(mln_map_pixels_for_lat_lngs(
    map, NULL, coordinates, 3, points, MLN_TEST_DIAGNOSTIC
  ));
  TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "latitude"));
  MLN_TEST_INVALID(mln_map_pixels_for_lat_lngs(
    map, NULL, NULL, 1, points, MLN_TEST_DIAGNOSTIC
  ));
  TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "coordinates"));
  MLN_TEST_INVALID(mln_map_pixels_for_lat_lngs(
    map, NULL, coordinates, 1, NULL, MLN_TEST_DIAGNOSTIC
  ));
  TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "out_points"));
  MLN_TEST_INVALID(mln_map_pixels_for_lat_lngs(
    MLN_HANDLE_NULL, NULL, coordinates, 1, points, NULL
  ));
  TEST_ASSERT_EQUAL_MEMORY(points_before, points, sizeof(points));

  const mln_screen_point invalid[] = {{0.0, 0.0}, {20.0, 10.0}, {0.0, NAN}};
  mln_lat_lng outputs[] = {{-1.0, -2.0}, {-3.0, -4.0}, {-5.0, -6.0}};
  const mln_lat_lng outputs_before[3] = {
    {-1.0, -2.0}, {-3.0, -4.0}, {-5.0, -6.0}
  };
  for (size_t index = 0; index < 2; ++index) {
    const bool wrapped = index == 0;
    MLN_TEST_INVALID(mln_map_lat_lngs_for_pixels(
      map, NULL, invalid, 3, wrapped, outputs, MLN_TEST_DIAGNOSTIC
    ));
    TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "finite"));
    MLN_TEST_INVALID(mln_map_lat_lngs_for_pixels(
      map, NULL, NULL, 1, wrapped, outputs, MLN_TEST_DIAGNOSTIC
    ));
    TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "points"));
    MLN_TEST_INVALID(mln_map_lat_lngs_for_pixels(
      map, NULL, invalid, 1, wrapped, NULL, MLN_TEST_DIAGNOSTIC
    ));
    TEST_ASSERT_NOT_NULL(strstr(mln_test_last_error(), "out_coordinates"));
    MLN_TEST_INVALID(mln_map_lat_lngs_for_pixels(
      MLN_HANDLE_NULL, NULL, invalid, 1, wrapped, outputs, NULL
    ));
  }
  TEST_ASSERT_EQUAL_MEMORY(outputs_before, outputs, sizeof(outputs));

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void north_direction_and_bearing_for_heading_follow_camera(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_camera_update update = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)},
  };
  update.mode = MLN_CAMERA_UPDATE_MODE_JUMP;
  update.camera.fields = MLN_CAMERA_OPTION_BEARING | MLN_CAMERA_OPTION_ZOOM;
  update.camera.zoom = 10.0;
  update.camera.bearing = 35.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );

  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_NORTH_DIRECTION_ANGLE, snapshot.north_direction.kind
  );
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-6, -35.0, snapshot.north_direction.data.angle_degrees
  );

  mln_view_location_info info = {.size = sizeof(info)};
  MLN_TEST_OK(mln_map_get_location_info(map, NULL, NULL, 0, &info, NULL));
  TEST_ASSERT_TRUE(info.is_geographic);
  TEST_ASSERT_EQUAL_UINT32(0, info.fields);

  MLN_TEST_OK(mln_map_get_location_info(
    map, NULL, NULL, MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION, &info, NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION, info.fields);
  TEST_ASSERT_EQUAL_UINT32(MLN_NORTH_DIRECTION_ANGLE, info.north_direction.kind);
  TEST_ASSERT_DOUBLE_WITHIN(
    1e-6, -35.0, info.north_direction.data.angle_degrees
  );

  const mln_lat_lng north_pole = {.latitude = 90.0, .longitude = 0.0};
  mln_view_location_info at_pole = {.size = sizeof(at_pole)};
  MLN_TEST_OK(mln_map_get_location_info(
    map, NULL, &north_pole, MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION, &at_pole,
    NULL
  ));
  TEST_ASSERT_EQUAL_UINT32(
    MLN_VIEW_LOCATION_INFO_NORTH_DIRECTION, at_pole.fields
  );
  TEST_ASSERT_EQUAL_UINT32(
    MLN_NORTH_DIRECTION_AT_POLE, at_pole.north_direction.kind
  );
  TEST_ASSERT_EQUAL_UINT32(MLN_POLE_NORTH, at_pole.north_direction.data.pole);

  MLN_TEST_INVALID(
    mln_map_get_location_info(map, NULL, NULL, 1U << 31U, &info, NULL)
  );

  mln_view_bearing_result heading = {.size = sizeof(heading)};
  MLN_TEST_OK(
    mln_map_get_bearing_for_heading(map, NULL, NULL, 0.0, &heading, NULL)
  );
  TEST_ASSERT_TRUE(heading.has_bearing);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 0.0, heading.bearing);

  const mln_lat_lng nyc = {.latitude = 40.0, .longitude = -74.0};
  MLN_TEST_OK(
    mln_map_get_bearing_for_heading(map, NULL, &nyc, 90.0, &heading, NULL)
  );
  TEST_ASSERT_TRUE(heading.has_bearing);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 90.0, heading.bearing);

  MLN_TEST_OK(mln_map_get_bearing_for_heading(
    map, NULL, &north_pole, 0.0, &heading, NULL
  ));
  TEST_ASSERT_FALSE(heading.has_bearing);

  MLN_TEST_INVALID(
    mln_map_get_bearing_for_heading(map, NULL, NULL, NAN, &heading, NULL)
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void world_points_round_trip_and_reject_invalid_inputs(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  const mln_lat_lng coords[] = {
    {.latitude = 0.0, .longitude = 0.0},
    {.latitude = 0.0, .longitude = 360.0},
  };
  mln_world_point world[2] = {0};
  MLN_TEST_OK(
    mln_map_world_points_for_lat_lngs(map, NULL, coords, 2, world, NULL)
  );
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 0.5, world[0].x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 0.5, world[0].y);
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 1.5, world[1].x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 0.5, world[1].y);

  mln_lat_lng wrapped[2] = {0};
  mln_lat_lng unwrapped[2] = {0};
  MLN_TEST_OK(
    mln_map_lat_lngs_for_world_points(map, NULL, world, 2, true, wrapped, NULL)
  );
  MLN_TEST_OK(mln_map_lat_lngs_for_world_points(
    map, NULL, world, 2, false, unwrapped, NULL
  ));
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 0.0, wrapped[1].longitude);
  TEST_ASSERT_DOUBLE_WITHIN(1e-12, 360.0, unwrapped[1].longitude);

  const mln_world_point bad = {.x = NAN, .y = 0.5};
  mln_lat_lng untouched = {.latitude = -9.0, .longitude = -9.0};
  MLN_TEST_INVALID(mln_map_lat_lngs_for_world_points(
    map, NULL, &bad, 1, true, &untouched, NULL
  ));
  TEST_ASSERT_EQUAL_DOUBLE(-9.0, untouched.latitude);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(conversions_reject_invalid_inputs_without_writing_outputs);
  RUN_TEST(conversions_follow_committed_extent_viewport_and_camera_projection);
  RUN_TEST(null_view_converts_for_the_maps_view);
  RUN_TEST(conversions_reject_invalid_views);
  RUN_TEST(a_globe_view_hides_the_far_side);
  RUN_TEST(a_pitched_view_tells_a_coordinate_behind_the_camera_apart);
  RUN_TEST(a_mercator_view_hides_no_location);
  RUN_TEST(explicit_view_ignores_the_maps_constraints);
  RUN_TEST(unwrapped_conversion_preserves_world_copies);
  RUN_TEST(meters_per_pixel_follows_the_camera_and_explicit_views);
  RUN_TEST(north_direction_and_bearing_for_heading_follow_camera);
  RUN_TEST(world_points_round_trip_and_reject_invalid_inputs);
  RUN_TEST(map_conversions_are_callable_from_foreign_threads);
}
